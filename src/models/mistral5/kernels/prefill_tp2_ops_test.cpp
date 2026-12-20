// src/models/mistral5/kernels/prefill_tp2_ops_test.cpp - Audit M2 unit tests for TP=2 prefill kernels:
//   Test 1: gdp_scan_prompt_tp2 vs gdp_scan_prompt (N=4 first, then 3, 2, 1 to verify M1 set_smem[di][ni] fix),
//           heads in {8, 12}, rows in {1, 17, 129, 256}, in-place state & separate state_out, out == nullptr and
//           non-null -> bit-exact (0 byte diffs / 0.0 max abs diff).
//   Test 2: 2-GPU P2P tp_sliced_{begin,slice,end}_fp8 + stream_step_fp8_halves (width 3072) +
//           rms_norm_fp8_halves_kshard (width 3072 and 768) at ragged rows in {129, 2047, 14856, 16383} ->
//           ranks bit-identical (0 byte diffs) and cosine >= 0.999 vs FP64 CPU reference.
// Exit 77 if no CUDA device (Test 2 skips gracefully if < 2 P2P GPUs).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

namespace {

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));              \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0)); }
};

template <class T>
struct DBuf {
    int dev = 0;
    T* p = nullptr;
    size_t n = 0;
    DBuf(int d, size_t count) : dev(d), n(count) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
        CK(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)));
    }
    ~DBuf() {
        if (p) {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void up(const std::vector<T>& v) {
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> down(size_t count = 0) const {
        const size_t k = count ? count : n;
        std::vector<T> v(k);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(v.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

double bf16_to_d(uint16_t u) {
    const uint32_t w = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return (double) f;
}

double cosine_sim(const double* a, const double* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

size_t byte_diffs(const void* a, const void* b, size_t bytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += (pa[i] != pb[i]);
    return d;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

// ---- Test 1: gdp_scan_prompt_tp2 vs gdp_scan_prompt -----------------------------------------------------------------
void test_gdp_scan_prompt_tp2() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x123456789abcdef0ull};
    // Test N=4 FIRST, then 3, 2, 1 to specifically verify the M1 set_smem[di][ni] fix.
    for (int n : {4, 3, 2, 1}) {
        for (int heads : {8, 12}) {
            m5::GdpShape s{};
            s.heads = heads;
            s.n = n;
            const int64_t ld_ab = (int64_t) heads * (1 + n + s.rec_n());
            const size_t st_sz = (size_t) heads * m5::kGdpV * m5::kGdpK;
            for (int rows : {1, 17, 129, 256}) {
                const size_t conv_sz = (size_t) rows * s.conv_cols();
                const size_t ab_sz = (size_t) rows * ld_ab;
                const size_t out_sz = (size_t) rows * s.out_cols();
                std::vector<float> h_conv(conv_sz), h_ab(ab_sz, 0.f), h_state(st_sz), h_alog(heads), h_dt(heads);
                for (float& v : h_conv) v = rng.uni(-0.8f, 0.8f);
                for (int r = 0; r < rows; ++r) {
                    for (int h = 0; h < heads; ++h) h_ab[(size_t) r * ld_ab + h] = rng.uni(-1.5f, 1.5f);
                    for (int j = 0; j < heads * n; ++j) h_ab[(size_t) r * ld_ab + heads + j] = rng.uni(-1.0f, 1.0f);
                }
                for (float& v : h_state) v = rng.uni(-0.2f, 0.2f);
                for (int h = 0; h < heads; ++h) {
                    h_alog[h] = rng.uni(-2.0f, 0.5f);
                    h_dt[h] = rng.uni(-0.5f, 0.5f);
                }
                DBuf<float> d_conv(0, conv_sz), d_ab(0, ab_sz), d_alog(0, heads), d_dt(0, heads);
                DBuf<float> d_st0(0, st_sz), d_st_ref(0, st_sz), d_st_tp2(0, st_sz);
                DBuf<float> d_out_ref(0, out_sz), d_out_tp2(0, out_sz);
                d_conv.up(h_conv);
                d_ab.up(h_ab);
                d_alog.up(h_alog);
                d_dt.up(h_dt);
                d_st0.up(h_state);
                m5::gdp_prep(d_conv.p, d_ab.p, ld_ab, d_alog.p, d_dt.p, rows, s, st);
                m5::gdp_gram(d_conv.p, d_ab.p, ld_ab, rows, s, st);
                for (int inplace : {0, 1}) {
                    for (int null_out : {0, 1}) {
                        float* ref_in = inplace ? d_st_ref.p : d_st0.p;
                        float* tp2_in = inplace ? d_st_tp2.p : d_st0.p;
                        if (inplace) {
                            CK(cudaMemcpyAsync(d_st_ref.p, d_st0.p, st_sz * 4, cudaMemcpyDeviceToDevice, st));
                            CK(cudaMemcpyAsync(d_st_tp2.p, d_st0.p, st_sz * 4, cudaMemcpyDeviceToDevice, st));
                        }
                        float* ref_o = null_out ? nullptr : d_out_ref.p;
                        float* tp2_o = null_out ? nullptr : d_out_tp2.p;
                        m5::gdp_scan_prompt(d_conv.p, d_ab.p, ld_ab, ref_in, d_st_ref.p, rows, s, ref_o, st);
                        m5::gdp_scan_prompt_tp2(d_conv.p, d_ab.p, ld_ab, tp2_in, d_st_tp2.p, rows, s, tp2_o, st);
                        CK(cudaStreamSynchronize(st));
                        const auto sr = d_st_ref.down(), st2 = d_st_tp2.down();
                        const size_t sd = byte_diffs(sr.data(), st2.data(), st_sz * 4);
                        const double sm = max_abs_diff(sr, st2);
                        size_t od = 0;
                        double om = 0.0;
                        if (!null_out) {
                            const auto oor = d_out_ref.down(), oot = d_out_tp2.down();
                            od = byte_diffs(oor.data(), oot.data(), out_sz * 4);
                            om = max_abs_diff(oor, oot);
                        }
                        const bool ok = sd == 0 && od == 0 && sm == 0.0 && om == 0.0;
                        if (!ok || (rows == 129 && inplace == 1 && null_out == 0))
                            expect(ok, "gdp_scan_prompt_tp2 N=%d H=%d R=%d inplace=%d null_out=%d (st_diff=%zu/%g out_diff=%zu/%g)",
                                   n, heads, rows, inplace, null_out, sd, sm, od, om);
                        else
                            ++g_pass;
                    }
                }
            }
        }
    }
    CK(cudaStreamDestroy(st));
}

// ---- Test 2: 2-GPU P2P tp_sliced_*_fp8 + stream_step_fp8_halves + rms_norm_fp8_halves_kshard ------------------------
void test_tp_sliced_fp8_halves() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP test_tp_sliced_fp8_halves: fewer than 2 CUDA devices\n");
        return;
    }
    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) {
        std::printf("SKIP test_tp_sliced_fp8_halves: P2P not available between GPU 0 and GPU 1\n");
        return;
    }
    constexpr int64_t kMaxRows = 16383, kMaxW = 3072;
    bk::TpSync sync[2];
    std::string err;
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, kMaxRows * kMaxW, bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::fprintf(stderr, "tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    cudaStream_t st[2] = {};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    }
    Rng rng{0xfedcba9876543210ull};
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;

    // Generate shared weights/streams once up to max size.
    std::vector<float> h_write(m5::kStreams, 0.f), h_retain(m5::kStreams, 0.f), h_logit(m5::kStreams, 0.f);
    for (int s = 0; s < m5::kStreams; ++s) {
        h_write[s] = rng.uni(-0.5f, 0.5f);
        h_retain[s] = rng.uni(-1.0f, 1.0f);
        h_logit[s] = rng.uni(-0.5f, 0.5f);
    }
    std::vector<float> h_norm(kMaxW), h_streams0((size_t) kMaxRows * m5::kStreams * kMaxW);
    std::vector<float> h_in0((size_t) kMaxRows * kMaxW), h_in1((size_t) kMaxRows * kMaxW);
    for (float& v : h_norm) v = rng.uni(0.5f, 1.5f);
    for (float& v : h_streams0) v = rng.uni(-1.0f, 1.0f);
    for (float& v : h_in0) v = rng.uni(-1.5f, 1.5f);
    for (float& v : h_in1) v = rng.uni(-1.5f, 1.5f);

    std::unique_ptr<DBuf<float>> d_in[2], d_streams[2], d_norm[2], d_write[2], d_retain[2], d_logit[2], d_read[2];
    std::unique_ptr<DBuf<uint16_t>> d_read_bf16[2], d_rms_out[2], d_rms_check[2];
    for (int r = 0; r < 2; ++r) {
        d_in[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * kMaxW);
        d_streams[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * m5::kStreams * kMaxW);
        d_norm[r] = std::make_unique<DBuf<float>>(r, kMaxW);
        d_write[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_retain[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_logit[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_read[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * kMaxW);
        d_read_bf16[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * kMaxW);
        d_rms_out[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * (kMaxW / 2));
        d_rms_check[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * (kMaxW / 2));
        d_in[r]->up(r == 0 ? h_in0 : h_in1);
        d_norm[r]->up(h_norm);
        d_write[r]->up(h_write);
        d_retain[r]->up(h_retain);
        d_logit[r]->up(h_logit);
    }

    auto sigmoid_d = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    for (int rows : {129, 2047, 14856, 16383}) {
        // --- 2A: tp_sliced_fp8 + stream_step_fp8_halves at width = 3072 ---
        const int W = 3072;
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaMemcpyAsync(d_streams[r]->p, h_streams0.data(), (size_t) rows * m5::kStreams * W * 4,
                               cudaMemcpyHostToDevice, st[r]));
            CK(cudaStreamSynchronize(st[r]));
        }
        auto run_step = [&](int r) {
            CK(cudaSetDevice(r));
            bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(d_in[r]->p, rows, W, sync[r], st[r]);
            for (int s = 0; s < sl.slices; ++s) {
                int r0 = 0, nr = 0;
                bk::tp_sliced_fp8_rows(sl, s, r0, nr);
                const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                bk::tp_sliced_slice_fp8(sl, s, sync[r], st[r], lc, ls, hc, hs);
                m5::StreamRead rd{d_logit[r]->p, d_norm[r]->p, d_read[r]->p + (size_t) r0 * W, nullptr,
                                  d_read_bf16[r]->p + (size_t) r0 * W};
                m5::stream_step_fp8_halves(d_streams[r]->p + (size_t) r0 * m5::kStreams * W, lc, ls, hc, hs,
                                           d_write[r]->p, d_retain[r]->p, kMaxForget, &rd, 1, kEps, nr, W, st[r]);
            }
            bk::tp_sliced_end_fp8(sl, sync[r], st[r]);
            CK(cudaStreamSynchronize(st[r]));
        };
        std::thread t0(run_step, 0), t1(run_step, 1);
        t0.join();
        t1.join();
        const auto s0 = d_streams[0]->down((size_t) rows * m5::kStreams * W);
        const auto s1 = d_streams[1]->down((size_t) rows * m5::kStreams * W);
        const auto o0 = d_read[0]->down((size_t) rows * W);
        const auto o1 = d_read[1]->down((size_t) rows * W);
        const auto b0 = d_read_bf16[0]->down((size_t) rows * W);
        const auto b1 = d_read_bf16[1]->down((size_t) rows * W);
        const size_t ds = byte_diffs(s0.data(), s1.data(), s0.size() * 4);
        const size_t do_ = byte_diffs(o0.data(), o1.data(), o0.size() * 4);
        const size_t db = byte_diffs(b0.data(), b1.data(), b0.size() * 2);
        // Sample rows against FP64 CPU reference
        std::vector<double> ref_v, got_v;
        std::vector<double> s_new(m5::kStreams * W), mix(W);
        for (int row : {0, rows / 3, rows / 2, rows - 1}) {
            for (int c = 0; c < W; ++c) {
                const double upd = (double) h_in0[(size_t) row * W + c] + (double) h_in1[(size_t) row * W + c];
                double m = 0.0;
                for (int s = 0; s < m5::kStreams; ++s) {
                    const double old = h_streams0[((size_t) row * m5::kStreams + s) * W + c];
                    const double nv = old * (1.0 - kMaxForget * sigmoid_d(-(double) h_retain[s])) +
                                      2.0 * sigmoid_d((double) h_write[s]) * upd;
                    s_new[(size_t) s * W + c] = nv;
                    m += sigmoid_d((double) h_logit[s]) * nv;
                }
                mix[c] = m;
            }
            double ss = 0.0;
            for (int c = 0; c < W; ++c) ss += mix[c] * mix[c];
            const double inv = 1.0 / std::sqrt(ss / W + kEps);
            for (int c = 0; c < W; ++c) {
                ref_v.push_back(mix[c] * inv * (double) h_norm[c]);
                got_v.push_back((double) o0[(size_t) row * W + c]);
            }
        }
        const double cos_s = cosine_sim(ref_v.data(), got_v.data(), ref_v.size());
        expect(ds == 0 && do_ == 0 && db == 0 && cos_s >= 0.999,
               "tp_sliced_fp8 + stream_step_fp8_halves R=%d W=%d (diffs=%zu/%zu/%zu cos=%.6f)", rows, W, ds, do_, db,
               cos_s);

        // --- 2B: tp_sliced_fp8 + rms_norm_fp8_halves_kshard at width = 3072 and 768 ---
        for (int rw : {3072, 768}) {
            auto run_rms = [&](int r) {
                CK(cudaSetDevice(r));
                bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(d_in[r]->p, rows, rw, sync[r], st[r]);
                for (int s = 0; s < sl.slices; ++s) {
                    int r0 = 0, nr = 0;
                    bk::tp_sliced_fp8_rows(sl, s, r0, nr);
                    const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                    bk::tp_sliced_slice_fp8(sl, s, sync[r], st[r], lc, ls, hc, hs);
                    m5::rms_norm_fp8_halves_kshard(lc, ls, hc, hs, d_norm[r]->p, nr, rw, r, kEps,
                                                   d_rms_out[r]->p + (size_t) r0 * (rw / 2), st[r]);
                    // Also compute peer's shard id locally so we can verify bit-identity across ranks.
                    m5::rms_norm_fp8_halves_kshard(lc, ls, hc, hs, d_norm[r]->p, nr, rw, r ^ 1, kEps,
                                                   d_rms_check[r]->p + (size_t) r0 * (rw / 2), st[r]);
                }
                bk::tp_sliced_end_fp8(sl, sync[r], st[r]);
                CK(cudaStreamSynchronize(st[r]));
            };
            std::thread rt0(run_rms, 0), rt1(run_rms, 1);
            rt0.join();
            rt1.join();
            const size_t hcnt = (size_t) rows * (rw / 2);
            const auto r0_lo = d_rms_out[0]->down(hcnt), r1_hi = d_rms_out[1]->down(hcnt);
            const auto r0_hi_chk = d_rms_check[0]->down(hcnt), r1_lo_chk = d_rms_check[1]->down(hcnt);
            const size_t d_lo = byte_diffs(r0_lo.data(), r1_lo_chk.data(), hcnt * 2);
            const size_t d_hi = byte_diffs(r1_hi.data(), r0_hi_chk.data(), hcnt * 2);
            std::vector<double> rref, rgot;
            for (int row : {0, rows / 3, rows / 2, rows - 1}) {
                double ss = 0.0;
                for (int c = 0; c < rw; ++c) {
                    const double v = (double) h_in0[(size_t) row * rw + c] + (double) h_in1[(size_t) row * rw + c];
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / rw + kEps);
                for (int c = 0; c < rw; ++c) {
                    const double v = (double) h_in0[(size_t) row * rw + c] + (double) h_in1[(size_t) row * rw + c];
                    rref.push_back(v * inv * (double) h_norm[c]);
                    const uint16_t got_u =
                        c < rw / 2 ? r0_lo[(size_t) row * (rw / 2) + c] : r1_hi[(size_t) row * (rw / 2) + (c - rw / 2)];
                    rgot.push_back(bf16_to_d(got_u));
                }
            }
            const double cos_r = cosine_sim(rref.data(), rgot.data(), rref.size());
            expect(d_lo == 0 && d_hi == 0 && cos_r >= 0.999,
                   "tp_sliced_fp8 + rms_norm_fp8_halves_kshard R=%d W=%d (diffs=%zu/%zu cos=%.6f)", rows, rw, d_lo,
                   d_hi, cos_r);
        }
    }

    for (int r = 0; r < 2; ++r) {
        d_in[r].reset();
        d_streams[r].reset();
        d_norm[r].reset();
        d_write[r].reset();
        d_retain[r].reset();
        d_logit[r].reset();
        d_read[r].reset();
        d_read_bf16[r].reset();
        d_rms_out[r].reset();
        d_rms_check[r].reset();
        CK(cudaSetDevice(r));
        CK(cudaStreamDestroy(st[r]));
    }
    bk::tp_sync_free(sync);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("SKIP mistral5_prefill_tp2_ops_test: no CUDA device\n");
        return 77;
    }
    test_gdp_scan_prompt_tp2();
    test_tp_sliced_fp8_halves();
    std::printf("mistral5_prefill_tp2_ops_test: %d passed, %d failed\n", g_pass, g_fail);
    if (g_fail > 0) return 1;
    if (ndev < 2) return 77;
    return 0;
}
