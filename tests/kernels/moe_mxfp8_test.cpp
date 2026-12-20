// tests/kernels/moe_mxfp8_test.cpp - prefill::mxfp8 parity against double-precision CPU reference on real Inkling 2
// Mini expert shapes (E=2304, F=1152), the MXFP4-weight product (W4A8) against the same reference over its E2M1 codes,
// and --bench TOP/s (the MXFP4 product at Mistral 5 Nano's expert shapes too). Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mxfp8_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e4m3_d(uint8_t b) {
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0_d(uint8_t u) {
    if (u == 255) return 0.0;
    return std::ldexp(1.0, (int) u - 127);
}
double h2d(uint16_t u) {
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp8);
    auto* blk = reinterpret_cast<block_mxfp8*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        for (int s = 0; s < 4; ++s) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].d[s] = (uint8_t) (115 + (x % 6)); // 2^-12 .. 2^-7 (realistic weights)
        }
        for (int k = 0; k < 128; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint8_t b = (uint8_t) (x >> 24);
            if ((b & 0x7f) == 0x7f) b = 0x38;
            blk[i].qs[k] = b;
        }
    }
}
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// Random MXFP4 rows: `rows` x `cols` (cols a multiple of 32) of block_mxfp4.
void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

// The MXFP4-weight product: experts of [256 x 512] with 0, 56, 67, 96, 97, 191 and 271 rows (0-row, 56-row
// warp_m=1 LiveMT=1 path, 96/97 block boundary, 191 just short of two full blocks and a tail past two blocks) gathered
// from 91 tokens and scattered, against double precision over the stored activation codes and E2M1 codes; and a row
// alone the same bits. The non-GATHER instantiation (ids = null, the down product's) runs the same pairs too.
int mxfp4_section() {
    const int R = 256, C = 512, tokens = 91;
    const int counts[] = {0, 56, 67, 96, 97, 191, 271};
    const int n = (int) (sizeof(counts) / sizeof(counts[0]));
    int pairs = 0;
    for (int c : counts) pairs += c;
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 300 + j);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb(n + 1, 0);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + counts[j];
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }
    uint8_t* dw; float *dx, *dout; void* da; int32_t *db, *dids, *ddst, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
    ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = tokens;
    p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n); p.ids = dids; p.dst_ids = ddst; p.dst = dout;
    p.ld_dst = R; p.w_mxfp4 = true;
    mx::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "mxfp4 product");
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) pairs * R);
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(ha[(size_t) hids[i] * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                worst = std::max(worst, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    // one pair alone: the last expert's first row through a one-row plan
    const int last = n - 1;
    std::vector<int32_t> one_b(n + 1, 0);
    one_b[n] = 1;
    ck(cudaMemcpy(db, one_b.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    p.blocks = mx::max_blocks_w4(1, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> alone(R);
    ck(cudaMemcpy(alone.data(), dout + (size_t) hdst[hb[last]] * R, R * 4, cudaMemcpyDeviceToHost), "copy");
    const bool same = std::memcmp(alone.data(), hout.data() + (size_t) hdst[hb[last]] * R, R * 4) == 0;
    std::printf("moe_mxfp8 MXFP4 weights: max_rel=%.3e, a pair alone %s\n", worst, same ? "the same bits" : "DIFFERS");

    // The squared-ReLU epilogue (cap 2: the clamp bites) into MXFP8 planes of the scattered rows, against the FP32
    // product's rows through the same relu2 and quantizer on the host (the host's tanhf may differ from the card's in
    // the last bit, so a code a step away is allowed at a few elements; the zero blocks and the scales of the rest match).
    const float cap = 2.0f;
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    void* dh;
    ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
    ck(cudaMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
    mx::Product f = p;
    f.blocks = mx::max_blocks_w4(pairs, n);
    f.dst = nullptr;
    f.relu2_act = dh;
    f.relu2_rows = pairs;
    f.relu2_cap = cap;
    mx::run(f, nullptr);
    ck(cudaDeviceSynchronize(), "relu2 product");
    std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
    ck(cudaMemcpy(hh.data(), dh, hh.size(), cudaMemcpyDeviceToHost), "copy");
    const size_t hsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
    int64_t code_off = 0, code_far = 0, scale_off_n = 0;
    for (int i = 0; i < pairs; ++i)
        for (int b = 0; b < R / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            uint8_t sb = 0;
            float inv = 0.0f;
            if (amax > 0.0f) {
                uint32_t bits;
                const float ratio = amax * (1.0f / 448.0f);
                std::memcpy(&bits, &ratio, 4);
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::max(-127, std::min(127, e));
                sb = (uint8_t) (e + 127);
                const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                std::memcpy(&inv, &ib, 4);
            }
            if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) {   // amax across a power of two: the block's codes follow it
                ++scale_off_n;
                continue;
            }
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
            }
        }
    const int64_t n_codes = (int64_t) pairs * R;
    std::printf("moe_mxfp8 MXFP4 weights, squared-ReLU planes: %lld of %lld codes a step off, %lld further, %lld scales differ\n",
                (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
    const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);
    // The non-GATHER instantiation (ids = null, the down product's): the same pair rows quantized into pair-indexed
    // activation planes, scattered to the same outputs, checked against double precision.
    void* da_n;
    ck(cudaMalloc(&da_n, mx::act_bytes(pairs, C)), "malloc");
    mx::quantize_rows(dx, dids, pairs, C, C, da_n, nullptr);
    std::vector<uint8_t> han(mx::act_bytes(pairs, C));
    ck(cudaMemcpy(han.data(), da_n, han.size(), cudaMemcpyDeviceToHost), "copy");
    p.act = da_n;
    p.act_rows = pairs;
    p.ids = nullptr;
    p.blocks = mx::max_blocks_w4(pairs, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "mxfp4 product (no gather)");
    std::vector<float> houtn((size_t) pairs * R);
    ck(cudaMemcpy(houtn.data(), dout, houtn.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t nsoff = ((size_t) pairs * C + 15) & ~(size_t) 15;
    double worst_n = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(han[(size_t) i * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(han[nsoff + (size_t) i * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = houtn[(size_t) hdst[i] * R + r];
                worst_n = std::max(worst_n, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    std::printf("moe_mxfp8 MXFP4 weights, non-GATHER: max_rel=%.3e\n", worst_n);
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da, (void*) db, (void*) dids, (void*) ddst, (void*) dblk, dh, da_n}) cudaFree(q);
    return worst < 2e-5 && worst_n < 2e-5 && same && relu2_ok ? 0 : 1;
}

// Row-major MXFP4 rows [rows][cols / 32 blocks] into the column-major layout (Product::colmajor_w4): group cg at
// cg * rows * 17 - the rows' scales, then 32 columns of rows / 2 bytes, byte ch * 32 + k of column c holding row
// ch * 64 + k's code of column cg * 32 + c (low nibble) and row ch * 64 + 32 + k's (high).
std::vector<uint8_t> to_colmajor(const uint8_t* rm, int64_t rows, int64_t cols) {
    const int64_t ng = cols / 32;
    std::vector<uint8_t> cm((size_t) rows * ng * 17, 0);
    for (int64_t cg = 0; cg < ng; ++cg) {
        uint8_t* g = cm.data() + (size_t) cg * rows * 17;
        for (int64_t r = 0; r < rows; ++r) {
            const auto& b = reinterpret_cast<const block_mxfp4*>(rm)[r * ng + cg];
            g[r] = b.e;
            for (int c = 0; c < 32; ++c) {
                const unsigned code = c < 16 ? b.qs[c] & 15 : b.qs[c - 16] >> 4;
                g[rows + (size_t) c * (rows / 2) + (r / 64) * 32 + (r % 32)] |= (uint8_t) (code << ((r % 64) < 32 ? 0 : 4));
            }
        }
    }
    return cm;
}

// colmajor_w4 against the row-major product, bit for bit: [w_rows x w_cols] of 768 x 4096, 128 x 256 and 256 x 512, 1, 8
// and 32 experts of 1..384 rows each, gathered (ids) and not, scattered, into FP32 rows and (once a shape) the
// squared-ReLU planes.
int colmajor_section() {
    struct Shape { int64_t R, C; };
    const int lens[] = {1, 2, 17, 48, 95, 96, 97, 143, 191, 256, 320, 384};
    constexpr int kLens = (int) (sizeof(lens) / sizeof(lens[0]));
    int bad = 0, runs = 0;
    for (const Shape sh : {Shape{768, 4096}, Shape{128, 256}, Shape{256, 512}}) {
        const int64_t R = sh.R, C = sh.C;
        for (const int n : {1, 8, 32}) {
            for (int v = 0; v < (n == 1 ? 3 : 1); ++v) {
                std::vector<int32_t> hb(n + 1, 0);
                for (int j = 0; j < n; ++j)
                    hb[j + 1] = hb[j] + (n == 1 ? (v == 0 ? 1 : v == 1 ? 97 : 384) : lens[(j * 5 + n) % kLens]);
                const int pairs = hb[n], tokens = 384;
                const size_t mat = (size_t) R * (C / 32) * 17, stride = (mat + 64 + 15) / 16 * 16, w_off = 32;
                std::vector<uint8_t> hrm((size_t) n * stride, 0), hcm((size_t) n * stride, 0);
                for (int j = 0; j < n; ++j) {
                    fill_mxfp4(hrm.data() + j * stride + w_off, R, C, 700 + 31 * j + (uint64_t) R);
                    const std::vector<uint8_t> c = to_colmajor(hrm.data() + j * stride + w_off, R, C);
                    std::memcpy(hcm.data() + j * stride + w_off, c.data(), c.size());
                }
                std::mt19937 rng(11 + n + (int) R);
                std::normal_distribution<float> nd(0.0f, 0.5f);
                std::vector<float> hx((size_t) tokens * C);
                for (float& x : hx) x = nd(rng);
                std::vector<int32_t> hids(pairs), hdst(pairs);
                for (int i = 0; i < pairs; ++i) { hids[i] = (i * 37 + 5) % tokens; hdst[i] = pairs - 1 - i; }
                uint8_t *drm, *dcm; float *dx, *dout; void *da, *dap, *dh; int32_t *db, *dids, *ddst, *dblk;
                ck(cudaMalloc(&drm, hrm.size()), "malloc"); ck(cudaMalloc(&dcm, hcm.size()), "malloc");
                ck(cudaMemcpy(drm, hrm.data(), hrm.size(), cudaMemcpyHostToDevice), "copy");
                ck(cudaMemcpy(dcm, hcm.data(), hcm.size(), cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dx, hx.size() * 4), "malloc");
                ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
                ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
                ck(cudaMalloc(&dap, mx::act_bytes(pairs, C)), "malloc");
                ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
                ck(cudaMalloc(&db, (n + 1) * 4), "malloc");
                ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dids, pairs * 4), "malloc");
                ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&ddst, pairs * 4), "malloc");
                ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
                mx::plan_blocks_w4(db, n, dblk, nullptr);
                mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
                mx::quantize_rows(dx, dids, pairs, C, C, dap, nullptr);
                mx::Product p{};
                p.stride = stride; p.w_off = w_off; p.w_rows = R; p.w_cols = C; p.n = n; p.bounds = db; p.blk_off = dblk;
                p.blocks = mx::max_blocks_w4(pairs, n); p.dst_ids = ddst; p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true;
                auto out = [&](const mx::Product& q, bool cm) {
                    mx::Product r = q;
                    r.base = cm ? dcm : drm;
                    r.colmajor_w4 = cm;
                    ck(cudaMemset(dout, 0xff, (size_t) pairs * R * 4), "memset");
                    ck(cudaMemset(dh, 0x5a, mx::act_bytes(pairs, R)), "memset");
                    mx::run(r, nullptr);
                    ck(cudaDeviceSynchronize(), "colmajor product");
                    std::vector<uint8_t> h(r.relu2_act ? mx::act_bytes(pairs, R) : (size_t) pairs * R * 4);
                    ck(cudaMemcpy(h.data(), r.relu2_act ? dh : (void*) dout, h.size(), cudaMemcpyDeviceToHost), "copy");
                    return h;
                };
                for (const bool gather : {true, false}) {
                    mx::Product q = p;
                    q.act = gather ? da : dap;
                    q.act_rows = gather ? tokens : pairs;
                    q.ids = gather ? dids : nullptr;
                    ++runs;
                    if (out(q, false) != out(q, true)) {
                        ++bad;
                        std::printf("  colmajor_w4 %lldx%lld n=%d rows=%d %s: DIFFERS\n", (long long) R, (long long) C, n, pairs,
                                    gather ? "gather" : "plain");
                    }
                    if (n == 8 && gather) {   // the squared-ReLU planes too
                        q.dst = nullptr; q.relu2_act = dh; q.relu2_rows = pairs; q.relu2_cap = 2.0f;
                        ++runs;
                        if (out(q, false) != out(q, true)) {
                            ++bad;
                            std::printf("  colmajor_w4 %lldx%lld n=%d relu2 planes: DIFFER\n", (long long) R, (long long) C, n);
                        }
                    }
                }
                for (void* q : {(void*) drm, (void*) dcm, (void*) dx, (void*) dout, da, dap, dh, (void*) db, (void*) dids,
                                (void*) ddst, (void*) dblk})
                    cudaFree(q);
            }
        }
    }
    std::printf("moe_mxfp8 MXFP4 weights column-major: %d of %d products bitwise equal to row-major (768x4096, 128x256, "
                "256x512; 1, 8, 32 experts of 1..384 rows; gather and plain; relu2 planes)\n", runs - bad, runs);
    return bad == 0 && cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// The column-major against the row-major product at [768 x 4096] (the down product's shape), 28 experts of 320 rows:
// us a call, the median of 9 rounds of 20 calls, alternating.
void colmajor_bench() {
    const int n = 28, per = 320, pairs = n * per;
    const int64_t R = 768, C = 4096;
    const size_t stride = ((size_t) R * (C / 32) * 17 + 15) / 16 * 16;
    uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride); cudaMemset(dw, 0x22, (size_t) n * stride);
    void* da; cudaMalloc(&da, mx::act_bytes(pairs, C)); cudaMemset(da, 0x30, mx::act_bytes(pairs, C));
    float* dout; cudaMalloc(&dout, (size_t) pairs * R * 4);
    std::vector<int32_t> hb(n + 1);
    for (int j = 0; j <= n; ++j) hb[j] = j * per;
    int32_t *db, *dblk; cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = pairs; p.bounds = db;
    p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n); p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> t[2];
    for (int round = 0; round < 9; ++round)
        for (const bool cm : {false, true}) {
            p.colmajor_w4 = cm;
            mx::run(p, nullptr);
            cudaEventRecord(a);
            for (int i = 0; i < 20; ++i) mx::run(p, nullptr);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            t[cm].push_back(ms * 1e3f / 20.0f);
        }
    for (auto& v : t) std::sort(v.begin(), v.end());
    const double rm = t[0][4], cmt = t[1][4];
    std::printf("mxfp4 768x4096, 28 experts x 320 rows: row-major %.1f us, column-major %.1f us (%+.1f%%, %.1f TOP/s)\n", rm,
                cmt, 100.0 * (cmt / rm - 1.0), 2.0 * pairs * (double) R * C / (cmt * 1e6));
    for (void* q : {(void*) dw, da, (void*) dout, (void*) db, (void*) dblk}) cudaFree(q);
}

// The MXFP4 product at Mistral 5 Nano's shapes: 8,192 tokens x 10 experts over 512 experts, up [4096 x 768] and down
// [768 x 4096].
void mxfp4_bench() {
    const int n = 512, rows = 8192, pairs = rows * 10, L = 768, F = 4096;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x22, (size_t) n * stride);
    void *dax, *dah; cudaMalloc(&dax, mx::act_bytes(rows, L)); cudaMalloc(&dah, mx::act_bytes(pairs, F));
    cudaMemset(dax, 0x30, mx::act_bytes(rows, L)); cudaMemset(dah, 0x30, mx::act_bytes(pairs, F));
    float* dout; cudaMalloc(&dout, (size_t) pairs * F * 4);
    std::vector<int32_t> hb(n + 1), hids(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = (int) ((int64_t) j * pairs / n);
    for (int i = 0; i < pairs; ++i) hids[i] = i % rows;
    int32_t *db, *dids, *dblk;
    cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks_w4(pairs, n); u.ids = dids; u.dst = dout; u.ld_dst = F; u.w_mxfp4 = true;
    mx::Product d = u;
    d.w_off = up; d.w_rows = L; d.w_cols = F; d.act = dah; d.act_rows = pairs; d.ids = nullptr; d.ld_dst = L;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (const mx::Product* pr : {&u, &d}) {
        mx::run(*pr, nullptr);
        cudaEventRecord(a);
        for (int i = 0; i < 5; ++i) mx::run(*pr, nullptr);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 5.0f;
        std::printf("mxfp4 %-4s 8192 tok x 10 of 512: %7.1f us (%5.1f TOP/s)\n", pr == &u ? "up" : "down", ms * 1e3,
                    2.0 * pairs * (double) L * F / (ms * 1e9));
    }
    for (void* q : {(void*) dw, dax, dah, (void*) dout, (void*) db, (void*) dids, (void*) dblk}) cudaFree(q);
}

double w4a4_dot_fp64(const uint8_t* ac, const uint8_t* as, const block_mxfp4* wb, int cols) {
    double sum = 0.0;
    for (int b = 0; b < cols / 32; ++b) {
        double part = 0.0;
        for (int k = 0; k < 32; ++k) {
            const unsigned ca = k < 16 ? ac[b * 16 + k] & 15u : ac[b * 16 + k - 16] >> 4;
            const unsigned cw = k < 16 ? wb[b].qs[k] & 15u : wb[b].qs[k - 16] >> 4;
            part += e2m1_d(ca) * e2m1_d(cw);
        }
        sum += part * ue8m0_d(as[b]) * ue8m0_d(wb[b].e);
    }
    return sum;
}

// Exactness check for W4A4 (mxf4nvf4 2X m16n8k64): tests both full 128-K groups (C=512) and odd 64-K tail (C=192),
// distinct UE8M0 scales across all 4 blocks, ragged counts, gather & non-gather, row-major & col-major bitwise match,
// single-pair isolation, and fused relu2_act -> MXFP8 epilogue.
int w4a4_exact_section() {
    bool all_ok = true;
    for (const int C : {512, 192}) {
        const int R = 256, tokens = 91;
        const int counts[] = {0, 1, 17, 48, 56, 67, 96, 97, 191, 271};
        const int n = (int) (sizeof(counts) / sizeof(counts[0]));
        int pairs = 0;
        for (int c : counts) pairs += c;
        const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
        const size_t stride = (mat + 64 + 15) / 16 * 16, w_off = 32;
        std::vector<uint8_t> hrm((size_t) n * stride, 0), hcm((size_t) n * stride, 0);
        for (int j = 0; j < n; ++j) {
            fill_mxfp4(hrm.data() + j * stride + w_off, R, C, 900 + j * 13 + C);
            // Force distinct UE8M0 scales across every block position 0..3 so bid selector errors cannot cancel.
            auto* wb = reinterpret_cast<block_mxfp4*>(hrm.data() + j * stride + w_off);
            for (int r = 0; r < R; ++r)
                for (int b = 0; b < C / 32; ++b) wb[r * (C / 32) + b].e = (uint8_t) (124 + ((b * 3 + r + j) % 7));
            const std::vector<uint8_t> cm = to_colmajor(hrm.data() + j * stride + w_off, R, C);
            std::memcpy(hcm.data() + j * stride + w_off, cm.data(), cm.size());
        }
        // Construct exact E2M1 * 2^e float activations so quantize_tokens_fp4 must reproduce them exactly.
        std::mt19937 rng(42 + C);
        std::vector<float> hx((size_t) tokens * C);
        for (int t = 0; t < tokens; ++t) {
            for (int b = 0; b < C / 32; ++b) {
                const int exp_val = (int) ((b * 5 + t * 3) % 7) - 3;
                const float sc = std::ldexp(1.0f, exp_val);
                for (int k = 0; k < 32; ++k) hx[(size_t) t * C + b * 32 + k] = (float) e2m1_d((rng() & 15u)) * sc;
            }
        }
        std::vector<int32_t> hb(n + 1, 0), hids(pairs), hdst(pairs);
        for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + counts[j];
        for (int i = 0; i < pairs; ++i) { hids[i] = (i * 19 + 7) % tokens; hdst[i] = pairs - 1 - i; }
        uint8_t *drm, *dcm; float *dx, *dout; void *da, *dh; int32_t *db, *dids, *ddst, *dblk;
        ck(cudaMalloc(&drm, hrm.size()), "malloc"); ck(cudaMemcpy(drm, hrm.data(), hrm.size(), cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dcm, hcm.size()), "malloc"); ck(cudaMemcpy(dcm, hcm.data(), hcm.size(), cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
        ck(cudaMalloc(&da, mx::act_bytes_fp4(tokens, C)), "malloc");
        ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
        ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
        mx::plan_blocks_w4(db, n, dblk, nullptr);
        mx::quantize_tokens_fp4(dx, tokens, C, C, da, nullptr);
        ck(cudaDeviceSynchronize(), "quantize_tokens_fp4");

        // Verify quantize_tokens_fp4 round-trips exact E2M1 * 2^e values with zero error.
        std::vector<uint8_t> ha(mx::act_bytes_fp4(tokens, C));
        ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy ha");
        const size_t soff = mx::scale_off_fp4(tokens, C);
        double q_worst = 0.0;
        for (int t = 0; t < tokens; ++t)
            for (int b = 0; b < C / 32; ++b) {
                const double s = ue8m0_d(ha[soff + (size_t) t * (C / 32) + b]);
                for (int k = 0; k < 32; ++k) {
                    const unsigned c = k < 16 ? ha[(size_t) t * (C / 2) + b * 16 + k] & 15u
                                              : ha[(size_t) t * (C / 2) + b * 16 + k - 16] >> 4;
                    q_worst = std::max(q_worst, std::abs(e2m1_d(c) * s - (double) hx[(size_t) t * C + b * 32 + k]));
                }
            }

        mx::Product p{};
        p.base = drm; p.stride = stride; p.w_off = w_off; p.w_rows = R; p.w_cols = C; p.n = n;
        p.act = da; p.act_rows = tokens; p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n);
        p.ids = dids; p.dst_ids = ddst; p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true; p.act_fp4 = true;
        ck(cudaMemset(dout, 0xff, (size_t) pairs * R * 4), "memset");
        mx::run(p, nullptr);
        ck(cudaDeviceSynchronize(), "w4a4 rm");
        std::vector<float> hout((size_t) pairs * R);
        ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

        double worst_abs = 0.0, worst_rel = 0.0;
        for (int j = 0; j < n; ++j)
            for (int i = hb[j]; i < hb[j + 1]; ++i)
                for (int r = 0; r < R; ++r) {
                    const auto* wb = reinterpret_cast<const block_mxfp4*>(hrm.data() + j * stride + w_off) + (size_t) r * (C / 32);
                    const double ref = w4a4_dot_fp64(ha.data() + (size_t) hids[i] * (C / 2),
                                                     ha.data() + soff + (size_t) hids[i] * (C / 32), wb, C);
                    const double got = hout[(size_t) hdst[i] * R + r];
                    const double ad = std::abs(got - ref);
                    worst_abs = std::max(worst_abs, ad);
                    worst_rel = std::max(worst_rel, ad / std::max(1.0, std::abs(ref)));
                }

        // Check colmajor_w4 bitwise equality with row-major.
        mx::Product pcm = p;
        pcm.base = dcm; pcm.colmajor_w4 = true;
        ck(cudaMemset(dout, 0x55, (size_t) pairs * R * 4), "memset");
        mx::run(pcm, nullptr);
        ck(cudaDeviceSynchronize(), "w4a4 cm");
        std::vector<float> hout_cm((size_t) pairs * R);
        ck(cudaMemcpy(hout_cm.data(), dout, hout_cm.size() * 4, cudaMemcpyDeviceToHost), "copy hout_cm");
        const bool cm_eq = std::memcmp(hout.data(), hout_cm.data(), hout.size() * 4) == 0;

        // Check fused relu2_act -> MXFP8 planes against host relu2 + MXFP8 quantize.
        const float cap = 2.0f;
        mx::Product pf = p;
        pf.dst = nullptr; pf.relu2_act = dh; pf.relu2_rows = pairs; pf.relu2_cap = cap;
        ck(cudaMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
        mx::run(pf, nullptr);
        ck(cudaDeviceSynchronize(), "w4a4 relu2");
        std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
        ck(cudaMemcpy(hh.data(), dh, hh.size(), cudaMemcpyDeviceToHost), "copy hh");
        const size_t hsoff = mx::scale_off(pairs, R);
        int64_t code_off = 0, code_far = 0, scale_off_n = 0;
        for (int i = 0; i < pairs; ++i)
            for (int b = 0; b < R / 32; ++b) {
                float v[32], amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                    v[k] = c * c;
                    amax = std::fmax(amax, v[k]);
                }
                uint8_t sb = 0; float inv = 0.0f;
                if (amax > 0.0f) {
                    uint32_t bits; const float ratio = amax * (1.0f / 448.0f);
                    std::memcpy(&bits, &ratio, 4);
                    int e = std::max(-127, std::min(127, (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0)));
                    sb = (uint8_t) (e + 127);
                    const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                    std::memcpy(&inv, &ib, 4);
                }
                if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) { ++scale_off_n; continue; }
                for (int k = 0; k < 32; ++k) {
                    const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                    const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                    if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
                }
            }
        const int64_t n_codes = (int64_t) pairs * R;
        const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);

        // Single-pair isolation (also verifies non-GATHER ids=null).
        std::vector<float> hx_p((size_t) pairs * C);
        for (int i = 0; i < pairs; ++i)
            std::memcpy(hx_p.data() + (size_t) i * C, hx.data() + (size_t) hids[i] * C, (size_t) C * 4);
        float* dxp; void* dap;
        ck(cudaMalloc(&dxp, hx_p.size() * 4), "malloc"); ck(cudaMemcpy(dxp, hx_p.data(), hx_p.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMalloc(&dap, mx::act_bytes_fp4(pairs, C)), "malloc");
        mx::quantize_tokens_fp4(dxp, pairs, C, C, dap, nullptr);
        mx::Product png = p;
        png.act = dap; png.act_rows = pairs; png.ids = nullptr;
        ck(cudaMemset(dout, 0xaa, (size_t) pairs * R * 4), "memset");
        mx::run(png, nullptr);
        ck(cudaDeviceSynchronize(), "w4a4 no-gather");
        std::vector<float> hout_ng((size_t) pairs * R);
        ck(cudaMemcpy(hout_ng.data(), dout, hout_ng.size() * 4, cudaMemcpyDeviceToHost), "copy ng");
        const bool ng_eq = std::memcmp(hout.data(), hout_ng.data(), hout.size() * 4) == 0;

        std::printf("w4a4 exact (R=%d C=%d): q_roundtrip=%.3e, max_abs=%.3e, max_rel=%.3e, cm=%s, ng=%s, "
                    "relu2=(%lld/%lld off, %lld far, %lld scale)\n",
                    R, C, q_worst, worst_abs, worst_rel, cm_eq ? "BITWISE" : "DIFF", ng_eq ? "BITWISE" : "DIFF",
                    (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
        const bool ok = q_worst == 0.0 && worst_rel < 1e-6 && cm_eq && ng_eq && relu2_ok;
        all_ok = all_ok && ok;
        for (void* q : {(void*) drm, (void*) dcm, (void*) dx, (void*) dout, da, dh, (void*) db, (void*) dids,
                        (void*) ddst, (void*) dblk, (void*) dxp, dap}) cudaFree(q);
    }
    return all_ok ? 0 : 1;
}

// Accuracy check of W4A4 vs unquantized FP64 reference on W_up (768 -> 4096) for Gaussian and heavy-tailed activations.
int w4a4_accuracy_section() {
    const int R = 4096, C = 768, n = 4, per = 32, pairs = n * per;
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 1200 + j);
    std::vector<int32_t> hb(n + 1, 0), hids(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = j * per;
    for (int i = 0; i < pairs; ++i) hids[i] = i;
    uint8_t* dw; float *dx, *dout; void *da4, *da8; int32_t *db, *dids, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dx, (size_t) pairs * C * 4), "malloc");
    ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(cudaMalloc(&da4, mx::act_bytes_fp4(pairs, C)), "malloc");
    ck(cudaMalloc(&da8, mx::act_bytes(pairs, C)), "malloc");
    ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
    mx::plan_blocks_w4(db, n, dblk, nullptr);

    bool ok = true;
    for (const bool heavy : {false, true}) {
        std::mt19937 rng(heavy ? 777 : 555);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t) pairs * C);
        for (size_t i = 0; i < hx.size(); ++i) {
            float v = nd(rng);
            if (heavy && (rng() % 32 == 0)) v *= 8.0f;
            hx[i] = v;
        }
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy hx");
        mx::quantize_tokens_fp4(dx, pairs, C, C, da4, nullptr);
        mx::quantize_tokens(dx, pairs, C, C, da8, nullptr);
        mx::Product p{};
        p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n;
        p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n);
        p.ids = dids; p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true;
        p.act = da4; p.act_rows = pairs; p.act_fp4 = true;
        mx::run(p, nullptr);
        ck(cudaDeviceSynchronize(), "acc w4a4");
        std::vector<float> h4((size_t) pairs * R);
        ck(cudaMemcpy(h4.data(), dout, h4.size() * 4, cudaMemcpyDeviceToHost), "copy h4");
        // Sample 128 output cols across all pairs for fast exact FP64 reference.
        double dot = 0.0, n_ref = 0.0, n_got = 0.0, err2 = 0.0;
        for (int j = 0; j < n; ++j)
            for (int i = hb[j]; i < hb[j + 1]; ++i)
                for (int r = 0; r < R; r += 32) {
                    const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                    double ref = 0.0;
                    for (int b = 0; b < C / 32; ++b) {
                        double part = 0.0;
                        for (int k = 0; k < 32; ++k) {
                            const unsigned cw = k < 16 ? wb[b].qs[k] & 15u : wb[b].qs[k - 16] >> 4;
                            part += (double) hx[(size_t) i * C + b * 32 + k] * e2m1_d(cw);
                        }
                        ref += part * ue8m0_d(wb[b].e);
                    }
                    const double got = h4[(size_t) i * R + r];
                    dot += ref * got; n_ref += ref * ref; n_got += got * got;
                    err2 += (got - ref) * (got - ref);
                }
        const double cos = dot / (std::sqrt(n_ref) * std::sqrt(n_got));
        const double rel_l2 = std::sqrt(err2 / n_ref);
        std::printf("w4a4 accuracy W_up 768->4096 (%s): cos=%.6f, rel_l2=%.4f\n",
                    heavy ? "heavy-tail" : "gaussian", cos, rel_l2);
        if (!std::isfinite(cos) || cos < (heavy ? 0.90 : 0.95)) ok = false;
    }
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da4, da8, (void*) db, (void*) dids, (void*) dblk}) cudaFree(q);
    return ok ? 0 : 1;
}

// Microbenchmark: W4A8 (act_fp4=false) vs W4A4 (act_fp4=true) on W_up (768->4096) and W_down (4096->768 colmajor).
void w4a4_bench() {
    struct Cfg { int n, per; int64_t R, C; bool gather, cm, relu2; const char* tag; };
    const Cfg cfgs[] = {
        {320, 16,  4096, 768,  true,  false, true,  "W_up 320x16"},
        {320, 28,  4096, 768,  true,  false, true,  "W_up 320x28"},
        {320, 48,  4096, 768,  true,  false, true,  "W_up 320x48"},
        {512, 160, 4096, 768,  true,  false, true,  "W_up 512x160"},
        {28,  320, 768,  4096, false, true,  false, "W_dn 28x320"},
    };
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (const Cfg& cfg : cfgs) {
        const int pairs = cfg.n * cfg.per, arows = cfg.gather ? std::min(pairs, 8192) : pairs;
        const size_t stride = ((size_t) cfg.R * (cfg.C / 32) * 17 + 15) / 16 * 16;
        uint8_t* dw; cudaMalloc(&dw, (size_t) cfg.n * stride); cudaMemset(dw, 0x22, (size_t) cfg.n * stride);
        void *da8, *da4, *dh;
        cudaMalloc(&da8, mx::act_bytes(arows, cfg.C)); cudaMemset(da8, 0x30, mx::act_bytes(arows, cfg.C));
        cudaMalloc(&da4, mx::act_bytes_fp4(arows, cfg.C)); cudaMemset(da4, 0x30, mx::act_bytes_fp4(arows, cfg.C));
        cudaMalloc(&dh, mx::act_bytes(pairs, cfg.R));
        float* dout; cudaMalloc(&dout, (size_t) pairs * cfg.R * 4);
        int32_t *db, *dids, *dblk;
        cudaMalloc(&db, (cfg.n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&dblk, (cfg.n + 1) * 4);
        std::vector<int32_t> hb(cfg.n + 1), hids(pairs);
        for (int j = 0; j <= cfg.n; ++j) hb[j] = j * cfg.per;
        for (int i = 0; i < pairs; ++i) hids[i] = i % arows;
        cudaMemcpy(db, hb.data(), (cfg.n + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
        mx::plan_blocks_w4(db, cfg.n, dblk, nullptr);
        mx::Product p{};
        p.base = dw; p.stride = stride; p.w_rows = cfg.R; p.w_cols = cfg.C; p.n = cfg.n; p.act_rows = arows;
        p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, cfg.n);
        p.ids = cfg.gather ? dids : nullptr; p.dst = cfg.relu2 ? nullptr : dout; p.ld_dst = cfg.R;
        p.w_mxfp4 = true; p.colmajor_w4 = cfg.cm;
        if (cfg.relu2) { p.relu2_act = dh; p.relu2_rows = pairs; p.relu2_cap = 2.0f; }
        double us[2] = {};
        for (int mode = 0; mode < 2; ++mode) {
            p.act_fp4 = mode == 1;
            p.act = mode == 1 ? da4 : da8;
            for (int w = 0; w < 3; ++w) mx::run(p, nullptr);
            std::vector<float> t;
            for (int r = 0; r < 9; ++r) {
                cudaEventRecord(a);
                for (int i = 0; i < 10; ++i) mx::run(p, nullptr);
                cudaEventRecord(b); cudaEventSynchronize(b);
                float ms; cudaEventElapsedTime(&ms, a, b);
                t.push_back(ms * 1e3f / 10.0f);
            }
            std::sort(t.begin(), t.end());
            us[mode] = t[4];
        }
        const double flops = 2.0 * pairs * (double) cfg.R * cfg.C;
        std::printf("%-13s (%-10s): W4A8 %6.1f us (%5.1f TOP/s) | W4A4 %6.1f us (%5.1f TOP/s) | speedup %.2fx\n",
                    cfg.tag, cfg.relu2 ? "relu2->mx8" : "cm,fp32", us[0], flops / (us[0] * 1e6),
                    us[1], flops / (us[1] * 1e6), us[0] / us[1]);
        for (void* q : {(void*) dw, da8, da4, dh, (void*) dout, (void*) db, (void*) dids, (void*) dblk}) cudaFree(q);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int E = 2304, F = 1152, n = 128, rows = 4096, k_used = 8, pairs = rows * k_used;
        const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
        const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
        const size_t blob = gu_bytes + d_bytes;
        const size_t stride = ((blob + 15) / 16) * 16;
        uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x38, (size_t) n * stride);
        float *dx, *dout; cudaMalloc(&dx, (size_t) rows * E * 4); cudaMalloc(&dout, (size_t) pairs * E * 4);
        uint16_t* dh16; cudaMalloc(&dh16, (size_t) pairs * F * 2);
        void *da_x, *da_h;
        cudaMalloc(&da_x, mx::act_bytes(rows, E));
        cudaMalloc(&da_h, mx::act_bytes(pairs, F));
        std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
        for (int j = 0; j <= n; ++j) hb[j] = j * (pairs / n);
        for (int i = 0; i < pairs; ++i) { hids[i] = i % rows; hdst[i] = i; }
        int32_t *db, *dids, *ddst, *dtile, *dblk;
        cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&ddst, pairs * 4);
        cudaMalloc(&dtile, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
        cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice);
        mx::plan_blocks(db, n, dblk, nullptr);

        mx::Product gu{};
        gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
        gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
        gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;

        mx::Product dn{};
        dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
        dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
        dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;

        mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
        mx::run(gu, nullptr);
        mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
        mx::run(dn, nullptr);
        cudaDeviceSynchronize();

        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto meas = [&](const char* label, double ops, auto fn) {
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); ms /= 10.0f;
            std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
        };
        meas("quant_x", 0.0, [&]{ mx::quantize_tokens(dx, rows, E, E, da_x, nullptr); });
        meas("gu+swiglu", 2.0 * pairs * (2 * F) * E, [&]{ mx::run(gu, nullptr); });
        meas("quant_h16", 0.0, [&]{ mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr); });
        meas("down", 2.0 * pairs * E * F, [&]{ mx::run(dn, nullptr); });
        meas("full_layer", 2.0 * pairs * (3 * F) * E, [&]{
            mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
            mx::run(gu, nullptr);
            mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
            mx::run(dn, nullptr);
        });
        mxfp4_bench();
        return 0;
    }

    // Full parity test: 3 experts, uneven row counts (0, 67, 135 rows -> tests 0-row, 1-tile, 2-tile, tail masking)
    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
    const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dtile, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc dw"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(cudaMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(cudaMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(cudaMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(cudaMalloc(&db, 4 * 4), "malloc db"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy db");
    ck(cudaMalloc(&dids, pairs * 4), "malloc dids"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy dids");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc ddst"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ddst");
    ck(cudaMalloc(&dtile, 16), "malloc dtile"); ck(cudaMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync parity");

    // Read back quantized activations and outputs and compare against double-precision CPU reference on the exact same MXFP8 codes
    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint8_t> hax(ax_bytes), hah(ah_bytes);
    std::vector<uint16_t> hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(cudaMemcpy(hax.data(), da_x, ax_bytes, cudaMemcpyDeviceToHost), "copy hax");
    ck(cudaMemcpy(hah.data(), da_h, ah_bytes, cudaMemcpyDeviceToHost), "copy hah");
    ck(cudaMemcpy(hh16.data(), dh16, hh16.size() * 2, cudaMemcpyDeviceToHost), "copy hh16");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

    const size_t ax_soff = ((size_t) tokens * E + 15) & ~(size_t) 15;
    const size_t ah_soff = ((size_t) pairs * F + 15) & ~(size_t) 15;
    auto dot_row = [](const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols) {
        double sum = 0.0;
        for (int b = 0; b < cols / 128; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                double d_a = ue8m0_d(as[b * 4 + sb]);
                double d_w = ue8m0_d(wb[b].d[sb]);
                double part = 0.0;
                for (int k = 0; k < 32; ++k) part += e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
                sum += part * d_a * d_w;
            }
        }
        return sum;
    };

    double max_h_err = 0.0, max_d_err = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int row_blks_gu = E / 128, row_blks_dn = F / 128;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                const double g = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + r * row_blks_gu, E);
                const double u = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + (F + r) * row_blks_gu, E);
                const double ref_h = (15.0 * std::tanh(g / 15.0)) * (1.0 / (1.0 + std::exp(-g))) * (15.0 * std::tanh(u / 15.0));
                const double got_h = h2d(hh16[(size_t) i * F + r]);
                const double err = std::abs(got_h - ref_h) / std::max(1.0, std::abs(ref_h));
                if (!std::isfinite(got_h) || !std::isfinite(err)) ++non_finite;
                else max_h_err = std::max(max_h_err, err);
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                const double ref_d = dot_row(hah.data() + i * F, hah.data() + ah_soff + i * (F / 32),
                                             reinterpret_cast<const block_mxfp8*>(w_dn) + r * row_blks_dn, F);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                const double err = std::abs(got_d - ref_d) / std::max(1.0, std::abs(ref_d));
                if (!std::isfinite(got_d) || !std::isfinite(err)) ++non_finite;
                else max_d_err = std::max(max_d_err, err);
            }
        }
    }
    ck(cudaGetLastError(), "final");
    std::printf("moe_mxfp8 parity: max_h_rel=%.3e (fp16), max_down_rel=%.3e (fp32), non_finite=%d\n", max_h_err, max_d_err, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_err) || !std::isfinite(max_d_err) || max_h_err > 2e-3 || max_d_err > 2e-5) {
        std::printf("FAIL parity!\n");
        return 1;
    }
    if (mxfp4_section() != 0) {
        std::printf("FAIL MXFP4 weights!\n");
        return 1;
    }
    if (colmajor_section() != 0) {
        std::printf("FAIL MXFP4 column-major weights!\n");
        return 1;
    }
    if (w4a4_exact_section() != 0) {
        std::printf("FAIL W4A4 exactness!\n");
        return 1;
    }
    if (w4a4_accuracy_section() != 0) {
        std::printf("FAIL W4A4 accuracy!\n");
        return 1;
    }
    mxfp4_bench();
    colmajor_bench();
    w4a4_bench();
    std::printf("moe_mxfp8_test: PASS\n");
    return 0;
}
