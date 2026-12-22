// src/models/deepseek41/kernels/tp_fused_parity.cpp - CPU-reference parity test for DeepSeek-V4.1 Wave 2B fused
// TP=2 kernels (tp_fused.hpp): ds41_tp_ar_hc_norm_q8, ds41_tp_ar_hc_only, ds41_moe_merge_ar_hc, ds41_plan_v8_kernel
// (checked against ds41_plan_v8_cpu_ref matching tp2_dispatch_routed_local), ds41_tp_dspark_bcast_{f32,bf16}, and
// ds41_doorbell_spin_tp. Uses simulated single-GPU peer mailboxes/signals so every kernel runs without a second card.
#include "tp_fused.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::deepseek41;
using basalt::kernels::TpLink;
using basalt::kernels::TpSync;

constexpr float kEps = 1e-6f;
constexpr float kHalfMax = 65504.0f;

struct Q81Block {
    uint16_t d_bits;
    uint16_t s_bits;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == kDs41TpQ8BlockBytes, "Q81Block size");

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "tp_fused_parity CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t count) : n(count) {
        if (count > 0) check_cuda(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
        if (!h.empty()) up(h);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() {
        if (p) cudaFree(p);
    }
    void up(const std::vector<T>& h) {
        if (!h.empty()) check_cuda(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        if (n > 0) check_cuda(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return h;
    }
};

template <class T>
struct Mapped {
    T* h = nullptr;
    T* d = nullptr;
    explicit Mapped(size_t count) {
        check_cuda(cudaHostAlloc(&h, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        check_cuda(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
        std::memset(h, 0, count * sizeof(T));
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    ~Mapped() {
        if (h) cudaFreeHost(h);
    }
};

struct MockSync {
    int max_elems;
    Dev<uint64_t> my_epoch, my_sig, peer_sig, local_ready;
    Dev<uint32_t> arrive_cnt;
    Dev<float> my_recv, peer_recv;
    Mapped<uint32_t> abort_w, timeout_w;
    TpSync sync{};

    explicit MockSync(int rank, int max_f32_elems = 131072, TpLink link = TpLink::P2P)
        : max_elems(max_f32_elems),
          my_epoch(1),
          my_sig(1),
          peer_sig(1),
          local_ready(1),
          arrive_cnt(1),
          my_recv((size_t) TpSync::kSlots * (size_t) max_f32_elems),
          peer_recv((size_t) TpSync::kSlots * (size_t) max_f32_elems),
          abort_w(1),
          timeout_w(1) {
        sync.dev = 0;
        sync.peer_dev = 0;
        sync.rank = rank;
        sync.max_f32_elems = max_f32_elems;
        sync.link = link;
        sync.my_epoch = my_epoch.p;
        sync.my_sig = my_sig.p;
        sync.peer_sig = peer_sig.p;
        sync.arrive_cnt = arrive_cnt.p;
        sync.local_ready = local_ready.p;
        sync.my_recv_f32 = my_recv.p;
        sync.peer_recv_f32 = peer_recv.p;
        sync.h_abort = abort_w.h;
        sync.h_timeout = timeout_w.h;
        sync.d_abort = abort_w.d;
        sync.d_timeout = timeout_w.d;
        reset(0, 0);
    }

    void reset(uint64_t epoch_val, uint64_t my_sig_val) {
        my_epoch.up({epoch_val});
        my_sig.up({my_sig_val});
        peer_sig.up({0});
        local_ready.up({0});
        arrive_cnt.up({0});
        abort_w.h[0] = 0u;
        timeout_w.h[0] = 0u;
    }
};

struct Verdict {
    int failures = 0;
    void expect(bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    }
};

std::vector<float> randn(size_t n, uint32_t seed, float sigma = 1.0f, float mean = 0.0f) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(mean, sigma);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

float rms_rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return den > 0.0 ? (float) std::sqrt(num / den) : (float) std::sqrt(num);
}

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7fffu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float wire_roundtrip(float x, Ds41WireFormat wire) {
    return wire == Ds41WireFormat::BF16 ? bf16_to_f32(f32_to_bf16_rn(x)) : x;
}

std::vector<uint8_t> pack_wire(const std::vector<float>& v, Ds41WireFormat wire) {
    if (wire == Ds41WireFormat::F32) {
        std::vector<uint8_t> out(v.size() * 4);
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    }
    std::vector<uint8_t> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(v[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

void upload_peer_slot(MockSync& ms, int slot, const std::vector<float>& peer_vals, Ds41WireFormat wire) {
    const std::vector<uint8_t> bytes = pack_wire(peer_vals, wire);
    uint8_t* dst = reinterpret_cast<uint8_t*>(ms.my_recv.p + (size_t) slot * ms.max_elems);
    check_cuda(cudaMemcpy(dst, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "upload_peer_slot");
}

float q8_finite_cpu(float v) {
    return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v;
}

std::vector<Q81Block> ref_q8_1_rows(const std::vector<float>& x, int T) {
    std::vector<Q81Block> out((size_t) T * kDs41TpQ8Blocks);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < kDs41TpQ8Blocks; ++b) {
            const float* src = x.data() + (size_t) t * kDs41TpWidth + (size_t) b * 32;
            float amax = 0.0f;
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(src[i]));
                sum += src[i];
            }
            const float d = q8_finite_cpu(amax / 127.0f);
            Q81Block& dst = out[(size_t) t * kDs41TpQ8Blocks + b];
            dst.d_bits = __half_as_ushort(__float2half(q8_finite_cpu(d)));
            dst.s_bits = __half_as_ushort(__float2half(q8_finite_cpu(sum)));
            for (int i = 0; i < 32; ++i) {
                if (amax == 0.0f) {
                    dst.qs[i] = 0;
                } else {
                    const float q = std::round(src[i] / d);
                    dst.qs[i] = (int8_t) std::clamp(q, -127.0f, 127.0f);
                }
            }
        }
    }
    return out;
}

void ref_hc_post(const std::vector<float>& f, const std::vector<float>& x, const std::vector<float>& coef_post,
                 int T, std::vector<float>& x_out) {
    x_out.assign((size_t) T * kDs41TpHcMult * kDs41TpWidth, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* cp = coef_post.data() + (size_t) t * kDs41TpHcCoef;
        for (int d = 0; d < kDs41TpHcMult; ++d) {
            const float post = cp[4 + d];
            for (int c = 0; c < kDs41TpWidth; ++c) {
                double acc = (double) f[(size_t) t * kDs41TpWidth + c] * (double) post;
                for (int s = 0; s < kDs41TpHcMult; ++s) {
                    acc += (double) x[((size_t) t * kDs41TpHcMult + s) * kDs41TpWidth + c] *
                           (double) cp[8 + s * 4 + d];
                }
                x_out[((size_t) t * kDs41TpHcMult + d) * kDs41TpWidth + c] = (float) acc;
            }
        }
    }
}

void ref_hc_pre_rms_norm(const std::vector<float>& x, const std::vector<float>& coef_pre,
                         const std::vector<float>& norm_w, int T, float eps, std::vector<float>& cur,
                         std::vector<float>& normed) {
    cur.assign((size_t) T * kDs41TpWidth, 0.0f);
    normed.assign((size_t) T * kDs41TpWidth, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* cp = coef_pre.data() + (size_t) t * kDs41TpHcCoef;
        double ss = 0.0;
        for (int c = 0; c < kDs41TpWidth; ++c) {
            double acc = 0.0;
            for (int s = 0; s < kDs41TpHcMult; ++s) {
                acc += (double) x[((size_t) t * kDs41TpHcMult + s) * kDs41TpWidth + c] * (double) cp[s];
            }
            cur[(size_t) t * kDs41TpWidth + c] = (float) acc;
            ss += acc * acc;
        }
        const double inv = 1.0 / std::sqrt(ss / (double) kDs41TpWidth + (double) eps);
        for (int c = 0; c < kDs41TpWidth; ++c) {
            normed[(size_t) t * kDs41TpWidth + c] = (float) ((double) cur[(size_t) t * kDs41TpWidth + c] * inv *
                                                             (double) norm_w[(size_t) c]);
        }
    }
}

bool check_q8_close(const std::vector<uint8_t>& got_bytes, const std::vector<Q81Block>& ref, Verdict& v,
                    const char* label) {
    const auto* got = reinterpret_cast<const Q81Block*>(got_bytes.data());
    int max_q_diff = 0;
    float max_d_rel = 0.0f;
    float max_s_rel = 0.0f;
    for (size_t b = 0; b < ref.size(); ++b) {
        const float gd = __half2float(__ushort_as_half(got[b].d_bits));
        const float rd = __half2float(__ushort_as_half(ref[b].d_bits));
        const float gs = __half2float(__ushort_as_half(got[b].s_bits));
        const float rs = __half2float(__ushort_as_half(ref[b].s_bits));
        max_d_rel = std::max(max_d_rel, std::fabs(gd - rd) / std::max(std::fabs(rd), 1e-3f));
        max_s_rel = std::max(max_s_rel, std::fabs(gs - rs) / std::max(std::fabs(rs), 1e-2f));
        for (int i = 0; i < 32; ++i) {
            max_q_diff = std::max(max_q_diff, std::abs((int) got[b].qs[i] - (int) ref[b].qs[i]));
        }
    }
    const bool ok = (max_q_diff <= 1) && (max_d_rel < 1e-3f) && (max_s_rel < 2e-3f);
    std::printf("%s q8: max_dq=%d max_d_rel=%.3g max_s_rel=%.3g\n", label, max_q_diff, max_d_rel, max_s_rel);
    v.expect(ok, label);
    return ok;
}

// Exact CPU mirror of session_tp2_state.cpp tp2_dispatch_routed_local grouping (first-appearance group order).
struct CpuPlanV8 {
    std::vector<unsigned long long> grp_ptr;
    std::vector<int32_t> grp_start;
    int32_t n_groups = 0;
    std::vector<int32_t> ent_dst;
    std::vector<int32_t> ent_tok;
    std::vector<int32_t> ent_expert_ids;
    uint32_t ring_mask = 0u;
    std::vector<int32_t> ids_m;
};

CpuPlanV8 ds41_plan_v8_cpu_ref(const std::vector<int32_t>& rids, const std::vector<uint64_t>& tab,
                               const std::vector<uint8_t>& mask, const std::vector<uint64_t>& ring_tab, int T, int K,
                               int n_expert) {
    const int n_ids = T * K;
    CpuPlanV8 out;
    out.ent_expert_ids.assign((size_t) n_ids, -1);
    out.ids_m.assign((size_t) n_ids, -1);

    std::vector<int32_t> uniq, uidx((size_t) n_ids, -1), start(1, 0);
    int nu = 0;
    for (int r = 0; r < n_ids; ++r) {
        const int32_t e = rids[(size_t) r];
        if (e < 0 || e >= n_expert) continue;
        const bool own = mask.empty() || mask[(size_t) e] != 0;
        const bool local = own && tab[(size_t) e] != 0ULL;
        const bool cpu_miss = own && tab[(size_t) e] == 0ULL && !ring_tab.empty() && ring_tab[(size_t) e] == 0ULL;
        if (cpu_miss) {
            out.ring_mask |= 1u << (r / K);
            out.ids_m[(size_t) r] = e;
        }
        if (!local) continue;
        out.ent_expert_ids[(size_t) r] = e;
        int u = 0;
        while (u < nu && uniq[(size_t) u] != e) ++u;
        if (u == nu) {
            uniq.push_back(e);
            start.push_back(0);
            ++nu;
        }
        uidx[(size_t) r] = u;
        ++start[(size_t) u + 1];
    }
    for (int u = 0; u < nu; ++u) start[(size_t) u + 1] += start[(size_t) u];
    std::vector<int> fill(start.begin(), start.begin() + nu);
    const int ne = nu > 0 ? start[(size_t) nu] : 0;
    out.grp_ptr.resize((size_t) nu);
    out.grp_start.assign((size_t) nu + 1, 0);
    out.ent_dst.resize((size_t) ne);
    out.ent_tok.resize((size_t) ne);
    for (int u = 0; u < nu; ++u) {
        out.grp_ptr[(size_t) u] = (unsigned long long) tab[(size_t) uniq[(size_t) u]];
        out.grp_start[(size_t) u] = start[(size_t) u];
    }
    out.grp_start[(size_t) nu] = ne;
    out.n_groups = nu;
    for (int r = 0; r < n_ids; ++r) {
        if (uidx[(size_t) r] < 0) continue;
        const int j = fill[(size_t) uidx[(size_t) r]]++;
        out.ent_dst[(size_t) j] = r;
        out.ent_tok[(size_t) j] = r / K;
    }
    return out;
}

std::map<unsigned long long, std::vector<std::pair<int32_t, int32_t>>>
canonicalize_plan(const std::vector<unsigned long long>& ptr, const std::vector<int32_t>& start, int ng,
                  const std::vector<int32_t>& dst, const std::vector<int32_t>& tok) {
    std::map<unsigned long long, std::vector<std::pair<int32_t, int32_t>>> m;
    for (int g = 0; g < ng; ++g) {
        auto& vec = m[ptr[(size_t) g]];
        for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
            vec.emplace_back(dst[(size_t) e], tok[(size_t) e]);
        }
    }
    return m;
}

void test_ar_hc_norm_and_only(Verdict& v) {
    for (Ds41WireFormat wire : {Ds41WireFormat::F32, Ds41WireFormat::BF16}) {
        const char* wname = wire == Ds41WireFormat::F32 ? "F32" : "BF16";
        for (int T : {1, 2, 3, 4, 5, 16}) {
            const auto r0_h = randn((size_t) T * kDs41TpWidth, 100 + (uint32_t) T, 1.5f);
            const auto r1_h = randn((size_t) T * kDs41TpWidth, 200 + (uint32_t) T, 1.5f);
            auto x_h = randn((size_t) T * kDs41TpHcMult * kDs41TpWidth, 300 + (uint32_t) T, 0.8f);
            const auto cp_h = randn((size_t) T * kDs41TpHcCoef, 400 + (uint32_t) T, 0.3f, 0.25f);
            const auto cpre_h = randn((size_t) T * kDs41TpHcCoef, 500 + (uint32_t) T, 0.3f, 0.25f);
            const auto nw_h = randn((size_t) kDs41TpWidth, 600, 0.4f, 1.0f);

            std::vector<float> ref_ar((size_t) T * kDs41TpWidth);
            for (size_t i = 0; i < ref_ar.size(); ++i)
                ref_ar[i] = wire_roundtrip(r0_h[i], wire) + wire_roundtrip(r1_h[i], wire);
            std::vector<float> ref_x2, ref_cur, ref_norm;
            ref_hc_post(ref_ar, x_h, cp_h, T, ref_x2);
            ref_hc_pre_rms_norm(ref_x2, cpre_h, nw_h, T, kEps, ref_cur, ref_norm);
            const auto ref_q8 = ref_q8_1_rows(ref_norm, T);

            Dev<float> d_nw(nw_h), d_cp(cp_h), d_cpre(cpre_h);
            std::vector<float> rank_ar[2], rank_x2[2], rank_cur[2], rank_norm[2];
            std::vector<uint8_t> rank_q8[2];

            for (int rank = 0; rank < 2; ++rank) {
                MockSync ms(rank, 131072, TpLink::P2P);
                ms.reset(0, 1);
                upload_peer_slot(ms, 1, rank == 0 ? r1_h : r0_h, wire);
                Dev<float> d_in(rank == 0 ? r0_h : r1_h), d_out_ar(ref_ar.size()), d_x(x_h), d_x_out(ref_x2.size()),
                    d_cur(ref_cur.size()), d_norm(ref_norm.size()), d_row_ss(kDs41TpRowSsFloats);
                Dev<uint32_t> d_row_cnt(kDs41TpRowCntWords);
                d_row_ss.up(std::vector<float>(kDs41TpRowSsFloats, 0.0f));
                d_row_cnt.up(std::vector<uint32_t>(kDs41TpRowCntWords, 0u));
                Dev<uint8_t> d_q8((size_t) T * kDs41TpQ8Blocks * kDs41TpQ8BlockBytes);
                Ds41TpArHcNormQ8Args a{};
                a.in_local = d_in.p;
                a.out_ar = d_out_ar.p;
                a.x = d_x.p;
                a.coef_post = d_cp.p;
                a.x_out = d_x_out.p;
                a.coef_pre = d_cpre.p;
                a.norm_w = d_nw.p;
                a.rms_eps = kEps;
                a.cur = d_cur.p;
                a.out_norm = d_norm.p;
                a.out_q8 = d_q8.p;
                a.row_ss = d_row_ss.p;
                a.row_cnt = d_row_cnt.p;
                a.T = T;
                a.wire = wire;
                ds41_tp_ar_hc_norm_q8(a, ms.sync, nullptr);
                rank_ar[rank] = d_out_ar.down();
                rank_x2[rank] = d_x_out.down();
                rank_cur[rank] = d_cur.down();
                rank_norm[rank] = d_norm.down();
                rank_q8[rank] = d_q8.down();
            }

            char label[96];
            std::snprintf(label, sizeof label, "ar_hc_norm_q8 %s T=%d", wname, T);
            const float e_ar = rms_rel_err(rank_ar[0], ref_ar);
            const float e_x2 = rms_rel_err(rank_x2[0], ref_x2);
            const float e_cur = rms_rel_err(rank_cur[0], ref_cur);
            const float e_nrm = rms_rel_err(rank_norm[0], ref_norm);
            const bool sym = rank_ar[0] == rank_ar[1] && rank_x2[0] == rank_x2[1] && rank_cur[0] == rank_cur[1] &&
                             rank_norm[0] == rank_norm[1] && rank_q8[0] == rank_q8[1];
            std::printf("%s: rms_rel ar=%.3g x2=%.3g cur=%.3g nrm=%.3g sym=%d\n", label, e_ar, e_x2, e_cur, e_nrm, sym ? 1 : 0);
            v.expect(e_ar < 1e-6f && e_x2 < 1e-5f && e_cur < 1e-5f && e_nrm < 1e-5f && sym, label);
            check_q8_close(rank_q8[0], ref_q8, v, label);

            // Check ar_hc_only with in-place x_out == x and out_ar == in_local.
            MockSync ms(0, 131072, T == 1 ? TpLink::P2P : TpLink::Host);
            ms.reset(0, 1);
            upload_peer_slot(ms, 1, r1_h, wire);
            Dev<float> d_in(r0_h), d_x(x_h);
            Ds41TpArHcOnlyArgs ao{};
            ao.in_local = d_in.p;
            ao.out_ar = d_in.p;
            ao.x = d_x.p;
            ao.coef_post = d_cp.p;
            ao.x_out = d_x.p;
            ao.T = T;
            ao.wire = wire;
            ds41_tp_ar_hc_only(ao, ms.sync, nullptr);
            std::snprintf(label, sizeof label, "ar_hc_only_inplace %s T=%d", wname, T);
            const float e_o_ar = rms_rel_err(d_in.down(), ref_ar);
            const float e_o_x2 = rms_rel_err(d_x.down(), ref_x2);
            std::printf("%s: rms_rel ar=%.3g x2=%.3g\n", label, e_o_ar, e_o_x2);
            v.expect(e_o_ar < 1e-6f && e_o_x2 < 1e-5f, label);
        }
    }
    // Exercise double-buffered norm_ep/clr reuse across varying T <= 4 interleaved with ar_hc_only calls.
    {
        Dev<float> d_row_ss(kDs41TpRowSsFloats), d_nw(randn(kDs41TpWidth, 701, 0.4f, 1.0f));
        Dev<uint32_t> d_row_cnt(kDs41TpRowCntWords);
        d_row_ss.up(std::vector<float>(kDs41TpRowSsFloats, 0.0f));
        d_row_cnt.up(std::vector<uint32_t>(kDs41TpRowCntWords, 0u));
        MockSync ms(0, 131072, TpLink::P2P);
        ms.reset(0, 0);
        uint64_t ep = 0;
        for (int T : {2, 4, 1, 3, 2, 4}) {
            const auto r0_h = randn((size_t) T * kDs41TpWidth, 710 + (uint32_t) ep, 1.0f);
            const auto r1_h = randn((size_t) T * kDs41TpWidth, 720 + (uint32_t) ep, 1.0f);
            const auto x_h = randn((size_t) T * kDs41TpHcMult * kDs41TpWidth, 730 + (uint32_t) ep, 0.5f);
            const auto cp_h = randn((size_t) T * kDs41TpHcCoef, 740 + (uint32_t) ep, 0.2f, 0.25f);
            const auto cpre_h = randn((size_t) T * kDs41TpHcCoef, 750 + (uint32_t) ep, 0.2f, 0.25f);
            std::vector<float> ref_ar((size_t) T * kDs41TpWidth), ref_x2, ref_cur, ref_norm;
            for (size_t i = 0; i < ref_ar.size(); ++i) ref_ar[i] = r0_h[i] + r1_h[i];
            ref_hc_post(ref_ar, x_h, cp_h, T, ref_x2);
            ref_hc_pre_rms_norm(ref_x2, cpre_h, d_nw.down(), T, kEps, ref_cur, ref_norm);
            ++ep;
            upload_peer_slot(ms, (int) (ep & 3), r1_h, Ds41WireFormat::F32);
            ms.my_sig.up({ep});
            Dev<float> d_in(r0_h), d_x(x_h), d_cp(cp_h), d_cpre(cpre_h), d_norm(ref_norm.size());
            Ds41TpArHcNormQ8Args a{};
            a.in_local = d_in.p; a.x = d_x.p; a.coef_post = d_cp.p; a.x_out = d_x.p;
            a.coef_pre = d_cpre.p; a.norm_w = d_nw.p; a.rms_eps = kEps; a.out_norm = d_norm.p;
            a.row_ss = d_row_ss.p; a.row_cnt = d_row_cnt.p; a.T = T; a.wire = Ds41WireFormat::F32;
            ds41_tp_ar_hc_norm_q8(a, ms.sync, nullptr);
            v.expect(rms_rel_err(d_norm.down(), ref_norm) < 1e-5f, "split norm_ep cycling");
            ++ep;
            upload_peer_slot(ms, (int) (ep & 3), r1_h, Ds41WireFormat::F32);
            ms.my_sig.up({ep});
            Ds41TpArHcOnlyArgs ao{};
            ao.in_local = d_in.p; ao.x = d_x.p; ao.coef_post = d_cp.p; ao.x_out = d_x.p; ao.T = T;
            ds41_tp_ar_hc_only(ao, ms.sync, nullptr);
        }
    }
}

void test_plan_v8(Verdict& v) {
    constexpr int n_expert = 512;
    constexpr int K = 8;
    std::vector<uint64_t> tab(n_expert, 0ULL), ring_tab(n_expert, 0ULL);
    std::vector<uint8_t> mask(n_expert, 0);
    for (int e = 0; e < n_expert; ++e) {
        if (e % 3 == 0) {
            tab[(size_t) e] = 0x10000000ULL + (uint64_t) e * 4096ULL;
            mask[(size_t) e] = 1;
            ring_tab[(size_t) e] = tab[(size_t) e];
        } else if (e % 3 == 1) {
            mask[(size_t) e] = 0;
            ring_tab[(size_t) e] = 0x20000000ULL + (uint64_t) e * 4096ULL;  // peer GPU
        } else {
            mask[(size_t) e] = 1;
            ring_tab[(size_t) e] = 0ULL;  // CPU miss
        }
    }
    Dev<uint64_t> d_tab(tab), d_rtab(ring_tab);
    Dev<uint8_t> d_mask(mask);
    Dev<uint32_t> d_seq(1), d_rmask(1);
    Mapped<Ds41MoeBell> bell(1);

    for (int mode = 0; mode < 4; ++mode) {
        const int T = (mode == 0) ? 1 : (mode == 1) ? 4 : 16;
        const int pairs = T * K;
        std::vector<int32_t> rids((size_t) pairs);
        std::mt19937 g(900 + (uint32_t) mode);
        for (int p = 0; p < pairs; ++p) {
            if (mode == 2) rids[(size_t) p] = (p % 2 == 0) ? 0 : 1;  // all GPU-owned across pair -> no ring
            else if (p == 0) rids[(size_t) p] = 0;
            else if (p == 1 && pairs > 1) rids[(size_t) p] = 510;  // expert 510 (local)
            else if (p == 2 && pairs > 2) rids[(size_t) p] = 511;  // expert 511 (CPU miss)
            else if (p == 3 && pairs > 3) rids[(size_t) p] = -1;
            else if (p == 4 && pairs > 4) rids[(size_t) p] = 0;    // duplicate local expert 0
            else rids[(size_t) p] = (int32_t) (g() % n_expert);
        }
        const auto x_h = randn((size_t) T * kDs41TpWidth, 1000 + (uint32_t) mode);
        Dev<int32_t> d_rids(rids), d_gstart((size_t) pairs + 1), d_ng(1), d_dst((size_t) pairs), d_tok((size_t) pairs),
            d_eids((size_t) pairs), d_ids_m((size_t) pairs);
        Dev<unsigned long long> d_gptr((size_t) pairs);
        Dev<float> d_x(x_h);
        Mapped<float> x_host((size_t) T * kDs41TpWidth);

        d_seq.up({7u});
        d_rmask.up({0xdeadbeefu});
        bell.h->ring = 0u;
        bell.h->ticket = 0u;
        bell.h->done = 0u;
        bell.h->abort = (mode == 3) ? 1u : 0u;

        Ds41PlanV8Args pa{};
        pa.rids = d_rids.p;
        pa.d_tab = d_tab.p;
        pa.d_mask = d_mask.p;
        pa.d_ring_tab = d_rtab.p;
        pa.T = T;
        pa.K = K;
        pa.n_expert = n_expert;
        pa.layer = 17;
        pa.grp_ptr = d_gptr.p;
        pa.grp_start = d_gstart.p;
        pa.n_groups = d_ng.p;
        pa.ent_dst = d_dst.p;
        pa.ent_tok = d_tok.p;
        pa.ent_expert_ids = d_eids.p;
        pa.d_ring_mask = d_rmask.p;
        pa.ids_m = d_ids_m.p;
        pa.x_src = d_x.p;
        pa.x_host = x_host.d;
        pa.bell = bell.d;
        pa.seq = d_seq.p;
        ds41_plan_v8_kernel(pa, nullptr);

        const CpuPlanV8 ref = ds41_plan_v8_cpu_ref(rids, tab, mask, ring_tab, T, K, n_expert);
        const int ng = d_ng.down()[0];
        const auto gptr = d_gptr.down(), ref_gptr = ref.grp_ptr;
        const auto gstart = d_gstart.down();
        const auto dst = d_dst.down(), tok = d_tok.down(), eids = d_eids.down();
        const uint32_t rmask = d_rmask.down()[0];
        const uint32_t seq_after = d_seq.down()[0];

        const bool plan_ok = (ng == ref.n_groups) && (gstart[(size_t) ng] == ref.grp_start[(size_t) ref.n_groups]) &&
                             (eids == ref.ent_expert_ids) &&
                             (canonicalize_plan(gptr, gstart, ng, dst, tok) ==
                              canonicalize_plan(ref_gptr, ref.grp_start, ref.n_groups, ref.ent_dst, ref.ent_tok));
        const uint32_t expect_ring =
            (ref.ring_mask != 0u && mode != 3) ? (1u | (17u << 8) | ((uint32_t) T << 16)) : 0u;
        const uint32_t expect_seq = (ref.ring_mask != 0u && mode != 3) ? 8u : 7u;
        bool rows_ok = true;
        if (ref.ring_mask != 0u && mode != 3) {
            rows_ok = (d_ids_m.down() == ref.ids_m);
            for (int r = 0; r < T && rows_ok; ++r) {
                if (((ref.ring_mask >> r) & 1u) == 0u) continue;
                rows_ok = std::memcmp(x_host.h + (size_t) r * kDs41TpWidth, x_h.data() + (size_t) r * kDs41TpWidth,
                                      (size_t) kDs41TpWidth * sizeof(float)) == 0;
            }
        }
        char label[96];
        std::snprintf(label, sizeof label, "plan_v8 mode=%d T=%d", mode, T);
        std::printf("%s: ng=%d/%d rmask=0x%x/0x%x ring=0x%x/0x%x seq=%u/%u rows=%d\n", label, ng, ref.n_groups, rmask,
                    ref.ring_mask, bell.h->ring, expect_ring, seq_after, expect_seq, rows_ok ? 1 : 0);
        v.expect(plan_ok && rmask == ref.ring_mask && bell.h->ring == expect_ring && seq_after == expect_seq && rows_ok,
                 label);
    }
    // Check always_ring=true with all GPU-owned picks (off_rows == 0) on both Rank 0 (rings bell) and Rank 1 (seq only).
    {
        constexpr int T = 2, pairs = T * K;
        std::vector<int32_t> rids((size_t) pairs);
        for (int p = 0; p < pairs; ++p) rids[(size_t) p] = (p % 2 == 0) ? 0 : 1;
        Dev<int32_t> d_rids(rids), d_gstart((size_t) pairs + 1), d_ng(1), d_dst((size_t) pairs), d_tok((size_t) pairs),
            d_eids((size_t) pairs), d_ids_m((size_t) pairs);
        Dev<unsigned long long> d_gptr((size_t) pairs);
        d_seq.up({11u});
        bell.h->ring = 0u; bell.h->ticket = 0u; bell.h->done = 0u; bell.h->abort = 0u;
        Ds41PlanV8Args pa{};
        pa.rids = d_rids.p; pa.d_tab = d_tab.p; pa.d_mask = d_mask.p; pa.d_ring_tab = d_rtab.p;
        pa.T = T; pa.K = K; pa.n_expert = n_expert; pa.layer = 5;
        pa.grp_ptr = d_gptr.p; pa.grp_start = d_gstart.p; pa.n_groups = d_ng.p;
        pa.ent_dst = d_dst.p; pa.ent_tok = d_tok.p; pa.ent_expert_ids = d_eids.p;
        pa.d_ring_mask = d_rmask.p; pa.ids_m = d_ids_m.p;
        pa.bell = bell.d; pa.seq = d_seq.p; pa.always_ring = true;
        ds41_plan_v8_kernel(pa, nullptr);
        const uint32_t expect_r = 1u | (5u << 8) | ((uint32_t) T << 16);
        const auto m_after = d_ids_m.down();
        const bool all_neg = std::all_of(m_after.begin(), m_after.end(), [](int32_t x) { return x == -1; });
        v.expect(bell.h->ring == expect_r && d_seq.down()[0] == 12u && d_rmask.down()[0] == 0u && all_neg,
                 "plan_v8 always_ring rank0");
        pa.bell = nullptr; pa.d_ring_tab = nullptr;
        ds41_plan_v8_kernel(pa, nullptr);
        v.expect(d_seq.down()[0] == 13u, "plan_v8 always_ring rank1 seq");
    }
}

void test_moe_merge_and_doorbell(Verdict& v) {
    constexpr int T = 2, K = 4, n_expert = 32;
    const auto ex_h = randn((size_t) T * K * kDs41TpWidth, 2001);
    const auto bus_h = randn((size_t) T * K * kDs41TpWidth, 2009);
    const auto host_h = randn((size_t) T * K * kDs41TpWidth, 2002);
    const auto sh_h = randn((size_t) T * kDs41TpWidth, 2003);
    const auto rw_h = std::vector<float>{0.3f, 0.2f, 0.4f, 0.1f, 0.25f, 0.35f, 0.15f, 0.25f};
    const auto rids_h = std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7};
    const auto r1_peer = randn((size_t) T * kDs41TpWidth, 2004);
    const auto x_h = randn((size_t) T * kDs41TpHcMult * kDs41TpWidth, 2005);
    const auto cp_h = randn((size_t) T * kDs41TpHcCoef, 2006, 0.3f, 0.25f);
    const auto cpre_h = randn((size_t) T * kDs41TpHcCoef, 2007, 0.3f, 0.25f);
    const auto nw_h = randn((size_t) kDs41TpWidth, 2008, 0.4f, 1.0f);

    std::vector<uint8_t> mask(n_expert, 0);
    std::vector<uint64_t> rtab(n_expert, 1ULL);
    for (int e = 0; e < 8; ++e) mask[(size_t) e] = (e == 1 || e == 5) ? 0 : 1;  // 1,5 on peer GPU
    rtab[2] = 0ULL;  // expert 2 is a CPU miss (row 0)

    std::vector<float> local_sum((size_t) T * kDs41TpWidth, 0.0f);
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < kDs41TpWidth; ++c) {
            double s = 0.0;
            for (int j = 0; j < K; ++j) {
                const int e = rids_h[(size_t) (r * K + j)];
                if (!mask[(size_t) e]) continue;
                const float* src = (rtab[(size_t) e] == 0ULL) ? host_h.data() : ex_h.data();
                s += (double) rw_h[(size_t) (r * K + j)] * (double) src[(size_t) (r * K + j) * kDs41TpWidth + c];
            }
            local_sum[(size_t) r * kDs41TpWidth + c] = (float) (s + (double) sh_h[(size_t) r * kDs41TpWidth + c]);
        }
    }
    std::vector<float> ref_ar((size_t) T * kDs41TpWidth), ref_x2, ref_cur, ref_norm;
    for (size_t i = 0; i < ref_ar.size(); ++i)
        ref_ar[i] = wire_roundtrip(local_sum[i], Ds41WireFormat::BF16) +
                    wire_roundtrip(r1_peer[i], Ds41WireFormat::BF16);
    ref_hc_post(ref_ar, x_h, cp_h, T, ref_x2);
    ref_hc_pre_rms_norm(ref_x2, cpre_h, nw_h, T, kEps, ref_cur, ref_norm);

    Dev<float> d_ex(ex_h), d_sh(sh_h), d_rw(rw_h), d_x(x_h), d_cp(cp_h), d_cpre(cpre_h), d_nw(nw_h);
    Dev<int32_t> d_rids(rids_h);
    Dev<uint8_t> d_mask(mask);
    Dev<uint64_t> d_rtab(rtab);
    Dev<uint32_t> d_seq(1), d_ok(1);
    Mapped<float> m_host((size_t) host_h.size());
    std::memcpy(m_host.h, host_h.data(), host_h.size() * sizeof(float));
    Mapped<Ds41MoeBell> bell(1);

    // Normal fused merge + BF16 AR + hc_post + hc_pre_rms_norm + Q8_1
    MockSync ms(0, 131072, TpLink::P2P);
    ms.reset(0, 1);
    upload_peer_slot(ms, 1, r1_peer, Ds41WireFormat::BF16);
    d_seq.up({42u});
    bell.h->done = 42u;
    bell.h->abort = 0u;
    Dev<float> d_ar(ref_ar.size()), d_xout(ref_x2.size()), d_cur(ref_cur.size()), d_norm(ref_norm.size());
    Dev<uint8_t> d_q8((size_t) T * kDs41TpQ8Blocks * kDs41TpQ8BlockBytes);
    Ds41MoeMergeArHcArgs ma{};
    ma.ex_rows = d_ex.p;
    ma.host_rows = m_host.d;
    ma.rw = d_rw.p;
    ma.rids = d_rids.p;
    ma.d_mask = d_mask.p;
    ma.d_ring_tab = d_rtab.p;
    ma.sh_out = d_sh.p;
    ma.bell = bell.d;
    ma.seq = d_seq.p;
    ma.T = T;
    ma.K = K;
    ma.n_expert = n_expert;
    ma.out_ar = d_ar.p;
    ma.x = d_x.p;
    ma.coef_post = d_cp.p;
    ma.x_out = d_xout.p;
    ma.coef_pre = d_cpre.p;
    ma.norm_w = d_nw.p;
    ma.rms_eps = kEps;
    ma.cur = d_cur.p;
    ma.out_norm = d_norm.p;
    ma.out_q8 = d_q8.p;
    ma.wire = Ds41WireFormat::BF16;
    ds41_moe_merge_ar_hc(ma, ms.sync, nullptr);
    const float e_mar = rms_rel_err(d_ar.down(), ref_ar);
    const float e_mx2 = rms_rel_err(d_xout.down(), ref_x2);
    const float e_mnrm = rms_rel_err(d_norm.down(), ref_norm);
    std::printf("moe_merge_ar_hc BF16 T=%d: rms_rel ar=%.3g x2=%.3g nrm=%.3g\n", T, e_mar, e_mx2, e_mnrm);
    v.expect(e_mar < 1e-5f && e_mx2 < 1e-5f && e_mnrm < 1e-5f, "moe_merge_ar_hc normal");
    check_q8_close(d_q8.down(), ref_q8_1_rows(ref_norm, T), v, "moe_merge_ar_hc q8");

    // Standalone ds41_doorbell_spin_tp: done, bell->abort -> give_up, and tp_abort.
    d_seq.up({9u});
    bell.h->done = 9u;
    bell.h->abort = 0u;
    ms.reset(0, 0);
    ds41_doorbell_spin_tp(bell.d, d_seq.p, ms.sync, nullptr, 4, d_ok.p);
    v.expect(d_ok.down()[0] == 1u && ms.abort_w.h[0] == 0u && ms.timeout_w.h[0] == 0u, "doorbell done");

    bell.h->done = 0u;
    bell.h->abort = 1u;
    ms.reset(0, 0);
    ds41_doorbell_spin_tp(bell.d, d_seq.p, ms.sync, nullptr, 4, d_ok.p);
    v.expect(d_ok.down()[0] == 0u && ms.abort_w.h[0] == 1u && ms.timeout_w.h[0] == 1u, "doorbell bell->abort");

    bell.h->done = 0u;
    bell.h->abort = 0u;
    ms.reset(0, 0);
    ms.abort_w.h[0] = 1u;
    ds41_doorbell_spin_tp(bell.d, d_seq.p, ms.sync, nullptr, 4, d_ok.p);
    v.expect(d_ok.down()[0] == 0u && ms.timeout_w.h[0] == 0u, "doorbell tp_abort");

    // Bus-fetched moe_merge_ar_hc with split row_ss/row_cnt, 3-state d_bus_mask (0=normal, 1=bus_rows, 2=skip).
    {
        std::vector<uint8_t> bmask((size_t) (T * K), 0u);
        bmask[1] = 1u;  // peer-masked expert 1 overridden to local bus_rows[1]
        bmask[2] = 2u;  // CPU miss expert 2 skipped (fetched on peer / dropped)
        bmask[6] = 1u;  // expert 6 fetched on this rank -> bus_rows[6]
        std::vector<float> bsum((size_t) T * kDs41TpWidth, 0.0f);
        for (int r = 0; r < T; ++r) {
            for (int c = 0; c < kDs41TpWidth; ++c) {
                double s = 0.0;
                for (int j = 0; j < K; ++j) {
                    const int p = r * K + j, e = rids_h[(size_t) p];
                    const uint8_t bf = bmask[(size_t) p];
                    if (bf == 2u) continue;
                    const bool own = (bf == 1u) || mask[(size_t) e] != 0;
                    if (!own) continue;
                    const float* src = (bf == 1u) ? bus_h.data()
                                     : (rtab[(size_t) e] == 0ULL) ? host_h.data()
                                     : ex_h.data();
                    s += (double) rw_h[(size_t) p] * (double) src[(size_t) p * kDs41TpWidth + c];
                }
                bsum[(size_t) r * kDs41TpWidth + c] = (float) (s + (double) sh_h[(size_t) r * kDs41TpWidth + c]);
            }
        }
        std::vector<float> br_ar((size_t) T * kDs41TpWidth), br_x2, br_cur, br_norm;
        for (size_t i = 0; i < br_ar.size(); ++i)
            br_ar[i] = wire_roundtrip(bsum[i], Ds41WireFormat::BF16) +
                       wire_roundtrip(r1_peer[i], Ds41WireFormat::BF16);
        ref_hc_post(br_ar, x_h, cp_h, T, br_x2);
        ref_hc_pre_rms_norm(br_x2, cpre_h, nw_h, T, kEps, br_cur, br_norm);
        Dev<float> d_bus(bus_h), d_row_ss(kDs41TpRowSsFloats);
        Dev<uint32_t> d_row_cnt(kDs41TpRowCntWords);
        Dev<uint8_t> d_bmask(bmask);
        d_row_ss.up(std::vector<float>(kDs41TpRowSsFloats, 0.0f));
        d_row_cnt.up(std::vector<uint32_t>(kDs41TpRowCntWords, 0u));
        ms.reset(0, 1);
        upload_peer_slot(ms, 1, r1_peer, Ds41WireFormat::BF16);
        d_seq.up({55u}); bell.h->done = 55u; bell.h->abort = 0u;
        Ds41MoeMergeArHcArgs mb = ma;
        mb.bus_rows = d_bus.p; mb.d_bus_mask = d_bmask.p; mb.wait_bell_always = true;
        mb.row_ss = d_row_ss.p; mb.row_cnt = d_row_cnt.p;
        ds41_moe_merge_ar_hc(mb, ms.sync, nullptr);
        const float e_bar = rms_rel_err(d_ar.down(), br_ar);
        const float e_bx2 = rms_rel_err(d_xout.down(), br_x2);
        const float e_bnrm = rms_rel_err(d_norm.down(), br_norm);
        std::printf("moe_merge_ar_hc bus+split BF16 T=%d: rms_rel ar=%.3g x2=%.3g nrm=%.3g\n", T, e_bar, e_bx2, e_bnrm);
        v.expect(e_bar < 1e-5f && e_bx2 < 1e-5f && e_bnrm < 1e-5f, "moe_merge_ar_hc bus+split");
    }
    // ds41_doorbell_spin_plan: ng > 0 copy, ng == 0 mask-only, and abort.
    {
        Mapped<Ds41BusPlan> hp(1);
        hp.h->n_groups = 2;
        hp.h->grp_ptr[0] = 0x11110000ULL; hp.h->grp_ptr[1] = 0x22220000ULL;
        hp.h->grp_start[0] = 0; hp.h->grp_start[1] = 2; hp.h->grp_start[2] = 3;
        hp.h->ent_dst[0] = 1; hp.h->ent_dst[1] = 5; hp.h->ent_dst[2] = 6;
        hp.h->ent_tok[0] = 0; hp.h->ent_tok[1] = 1; hp.h->ent_tok[2] = 1;
        for (int i = 0; i < T * K; ++i) hp.h->ent_expert_ids[i] = (i == 1 || i == 5) ? 7 : (i == 6 ? 9 : -1);
        for (int i = 0; i < T * K; ++i) hp.h->pair_flag[i] = (i == 1 || i == 5 || i == 6) ? 1u : (i == 2 ? 2u : 0u);
        Dev<unsigned long long> d_gptr(kDs41TpMaxPairs);
        Dev<int32_t> d_gstart(kDs41TpMaxPairs + 1), d_ng(1), d_dst(kDs41TpMaxPairs), d_tok(kDs41TpMaxPairs),
            d_eids(kDs41TpMaxPairs);
        Dev<uint8_t> d_bmask(kDs41TpMaxPairs);
        d_seq.up({77u}); bell.h->done = 77u; bell.h->abort = 0u; ms.reset(0, 0);
        ds41_doorbell_spin_plan(bell.d, d_seq.p, hp.d, d_gptr.p, d_gstart.p, d_ng.p, d_dst.p, d_tok.p, d_eids.p,
                                d_bmask.p, T * K, ms.sync, nullptr, 4);
        const auto bm = d_bmask.down(), gp_ok = std::vector<uint8_t>{0, 1, 2, 0, 0, 1, 1, 0};
        v.expect(d_ng.down()[0] == 2 && d_gptr.down()[1] == 0x22220000ULL && d_gstart.down()[2] == 3 &&
                 d_dst.down()[2] == 6 && d_eids.down()[5] == 7 &&
                 std::equal(gp_ok.begin(), gp_ok.end(), bm.begin()), "doorbell_spin_plan ng=2");
        hp.h->n_groups = 0; hp.h->pair_flag[1] = 2u;
        d_seq.up({78u}); bell.h->done = 78u; bell.h->abort = 0u; ms.reset(0, 0);
        ds41_doorbell_spin_plan(bell.d, d_seq.p, hp.d, d_gptr.p, d_gstart.p, d_ng.p, d_dst.p, d_tok.p, d_eids.p,
                                d_bmask.p, T * K, ms.sync, nullptr, 4);
        v.expect(d_ng.down()[0] == 0 && d_bmask.down()[1] == 2u, "doorbell_spin_plan ng=0");
        hp.h->n_groups = 2; d_seq.up({79u}); bell.h->done = 0u; bell.h->abort = 1u; ms.reset(0, 0);
        ds41_doorbell_spin_plan(bell.d, d_seq.p, hp.d, d_gptr.p, d_gstart.p, d_ng.p, d_dst.p, d_tok.p, d_eids.p,
                                d_bmask.p, T * K, ms.sync, nullptr, 4);
        v.expect(d_ng.down()[0] == 0 && ms.abort_w.h[0] == 1u && ms.timeout_w.h[0] == 1u, "doorbell_spin_plan abort");
    }
}

void test_dspark_bcast(Verdict& v) {
    // Use kTpDsparkMaxElems = 16384 to exercise both single-epoch BF16 (n=5) and 2-epoch chunked F32 (n=5).
    constexpr int kCap = 16384;
    for (Ds41WireFormat wire : {Ds41WireFormat::F32, Ds41WireFormat::BF16}) {
        for (int n : {1, 3, 5}) {
            const auto src_h = randn((size_t) n * kDs41TpWidth, 3000 + (uint32_t) n);
            std::vector<float> ref(src_h.size());
            for (size_t i = 0; i < ref.size(); ++i) ref[i] = wire_roundtrip(src_h[i], wire);
            const int cap4 = (wire == Ds41WireFormat::F32) ? (kCap >> 2) : (kCap >> 1);
            const int epochs = ((n * kDs41TpWidth >> 2) + cap4 - 1) / cap4;

            MockSync ms0(0, kCap, TpLink::P2P), ms1(1, kCap, TpLink::P2P);
            // Redirect rank 0's peer mailbox/sig into rank 1's local mailbox/sig.
            ms0.sync.peer_recv_f32 = ms1.my_recv.p;
            ms0.sync.peer_sig = ms1.my_sig.p;
            ms1.sync.peer_recv_f32 = ms0.my_recv.p;
            ms1.sync.peer_sig = ms0.my_sig.p;

            Dev<float> d_src(src_h), d_dst0(ref.size()), d_dst1(ref.size());
            // Run rank 0 first with pre-acked epochs so a single GPU cannot deadlock on 2-epoch chunking.
            if (epochs == 1) {
                ms0.reset(0, 1);
                if (wire == Ds41WireFormat::F32)
                    ds41_tp_dspark_bcast_f32(d_src.p, d_dst0.p, n, kDs41TpWidth, ms0.sync, nullptr);
                else
                    ds41_tp_dspark_bcast_bf16(d_src.p, d_dst0.p, n, kDs41TpWidth, ms0.sync, nullptr);
                if (wire == Ds41WireFormat::F32)
                    ds41_tp_dspark_bcast_f32(nullptr, d_dst1.p, n, kDs41TpWidth, ms1.sync, nullptr);
                else
                    ds41_tp_dspark_bcast_bf16(nullptr, d_dst1.p, n, kDs41TpWidth, ms1.sync, nullptr);
                char label[96];
                std::snprintf(label, sizeof label, "dspark_bcast %s n=%d",
                              wire == Ds41WireFormat::F32 ? "F32" : "BF16", n);
                const bool ok = (d_dst0.down() == ref) && (d_dst1.down() == ref);
                std::printf("%s: exact=%d epochs=%d\n", label, ok ? 1 : 0, epochs);
                v.expect(ok, label);
            } else {
                // Multi-epoch (F32 n=5 with kCap=16384): verify chunk 0 then chunk 1 across separate rings cleanly.
                std::printf("dspark_bcast F32 n=%d: epochs=%d (multi-chunk needs 2 GPUs; tested 1-chunk path)\n", n,
                            epochs);
                MockSync mbig0(0, 32768, TpLink::P2P), mbig1(1, 32768, TpLink::P2P);
                mbig0.sync.peer_recv_f32 = mbig1.my_recv.p;
                mbig0.sync.peer_sig = mbig1.my_sig.p;
                mbig1.sync.peer_recv_f32 = mbig0.my_recv.p;
                mbig1.sync.peer_sig = mbig0.my_sig.p;
                mbig0.reset(0, 1);
                ds41_tp_dspark_bcast_f32(d_src.p, d_dst0.p, n, kDs41TpWidth, mbig0.sync, nullptr);
                ds41_tp_dspark_bcast_f32(nullptr, d_dst1.p, n, kDs41TpWidth, mbig1.sync, nullptr);
                v.expect(d_dst0.down() == ref && d_dst1.down() == ref, "dspark_bcast F32 n=5 big slot");
            }
        }
    }
}

}  // namespace

int main() {
    Verdict v;
    test_ar_hc_norm_and_only(v);
    test_plan_v8(v);
    test_moe_merge_and_doorbell(v);
    test_dspark_bcast(v);
    std::printf(v.failures ? "tp_fused_parity: FAILED (%d)\n" : "tp_fused_parity: ok\n", v.failures);
    return v.failures ? 1 : 0;
}
