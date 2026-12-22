// src/models/deepseek41/kernels/tp_fused.cu - Fused DeepSeek-V4.1 TP=2 CUDA kernels (tp_fused.hpp).
//
// Exchange protocol matches src/kernels/cuda/tp_allreduce.cu and Mistral-5 tp_ops.cu / tp_ar_wire.cuh:
// posted write-through pushes into the peer's 4-slot ring at slot = ep & 3, system-scope release/acquire monotonic
// epoch signals (host-link multi-block broadcast via local_ready), and rank-0-first FP32 addition of decoded values.
// Small decode windows (T <= 4) split each 5120-col row across kDs41TpSplit=10 CTAs of 128 threads (1 float4/thread)
// for high SM utilization on 70-SM GPUs; deterministic per-CTA row_ss slots preserve bitwise rank symmetry.
// Every kernel launched via launch_pdl executes pdl_wait() before any global load (tools/check_pdl_order.py clean).
#include "tp_fused.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {

static_assert(kDs41TpWidth == kAttnEmbd, "width matches kAttnEmbd");
static_assert(kDs41TpThreads * 2 * 4 == kDs41TpWidth, "640 threads x 2 float4 = 5120");
static_assert(kDs41TpSplit * kDs41TpSplitThreads * 4 == kDs41TpWidth, "10 x 128 threads x 1 float4 = 5120");
static_assert((kDs41TpSplitThreads & 7) == 0 && kDs41TpSplitThreads >= 24, "exact Q8_1 blocks and hc coefs");
static_assert(kDs41TpQ8Blocks * 32 == kDs41TpWidth, "160 Q8_1 blocks per row of 5120");
static_assert(sizeof(kernels::Q81Fm) == kDs41TpQ8BlockBytes, "Q8_1 block size");
static_assert(kDs41TpHcMult == kHcMult, "hc stream count matches kHcMult");
static_assert(kDs41TpHcCoef == kHcCoef, "hc coef count matches kHcCoef");
static_assert(kDs41TpMaxT == kMaxT, "max T matches kMaxT");
static_assert(kDs41TpMaxPairs == 128, "plan/spin block covers all pairs");

namespace {

namespace bk = basalt::kernels;
using bk::TpLink;
using bk::TpSync;
using namespace bk::tp_detail;

constexpr int kWireF32 = static_cast<int>(Ds41WireFormat::F32);
constexpr int kWireBF16 = static_cast<int>(Ds41WireFormat::BF16);
constexpr int kPlanThreads = 128;   // 4 warps = 128 routed pairs max (T * K <= 128)
constexpr int kPlanWarps = 4;
constexpr int kBcastThreads = 256;

void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("deepseek41 ") + what + ": " + cudaGetErrorString(e));
}

struct SyncArgs {
    float* my_recv;
    float* peer_recv;
    int stride;
    int rank;
    uint64_t* my_epoch;
    uint64_t* my_sig;
    uint64_t* peer_sig;
    uint32_t* arrive_cnt;
    uint64_t* local_ready;
    const uint32_t* abort_flag;
    uint32_t* timeout_flag;
};

SyncArgs make_sync_args(const TpSync& s) {
    if (!s.valid() || !s.my_recv_f32 || !s.peer_recv_f32 || s.max_f32_elems <= 0)
        throw std::invalid_argument("deepseek41 tp_fused: invalid TpSync");
    return SyncArgs{s.my_recv_f32, s.peer_recv_f32, s.max_f32_elems, s.rank, s.my_epoch, s.my_sig, s.peer_sig,
                    s.arrive_cnt, s.local_ready, s.d_abort, s.d_timeout};
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// Rank 0's value first on both ranks so both cards hold identical bits.
__device__ __forceinline__ float4 pair_sum(int rank, float4 mine, float4 peer) {
    return rank == 0 ? add4(mine, peer) : add4(peer, mine);
}

__device__ __forceinline__ void st_wt_v2_u32(uint2* p, uint2 v) {
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ uint2 ld_cg_v2_u32(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float4 ld_cv_v4_f32(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* p, uint32_t val) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint2 wire_bf16_pack(float4 v) {
    const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
    const uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
    const uint32_t c = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
    const uint32_t d = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
    return make_uint2(a | (b << 16), c | (d << 16));
}

__device__ __forceinline__ float4 wire_bf16_unpack(uint2 p) {
    return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
                       __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u));
}

template <int kWire>
__device__ __forceinline__ float4 wire_push_vec(float4 u, char* peer_slot, size_t elem4_idx) {
    if constexpr (kWire == kWireF32) {
        st_wt_v4_f32(reinterpret_cast<float4*>(peer_slot) + elem4_idx, u);
        return u;
    } else {
        const uint2 p = wire_bf16_pack(u);
        st_wt_v2_u32(reinterpret_cast<uint2*>(peer_slot) + elem4_idx, p);
        return wire_bf16_unpack(p);
    }
}

template <int kWire>
__device__ __forceinline__ float4 wire_pull_vec(const char* my_slot, size_t elem4_idx) {
    if constexpr (kWire == kWireF32) {
        return ld_cg_v4_f32(reinterpret_cast<const float4*>(my_slot) + elem4_idx);
    } else {
        return wire_bf16_unpack(ld_cg_v2_u32(reinterpret_cast<const uint2*>(my_slot) + elem4_idx));
    }
}

template <bool kMulti>
__device__ __forceinline__ uint64_t next_epoch(uint64_t* my_epoch) {
    if constexpr (!kMulti) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        return ep;
    } else {
        return *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
}

template <bool kMulti, bool kAdvanceNormEp>
__device__ __forceinline__ uint32_t exchange_signal(uint64_t ep, uint64_t* my_epoch, uint64_t* peer_sig,
                                                    uint32_t* arrive_cnt, uint32_t* row_cnt, uint32_t nep) {
    if constexpr (!kMulti) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        return 1u;
    } else {
        __threadfence_system();
        const uint32_t total = (uint32_t) (gridDim.x * gridDim.y);
        const uint32_t arrived = atom_add_acq_rel_gpu_u32(arrive_cnt, 1u) + 1u;
        if (arrived == total) {
            atomicExch(arrive_cnt, 0u);
            if constexpr (kAdvanceNormEp) row_cnt[2 * kDs41TpMaxT] = nep;
            st_release_gpu_u64(my_epoch, ep);
            st_release_sys_u64(peer_sig, ep);
        }
        return arrived;
    }
}

template <bool kMulti, bool kP2P>
__device__ __forceinline__ void exchange_wait(uint64_t ep, uint32_t arrived, uint64_t* my_sig, uint64_t* local_ready,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    if constexpr (!kMulti || kP2P) {
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    } else if (arrived == (uint32_t) (gridDim.x * gridDim.y)) {
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
        st_release_gpu_u64(local_ready, ep);
    } else {
        spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        (void) ld_acquire_sys_u64(my_sig);
    }
}

// 8 consecutive lanes hold 8 x 4 = 32 consecutive floats = 1 exact Q8_1 block.
// Uses q8_1_fm.cuh FTZ instructions so scale/code bits match native_quantize_q8_1 without --use_fast_math.
__device__ __forceinline__ void q8_1_put4(float4 y, bk::Q81Fm* qrow, int blk_idx, int lane8) {
    float amax = bk::fm_max(bk::fm_max(bk::fm_abs(y.x), bk::fm_abs(y.y)),
                            bk::fm_max(bk::fm_abs(y.z), bk::fm_abs(y.w)));
    float sum = bk::fm_add(bk::fm_add(y.x, y.y), bk::fm_add(y.z, y.w));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = bk::fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum = bk::fm_add(sum, __shfl_xor_sync(0xffffffffu, sum, off));
    }
    const float d = bk::q8_1_finite(bk::fm_div(amax, 127.0f));
    bk::Q81Fm& dst = qrow[blk_idx];
    const int base = lane8 << 2;
    dst.qs[base + 0] = bk::q8_1_code_fm(y.x, d, amax);
    dst.qs[base + 1] = bk::q8_1_code_fm(y.y, d, amax);
    dst.qs[base + 2] = bk::q8_1_code_fm(y.z, d, amax);
    dst.qs[base + 3] = bk::q8_1_code_fm(y.w, d, amax);
    if (lane8 == 0) dst.ds = bk::q8_1_ds(d, sum);
}

// Exact Mistral-5 tp_ops.cu:270-287 port: waits for *flag == want while polling bell->abort (escalating to
// tp_detail::give_up so the peer GPU exits immediately) and tp_abort. Safe across unlimited CUDA graph replays.
__device__ __forceinline__ bool doorbell_spin_tp(const uint32_t* flag, uint32_t want, const uint32_t* bell_abort,
                                                 const uint32_t* tp_abort, uint32_t* timeout_flag, int abort_every) {
    const int period = abort_every > 0 ? abort_every : 1;
    // Check abort words before the first done==want poll so a stale done value cannot mask an early abort.
    int until_abort = 1;
    for (;;) {
        if (--until_abort == 0) {
            if (bell_abort && bk::doorbell_load_relaxed(bell_abort)) {
                if (tp_abort && timeout_flag) give_up(tp_abort, timeout_flag);
                return false;
            }
            if (tp_abort && bk::doorbell_load_relaxed(tp_abort)) return false;
            until_abort = period;
        }
        if (bk::doorbell_load_relaxed(flag) == want) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
            return true;
        }
        spin_pause();
    }
}

__device__ __forceinline__ void load_hc_coefs(int tid, int r, const float* __restrict__ coef_post, int post_stride,
                                              const float* __restrict__ coef_pre, int pre_stride, bool do_norm,
                                              float* s_post, float* s_comb, float* s_pre) {
    if (tid < 4) s_post[tid] = coef_post[(size_t) r * post_stride + 4 + tid];
    else if (tid < 20) s_comb[tid - 4] = coef_post[(size_t) r * post_stride + 8 + (tid - 4)];
    else if (do_norm && tid < 24) s_pre[tid - 20] = coef_pre[(size_t) r * pre_stride + (tid - 20)];
}

template <bool kDoNorm>
__device__ __forceinline__ float4 hc_post_col(int col, float4 u, const float4 (&xs)[kDs41TpHcMult],
                                              float4* __restrict__ x_out4, size_t n4, const float* s_post,
                                              const float* s_comb, const float* s_pre) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int d = 0; d < kDs41TpHcMult; ++d) {
        const float post = s_post[d];
        float4 o = make_float4(u.x * post, u.y * post, u.z * post, u.w * post);
#pragma unroll
        for (int s = 0; s < kDs41TpHcMult; ++s) {
            const float c = s_comb[s * 4 + d];
            o.x = fmaf(xs[s].x, c, o.x); o.y = fmaf(xs[s].y, c, o.y);
            o.z = fmaf(xs[s].z, c, o.z); o.w = fmaf(xs[s].w, c, o.w);
        }
        x_out4[(size_t) d * n4 + col] = o;
        if constexpr (kDoNorm) {
            const float pre = s_pre[d];
            if (d == 0) acc = make_float4(o.x * pre, o.y * pre, o.z * pre, o.w * pre);
            else {
                acc.x = fmaf(o.x, pre, acc.x); acc.y = fmaf(o.y, pre, acc.y);
                acc.z = fmaf(o.z, pre, acc.z); acc.w = fmaf(o.w, pre, acc.w);
            }
        }
    }
    return acc;
}

// Shared tail after wire_push for AR + hc_post (+ optional hc_pre_rms_norm + q8_1_put4).
// kSplit==1: 640 thr, 2 float4/thr (pass 0 then pass 1 to hold STACK:0). kSplit==10: 128 thr, 1 float4/thr.
template <int kWire, bool kMulti, bool kP2P, bool kDoNorm, int kSplit>
__device__ __forceinline__ void tp_ar_hc_tail(int tid, int sub, int r, uint64_t ep, uint32_t nep,
                                              float4 (&u)[kSplit == 1 ? 2 : 1], const char* my_slot,
                                              float* __restrict__ out_ar, const float* __restrict__ x,
                                              const float* __restrict__ coef_post, int coef_post_stride,
                                              float* __restrict__ x_out, const float* __restrict__ coef_pre,
                                              int coef_pre_stride, const float* __restrict__ norm_w, float rms_eps,
                                              float* __restrict__ cur, float* __restrict__ out_norm,
                                              void* __restrict__ out_q8, float* __restrict__ row_ss,
                                              uint32_t* __restrict__ row_cnt, SyncArgs sa, float* s_post,
                                              float* s_comb, float* s_pre, float* s_red, float* s_scale) {
    constexpr int kThreads = (kSplit == 1) ? kDs41TpThreads : kDs41TpSplitThreads;
    constexpr int kItems = (kSplit == 1) ? 2 : 1;
    constexpr size_t kN4 = kDs41TpWidth >> 2;
    const size_t row_off = (size_t) r * kDs41TpWidth;
    const size_t row4_off = (size_t) r * kN4;
    const size_t x_row4_off = (size_t) r * kDs41TpHcMult * kN4;
    const float4* x_in4 = reinterpret_cast<const float4*>(x) + x_row4_off;
    float4* x_out4 = reinterpret_cast<float4*>(x_out) + x_row4_off;
    const int col0 = (kSplit == 1) ? tid : (sub * kDs41TpSplitThreads + tid);

    __syncthreads();
    uint32_t arrived = 0u;
    if (tid == 0)
        arrived = exchange_signal<kMulti, (kSplit > 1 && kDoNorm)>(ep, sa.my_epoch, sa.peer_sig, sa.arrive_cnt,
                                                                   row_cnt, nep);

    // Preload hc coefficients and column-0 input streams while peer writes and signal fly.
    load_hc_coefs(tid, r, coef_post, coef_post_stride, coef_pre, coef_pre_stride, kDoNorm, s_post, s_comb, s_pre);
    float4 xs0[kDs41TpHcMult];
#pragma unroll
    for (int s = 0; s < kDs41TpHcMult; ++s) xs0[s] = x_in4[(size_t) s * kN4 + col0];

    bk::pdl_launch_dependents();
    if (tid == 0) exchange_wait<kMulti, kP2P>(ep, arrived, sa.my_sig, sa.local_ready, sa.abort_flag, sa.timeout_flag);
    __syncthreads();

    // Exact rank-0-first sum of decoded partials.
    u[0] = pair_sum(sa.rank, u[0], wire_pull_vec<kWire>(my_slot, row4_off + (size_t) col0));
    if constexpr (kItems == 2)
        u[1] = pair_sum(sa.rank, u[1], wire_pull_vec<kWire>(my_slot, row4_off + (size_t) (col0 + kThreads)));
    if (out_ar) {
        float4* oar4 = reinterpret_cast<float4*>(out_ar + row_off);
        oar4[col0] = u[0];
        if constexpr (kItems == 2) oar4[col0 + kThreads] = u[1];
    }

    float4 cur_v[kItems];
    // Pass 0 (safe when x_out == x because all 4 streams are in registers).
    cur_v[0] = hc_post_col<kDoNorm>(col0, u[0], xs0, x_out4, kN4, s_post, s_comb, s_pre);
    if constexpr (kItems == 2) {
        const int col1 = col0 + kThreads;
        float4 xs1[kDs41TpHcMult];
#pragma unroll
        for (int s = 0; s < kDs41TpHcMult; ++s) xs1[s] = x_in4[(size_t) s * kN4 + col1];
        cur_v[1] = hc_post_col<kDoNorm>(col1, u[1], xs1, x_out4, kN4, s_post, s_comb, s_pre);
    }

    if constexpr (kDoNorm) {
        if (cur) {
            float4* cur4 = reinterpret_cast<float4*>(cur + row_off);
            cur4[col0] = cur_v[0];
            if constexpr (kItems == 2) cur4[col0 + kThreads] = cur_v[1];
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < kItems; ++k)
            ss = fmaf(cur_v[k].x, cur_v[k].x, fmaf(cur_v[k].y, cur_v[k].y, fmaf(cur_v[k].z, cur_v[k].z, fmaf(cur_v[k].w, cur_v[k].w, ss))));
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
        if ((tid & 31) == 0) s_red[tid >> 5] = ss;
        __syncthreads();
        float scale = 0.f;
        if constexpr (kSplit == 1) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < (kThreads >> 5); ++w) tot += s_red[w];
            scale = rsqrtf(tot / (float) kDs41TpWidth + rms_eps);
        } else {
            if (tid == 0) {
                const int nslot = (int) (nep & 1u);
                float cta_ss = 0.f;
#pragma unroll
                for (int w = 0; w < (kThreads >> 5); ++w) cta_ss += s_red[w];
                float* rss = row_ss + (nslot * kDs41TpMaxT + r) * kSplit;
                rss[sub] = cta_ss;
                __threadfence();
                uint32_t* cnt = row_cnt + nslot * kDs41TpMaxT + r;
                atom_add_acq_rel_gpu_u32(cnt, 1u);
                const uint64_t t0 = global_ns();
                for (uint32_t spins = 0; ld_acquire_gpu_u32(cnt) < (uint32_t) kSplit;) {
                    if ((++spins & 4095u) == 0u &&
                        ((sa.abort_flag && bk::doorbell_load_relaxed(sa.abort_flag) != 0u) || (global_ns() - t0) > kTimeoutNs)) {
                        if (sa.abort_flag && sa.timeout_flag) give_up(sa.abort_flag, sa.timeout_flag);
                        break;
                    }
                }
                // Thread 0 sums in exact chunk order 0..kSplit-1 so both ranks produce identical bits.
                float tot = 0.f;
#pragma unroll
                for (int j = 0; j < kSplit; ++j) tot += rss[j];
                *s_scale = rsqrtf(tot / (float) kDs41TpWidth + rms_eps);
            }
            __syncthreads();
            scale = *s_scale;
        }
        const int lane8 = tid & 7;
        float4* on4 = reinterpret_cast<float4*>(out_norm + row_off);
        bk::Q81Fm* qrow = out_q8 ? (static_cast<bk::Q81Fm*>(out_q8) + (size_t) r * kDs41TpQ8Blocks) : nullptr;
#pragma unroll
        for (int k = 0; k < kItems; ++k) {
            const int i = col0 + k * kThreads;
            const int c4 = i << 2;
            const float4 wv = make_float4(norm_w[c4 + 0], norm_w[c4 + 1], norm_w[c4 + 2], norm_w[c4 + 3]);
            const float4 y = make_float4(cur_v[k].x * scale * wv.x, cur_v[k].y * scale * wv.y,
                                         cur_v[k].z * scale * wv.z, cur_v[k].w * scale * wv.w);
            on4[i] = y;
            if (qrow) q8_1_put4(y, qrow, i >> 3, lane8);
        }
    }
}

// ---- Kernel 1 & 2: ds41_tp_ar_hc_norm_q8 / ds41_tp_ar_hc_only ----------------------------------------------------

template <int kWire, bool kMulti, bool kP2P, bool kDoNorm, int kSplit>
__global__ void __launch_bounds__(kSplit == 1 ? kDs41TpThreads : kDs41TpSplitThreads, 1)
ds41_tp_ar_hc_kernel(const float* __restrict__ in_local, float* __restrict__ out_ar, const float* __restrict__ x,
                     const float* __restrict__ coef_post, int coef_post_stride, float* __restrict__ x_out,
                     const float* __restrict__ coef_pre, int coef_pre_stride, const float* __restrict__ norm_w,
                     float rms_eps, float* __restrict__ cur, float* __restrict__ out_norm, void* __restrict__ out_q8,
                     float* __restrict__ row_ss, uint32_t* __restrict__ row_cnt, SyncArgs sa) {
    bk::pdl_wait();
    constexpr int kThreads = (kSplit == 1) ? kDs41TpThreads : kDs41TpSplitThreads;
    constexpr int kItems = (kSplit == 1) ? 2 : 1;
    __shared__ uint64_t s_ep;
    __shared__ uint32_t s_nep;
    __shared__ float s_post[4], s_comb[16], s_pre[4], s_red[kThreads >> 5], s_scale;
    const int tid = (int) threadIdx.x;
    const int sub = (kSplit == 1) ? 0 : (int) blockIdx.x;
    const int r = (kSplit == 1) ? (int) blockIdx.x : (int) blockIdx.y;
    if (tid == 0) {
        s_ep = next_epoch<kMulti>(sa.my_epoch);
        if constexpr (kSplit > 1 && kDoNorm)
            s_nep = *reinterpret_cast<const volatile uint32_t*>(row_cnt + 2 * kDs41TpMaxT) + 1u;
    }
    __syncthreads();
    const uint32_t nep = (kSplit > 1 && kDoNorm) ? s_nep : 0u;
    if constexpr (kSplit > 1 && kDoNorm) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && tid < kDs41TpMaxT)
            row_cnt[((int) (nep & 1u) ^ 1) * kDs41TpMaxT + tid] = 0u;
    }
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    char* peer_slot = reinterpret_cast<char*>(sa.peer_recv + (size_t) slot * sa.stride);
    const char* my_slot = reinterpret_cast<const char*>(sa.my_recv + (size_t) slot * sa.stride);

    constexpr size_t kN4 = kDs41TpWidth >> 2;
    const size_t row4_off = (size_t) r * kN4;
    const int col0 = (kSplit == 1) ? tid : (sub * kDs41TpSplitThreads + tid);
    const float4* in4 = reinterpret_cast<const float4*>(in_local) + row4_off;
    float4 u[kItems];
    u[0] = wire_push_vec<kWire>(in4[col0], peer_slot, row4_off + (size_t) col0);
    if constexpr (kItems == 2)
        u[1] = wire_push_vec<kWire>(in4[col0 + kThreads], peer_slot, row4_off + (size_t) (col0 + kThreads));

    tp_ar_hc_tail<kWire, kMulti, kP2P, kDoNorm, kSplit>(
        tid, sub, r, ep, nep, u, my_slot, out_ar, x, coef_post, coef_post_stride, x_out, coef_pre, coef_pre_stride,
        norm_w, rms_eps, cur, out_norm, out_q8, row_ss, row_cnt, sa, s_post, s_comb, s_pre, s_red, &s_scale);
}

// ---- Kernel 3: ds41_moe_merge_ar_hc ------------------------------------------------------------------------------

template <int kWire, bool kMulti, bool kP2P, bool kDoNorm, int kSplit>
__global__ void __launch_bounds__(kSplit == 1 ? kDs41TpThreads : kDs41TpSplitThreads, 1)
ds41_moe_merge_ar_hc_kernel(const float* __restrict__ ex_rows, const float* __restrict__ bus_rows,
                            const uint8_t* __restrict__ d_bus_mask, const float* __restrict__ host_rows,
                            const float* __restrict__ rw, const int32_t* __restrict__ rids,
                            const uint8_t* __restrict__ d_mask, const uint64_t* __restrict__ d_ring_tab,
                            const float* __restrict__ sh_out, Ds41MoeBell* bell, const uint32_t* __restrict__ seq,
                            int wait_bell_always, int abort_every, int K, int n_expert, float* __restrict__ out_ar,
                            const float* __restrict__ x, const float* __restrict__ coef_post, int coef_post_stride,
                            float* __restrict__ x_out, const float* __restrict__ coef_pre, int coef_pre_stride,
                            const float* __restrict__ norm_w, float rms_eps, float* __restrict__ cur,
                            float* __restrict__ out_norm, void* __restrict__ out_q8, float* __restrict__ row_ss,
                            uint32_t* __restrict__ row_cnt, SyncArgs sa) {
    bk::pdl_wait();
    constexpr int kThreads = (kSplit == 1) ? kDs41TpThreads : kDs41TpSplitThreads;
    constexpr int kItems = (kSplit == 1) ? 2 : 1;
    __shared__ uint64_t s_ep;
    __shared__ uint32_t s_nep, s_row_cpu, s_host_ok;
    __shared__ float s_w[kDs41TpMaxK], s_post[4], s_comb[16], s_pre[4], s_red[kThreads >> 5], s_scale;
    __shared__ uint8_t s_on[kDs41TpMaxK], s_bus[kDs41TpMaxK], s_host[kDs41TpMaxK];

    const int tid = (int) threadIdx.x;
    const int sub = (kSplit == 1) ? 0 : (int) blockIdx.x;
    const int r = (kSplit == 1) ? (int) blockIdx.x : (int) blockIdx.y;
    if (tid == 0) {
        s_ep = next_epoch<kMulti>(sa.my_epoch);
        if constexpr (kSplit > 1 && kDoNorm)
            s_nep = *reinterpret_cast<const volatile uint32_t*>(row_cnt + 2 * kDs41TpMaxT) + 1u;
        s_host_ok = 1u;
        uint32_t any_cpu = 0u;
        for (int j = 0; j < K; ++j) {
            const int32_t id = rids[r * K + j];
            const bool valid = id >= 0 && id < n_expert;
            const uint8_t bf = d_bus_mask ? d_bus_mask[r * K + j] : 0u;
            const bool from_bus = valid && (bf == 1u);
            const bool skip_bus = (bf == 2u);
            const bool own = valid && !skip_bus && (from_bus || !d_mask || d_mask[id] != 0);
            const bool from_host = own && !from_bus && d_ring_tab != nullptr && d_ring_tab[id] == 0ULL;
            s_on[j] = own ? 1u : 0u;
            s_bus[j] = from_bus ? 1u : 0u;
            s_host[j] = from_host ? 1u : 0u;
            s_w[j] = own ? rw[r * K + j] : 0.f;
            any_cpu |= from_host ? 1u : 0u;
        }
        s_row_cpu = any_cpu;
    }
    __syncthreads();
    const uint32_t nep = (kSplit > 1 && kDoNorm) ? s_nep : 0u;
    if constexpr (kSplit > 1 && kDoNorm) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && tid < kDs41TpMaxT)
            row_cnt[((int) (nep & 1u) ^ 1) * kDs41TpMaxT + tid] = 0u;
    }

    if (bell != nullptr && seq != nullptr && (wait_bell_always != 0 || s_row_cpu != 0u)) {
        if (tid == 0)
            s_host_ok = doorbell_spin_tp(&bell->done, *seq, &bell->abort, sa.abort_flag, sa.timeout_flag, abort_every)
                            ? 1u
                            : 0u;
        __syncthreads();
    }

    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    char* peer_slot = reinterpret_cast<char*>(sa.peer_recv + (size_t) slot * sa.stride);
    const char* my_slot = reinterpret_cast<const char*>(sa.my_recv + (size_t) slot * sa.stride);
    const bool host_ok = (s_host_ok != 0u) && (host_rows != nullptr);

    constexpr size_t kN4 = kDs41TpWidth >> 2;
    const size_t row4_off = (size_t) r * kN4;
    const int col0 = (kSplit == 1) ? tid : (sub * kDs41TpSplitThreads + tid);
    const float4* sh4 = sh_out ? (reinterpret_cast<const float4*>(sh_out) + row4_off) : nullptr;
    float4 u[kItems];
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        const int i = col0 + k * kThreads;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < K; ++j) {
            if (!s_on[j]) continue;
            const size_t p_off = (size_t) (r * K + j) * kN4 + (size_t) i;
            float4 v;
            if (s_bus[j]) {
                if (!bus_rows) continue;
                v = reinterpret_cast<const float4*>(bus_rows)[p_off];
            } else if (s_host[j]) {
                if (!host_ok) continue;
                v = ld_cv_v4_f32(reinterpret_cast<const float4*>(host_rows) + p_off);
            } else {
                v = reinterpret_cast<const float4*>(ex_rows)[p_off];
            }
            const float w = s_w[j];
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        if (sh4) acc = add4(acc, sh4[i]);
        u[k] = wire_push_vec<kWire>(acc, peer_slot, row4_off + (size_t) i);
    }

    tp_ar_hc_tail<kWire, kMulti, kP2P, kDoNorm, kSplit>(
        tid, sub, r, ep, nep, u, my_slot, out_ar, x, coef_post, coef_post_stride, x_out, coef_pre, coef_pre_stride,
        norm_w, rms_eps, cur, out_norm, out_q8, row_ss, row_cnt, sa, s_post, s_comb, s_pre, s_red, &s_scale);
}

// ---- Kernel 4: ds41_plan_v8_kernel (9-bit ballot radix planner + optional Rank 0 doorbell trigger) ---------------

__global__ void __launch_bounds__(kPlanThreads, 1)
ds41_plan_v8_dev_kernel(const int32_t* __restrict__ rids, const uint64_t* __restrict__ d_tab,
                        const uint8_t* __restrict__ d_mask, const uint64_t* __restrict__ d_ring_tab, int T, int K,
                        int n_expert, int layer, unsigned long long* __restrict__ grp_ptr,
                        int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst,
                        int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_expert_ids,
                        uint32_t* __restrict__ d_ring_mask, int32_t* __restrict__ ids_m,
                        const float* __restrict__ x_src, float* __restrict__ x_host, int x_width, Ds41MoeBell* bell,
                        uint32_t* __restrict__ seq, int always_ring) {
    bk::pdl_wait();
    __shared__ uint32_t bits[kPlanWarps][9], active[kPlanWarps], leaders[kPlanWarps];
    __shared__ uint32_t s_off_rows, s_stopped, s_ticket;

    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, pairs = T * K;
    if (t == 0) s_off_rows = 0u;
    const int32_t raw = t < pairs ? rids[t] : -1;
    const bool valid = raw >= 0 && raw < n_expert;
    const int id = valid ? raw : 0;
    const uint64_t blob = valid ? d_tab[id] : 0ULL;
    const bool own = valid && (!d_mask || d_mask[id] != 0);
    const bool is_local = own && (blob != 0ULL);
    const bool is_cpu = own && (blob == 0ULL) && (d_ring_tab != nullptr) && (d_ring_tab[id] == 0ULL);

    if (t < pairs) ent_expert_ids[t] = is_local ? id : -1;
#pragma unroll
    for (int b = 0; b < 9; ++b) {
        const uint32_t on = __ballot_sync(0xffffffffu, (id & (1 << b)) != 0);
        if (lane == 0) bits[warp][b] = on;
    }
    const uint32_t live = __ballot_sync(0xffffffffu, is_local);
    if (lane == 0) active[warp] = live;
    __syncthreads();

    uint32_t lt[kPlanWarps];
    int first = 0, rank = 0;
#pragma unroll
    for (int w = 0; w < kPlanWarps; ++w) {
        uint32_t smaller = 0u, eq = active[w];
#pragma unroll
        for (int b = 8; b >= 0; --b) {
            const uint32_t u = bits[w][b];
            const uint32_t mask = 0u - uint32_t((id >> b) & 1);
            smaller |= eq & ~u & mask;
            eq &= ~(u ^ mask);
        }
        lt[w] = smaller;
        first += __popc(smaller);
        const uint32_t prior = (w < warp) ? ~0u : (w == warp ? ((1u << lane) - 1u) : 0u);
        rank += __popc(eq & prior);
    }

    const uint32_t lead = __ballot_sync(0xffffffffu, is_local && rank == 0);
    if (lane == 0) leaders[warp] = lead;
    if (is_cpu) atomicOr(&s_off_rows, 1u << (t / K));
    __syncthreads();

    if (t == 0) {
        int groups = 0, count = 0;
#pragma unroll
        for (int w = 0; w < kPlanWarps; ++w) {
            groups += __popc(leaders[w]);
            count += __popc(active[w]);
        }
        grp_start[groups] = count;
        *n_groups = groups;
    }
    if (is_local) {
        if (rank == 0) {
            int group = 0;
#pragma unroll
            for (int w = 0; w < kPlanWarps; ++w) group += __popc(lt[w] & leaders[w]);
            grp_ptr[group] = (unsigned long long) blob;
            grp_start[group] = first;
        }
        ent_dst[first + rank] = t;
        ent_tok[first + rank] = t / K;
    }
    __syncthreads();

    // All exl3_expert_grouped_v8_dev plan outputs are now committed; let PDL dependents start while Rank 0 rings.
    bk::pdl_launch_dependents();

    const uint32_t off_rows = s_off_rows;
    if (d_ring_mask && t == 0) *d_ring_mask = off_rows;
    if (off_rows == 0u && !always_ring) return;

    if (bell == nullptr || seq == nullptr) {
        if (ids_m && t < pairs) ids_m[t] = is_cpu ? raw : -1;
        if (always_ring && seq != nullptr && t == 0) {
            uint32_t ticket = *seq + 1u;
            *seq = ticket ? ticket : 1u;
        }
        return;
    }

    if (t == 0) {
        const uint32_t stopped = bk::doorbell_load_acquire(&bell->abort);
        s_stopped = stopped;
        if (!stopped) {
            uint32_t ticket = *seq + 1u;
            if (!ticket) ticket = 1u;
            *seq = ticket;
            s_ticket = ticket;
        }
    }
    __syncthreads();
    if (s_stopped != 0u) return;

    if (ids_m && t < pairs) ids_m[t] = is_cpu ? raw : -1;
    if (x_src && x_host) {
        const bool vec = (x_width & 3) == 0 && (((uintptr_t) x_src | (uintptr_t) x_host) & 15u) == 0;
        for (int r = 0; r < T; ++r) {
            if (((off_rows >> r) & 1u) == 0u) continue;
            const float* src = x_src + (size_t) r * x_width;
            float* dst = x_host + (size_t) r * x_width;
            if (vec) {
                const int n4 = x_width >> 2;
                const float4* s4 = reinterpret_cast<const float4*>(src);
                float4* d4 = reinterpret_cast<float4*>(dst);
                for (int c = t; c < n4; c += kPlanThreads) d4[c] = s4[c];
            } else {
                for (int c = t; c < x_width; c += kPlanThreads) dst[c] = src[c];
            }
        }
    }
    if (t == 0) bk::doorbell_store_relaxed(&bell->ticket, s_ticket);
    // Barrier orders d_ring_mask, ids_m, x_host, and ticket before system-scope release on bell->ring.
    __syncthreads();
    if (t == 0) {
        bk::doorbell_store_release(&bell->ring,
                                   1u | ((uint32_t) (layer & 0xff) << 8) | ((uint32_t) (T & 0xffff) << 16));
    }
}

// ---- Kernel 5: ds41_tp_dspark_bcast_f32 / bf16 -------------------------------------------------------------------

template <int kWire>
__global__ void __launch_bounds__(kBcastThreads, 1)
ds41_tp_dspark_bcast_kernel(const float* __restrict__ src, float* __restrict__ dst, int total_elems, SyncArgs sa) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = (int) threadIdx.x;
    const int total4 = total_elems >> 2;
    const int cap4 = (kWire == kWireF32) ? (sa.stride >> 2) : (sa.stride >> 1);

    for (int off4 = 0; off4 < total4; off4 += cap4) {
        const int n4 = min(cap4, total4 - off4);
        if (tid == 0) s_ep = next_epoch<false>(sa.my_epoch);
        __syncthreads();
        const uint64_t ep = s_ep;
        const int slot = (int) (ep & (TpSync::kSlots - 1));
        char* peer_slot = reinterpret_cast<char*>(sa.peer_recv + (size_t) slot * sa.stride);
        const char* my_slot = reinterpret_cast<const char*>(sa.my_recv + (size_t) slot * sa.stride);

        if (sa.rank == 0) {
            const float4* s4 = reinterpret_cast<const float4*>(src) + off4;
            float4* d4 = dst ? (reinterpret_cast<float4*>(dst) + off4) : nullptr;
            for (int i = tid; i < n4; i += kBcastThreads) {
                const float4 dec = wire_push_vec<kWire>(s4[i], peer_slot, (size_t) i);
                if (d4) d4[i] = dec;
            }
            __syncthreads();
            if (off4 + n4 >= total4) bk::pdl_launch_dependents();
            if (tid == 0) {
                st_release_sys_u64(sa.peer_sig, ep);
                spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag);
            }
            __syncthreads();
        } else {
            if (off4 == 0) bk::pdl_launch_dependents();
            if (tid == 0) spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag);
            __syncthreads();
            float4* d4 = reinterpret_cast<float4*>(dst) + off4;
            for (int i = tid; i < n4; i += kBcastThreads) d4[i] = wire_pull_vec<kWire>(my_slot, (size_t) i);
            __syncthreads();
            // Acknowledge only after all threads finish reading my_slot so rank 0 cannot wrap and overwrite it.
            if (tid == 0) st_release_sys_u64(sa.peer_sig, ep);
            __syncthreads();
        }
    }
}

// ---- Kernel 6 & 7: standalone ds41_doorbell_spin_tp and ds41_doorbell_spin_plan ----------------------------------

__global__ void __launch_bounds__(1, 1)
ds41_doorbell_spin_tp_kernel(Ds41MoeBell* bell, const uint32_t* __restrict__ seq, const uint32_t* __restrict__ tp_abort,
                             uint32_t* __restrict__ timeout_flag, int abort_every, uint32_t* __restrict__ ok_out) {
    bk::pdl_wait();
    const bool ok = doorbell_spin_tp(&bell->done, *seq, &bell->abort, tp_abort, timeout_flag, abort_every);
    if (ok_out) *ok_out = ok ? 1u : 0u;
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kPlanThreads, 1)
ds41_doorbell_spin_plan_kernel(Ds41MoeBell* bell, const uint32_t* __restrict__ seq, const Ds41BusPlan* h_plan,
                               unsigned long long* __restrict__ d_grp_ptr, int32_t* __restrict__ d_grp_start,
                               int32_t* __restrict__ d_n_groups, int32_t* __restrict__ d_ent_dst,
                               int32_t* __restrict__ d_ent_tok, int32_t* __restrict__ d_ent_expert_ids,
                               uint8_t* __restrict__ d_bus_mask, int pairs, const uint32_t* __restrict__ tp_abort,
                               uint32_t* __restrict__ timeout_flag, int abort_every) {
    bk::pdl_wait();
    __shared__ uint32_t s_ok;
    __shared__ int32_t s_ng, s_ne;
    const int t = (int) threadIdx.x;
    if (t == 0) {
        const bool ok = doorbell_spin_tp(&bell->done, *seq, &bell->abort, tp_abort, timeout_flag, abort_every);
        s_ok = ok ? 1u : 0u;
        const int32_t ng = (ok && h_plan) ? h_plan->n_groups : 0;
        s_ng = ng;
        s_ne = (ng > 0) ? h_plan->grp_start[ng] : 0;
        if (d_n_groups) *d_n_groups = ng;
    }
    __syncthreads();
    if (!s_ok || !h_plan) {
        bk::pdl_launch_dependents();
        return;
    }
    // System-scope acquire on every thread orders subsequent reads of host-mapped h_plan after host release.
    if (t > 0) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
    if (d_bus_mask && t < pairs) d_bus_mask[t] = h_plan->pair_flag[t];
    const int32_t ng = s_ng;
    if (ng > 0) {
        if (t < ng) d_grp_ptr[t] = h_plan->grp_ptr[t];
        for (int i = t; i <= ng; i += kPlanThreads) d_grp_start[i] = h_plan->grp_start[i];
        if (t < s_ne) {
            d_ent_dst[t] = h_plan->ent_dst[t];
            d_ent_tok[t] = h_plan->ent_tok[t];
        }
        if (t < pairs) d_ent_expert_ids[t] = h_plan->ent_expert_ids[t];
    }
    bk::pdl_launch_dependents();
}

// ---- Dispatch helpers --------------------------------------------------------------------------------------------

void validate_ar_sync(int T, Ds41WireFormat wire, const TpSync& sync) {
    if (T < 1 || T > kDs41TpMaxT) throw std::invalid_argument("deepseek41 tp_fused: T out of range");
    const int need = (wire == Ds41WireFormat::F32) ? (T * kDs41TpWidth) : (T * (kDs41TpWidth / 2));
    if (sync.max_f32_elems < need)
        throw std::invalid_argument("deepseek41 tp_fused: TpSync slot too small for T rows");
}

template <int kWire, bool kDoNorm>
void launch_ar_hc(const float* in_local, float* out_ar, const float* x, const float* coef_post, int post_stride,
                  float* x_out, const float* coef_pre, int pre_stride, const float* norm_w, float rms_eps, float* cur,
                  float* out_norm, void* out_q8, float* row_ss, uint32_t* row_cnt, int T, const TpSync& sync,
                  cudaStream_t st) {
    const SyncArgs sa = make_sync_args(sync);
    const bool use_split = (T <= kDs41TpSplitMaxT) && (!kDoNorm || (row_ss != nullptr && row_cnt != nullptr));
    auto go = [&](auto fn, dim3 g, dim3 b, float* rs, uint32_t* rc) {
        bk::launch_pdl(fn, g, b, 0, st, in_local, out_ar, x, coef_post, post_stride, x_out, coef_pre, pre_stride,
                       norm_w, rms_eps, cur, out_norm, out_q8, rs, rc, sa);
    };
    if (use_split) {
        const dim3 g(kDs41TpSplit, (unsigned) T), b(kDs41TpSplitThreads);
        if (sync.link == TpLink::P2P) go(ds41_tp_ar_hc_kernel<kWire, true, true, kDoNorm, kDs41TpSplit>, g, b, row_ss, row_cnt);
        else go(ds41_tp_ar_hc_kernel<kWire, true, false, kDoNorm, kDs41TpSplit>, g, b, row_ss, row_cnt);
    } else {
        const dim3 g((unsigned) T), b(kDs41TpThreads);
        if (T == 1) go(ds41_tp_ar_hc_kernel<kWire, false, true, kDoNorm, 1>, g, b, nullptr, nullptr);
        else if (sync.link == TpLink::P2P) go(ds41_tp_ar_hc_kernel<kWire, true, true, kDoNorm, 1>, g, b, nullptr, nullptr);
        else go(ds41_tp_ar_hc_kernel<kWire, true, false, kDoNorm, 1>, g, b, nullptr, nullptr);
    }
}

template <int kWire, bool kDoNorm>
void launch_moe_merge_ar_hc(const Ds41MoeMergeArHcArgs& a, const TpSync& sync, cudaStream_t st) {
    const SyncArgs sa = make_sync_args(sync);
    const int wait_all = a.wait_bell_always ? 1 : 0;
    const bool use_split = (a.T <= kDs41TpSplitMaxT) && (!kDoNorm || (a.row_ss != nullptr && a.row_cnt != nullptr));
    auto go = [&](auto fn, dim3 g, dim3 b, float* rs, uint32_t* rc) {
        bk::launch_pdl(fn, g, b, 0, st, a.ex_rows, a.bus_rows, a.d_bus_mask, a.host_rows, a.rw, a.rids, a.d_mask,
                       a.d_ring_tab, a.sh_out, a.bell, a.seq, wait_all, a.abort_every, a.K, a.n_expert, a.out_ar, a.x,
                       a.coef_post, a.coef_post_stride, a.x_out, a.coef_pre, a.coef_pre_stride, a.norm_w, a.rms_eps,
                       a.cur, a.out_norm, a.out_q8, rs, rc, sa);
    };
    if (use_split) {
        const dim3 g(kDs41TpSplit, (unsigned) a.T), b(kDs41TpSplitThreads);
        if (sync.link == TpLink::P2P) go(ds41_moe_merge_ar_hc_kernel<kWire, true, true, kDoNorm, kDs41TpSplit>, g, b, a.row_ss, a.row_cnt);
        else go(ds41_moe_merge_ar_hc_kernel<kWire, true, false, kDoNorm, kDs41TpSplit>, g, b, a.row_ss, a.row_cnt);
    } else {
        const dim3 g((unsigned) a.T), b(kDs41TpThreads);
        if (a.T == 1) go(ds41_moe_merge_ar_hc_kernel<kWire, false, true, kDoNorm, 1>, g, b, nullptr, nullptr);
        else if (sync.link == TpLink::P2P) go(ds41_moe_merge_ar_hc_kernel<kWire, true, true, kDoNorm, 1>, g, b, nullptr, nullptr);
        else go(ds41_moe_merge_ar_hc_kernel<kWire, true, false, kDoNorm, 1>, g, b, nullptr, nullptr);
    }
}

template <int kWire>
void launch_dspark_bcast(const float* src, float* dst, int n, int width, const TpSync& sync, void* stream,
                         const char* name) {
    if (n <= 0) return;
    if (n > kDs41TpDsparkMaxRows || width <= 0 || (width & 3) != 0)
        throw std::invalid_argument(std::string("deepseek41 ") + name + ": bad n or width");
    const SyncArgs sa = make_sync_args(sync);
    if (sa.stride < 4) throw std::invalid_argument(std::string("deepseek41 ") + name + ": TpSync slot too small");
    if (sa.rank == 0 && !src) throw std::invalid_argument(std::string("deepseek41 ") + name + ": null rank-0 src");
    if (sa.rank != 0 && !dst) throw std::invalid_argument(std::string("deepseek41 ") + name + ": null rank-1 dst");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    bk::launch_pdl(ds41_tp_dspark_bcast_kernel<kWire>, dim3(1), dim3(kBcastThreads), 0, st, src, dst, n * width, sa);
    check_launch(name);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace

void ds41_tp_ar_hc_norm_q8(const Ds41TpArHcNormQ8Args& a, const TpSync& sync, void* stream) {
    if (a.T <= 0) return;
    validate_ar_sync(a.T, a.wire, sync);
    if (!a.in_local || !a.x || !a.coef_post || !a.x_out || !a.coef_pre || !a.norm_w || !a.out_norm)
        throw std::invalid_argument("deepseek41 ds41_tp_ar_hc_norm_q8: null required pointer");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.wire == Ds41WireFormat::F32)
        launch_ar_hc<kWireF32, true>(a.in_local, a.out_ar, a.x, a.coef_post, a.coef_post_stride, a.x_out, a.coef_pre,
                                     a.coef_pre_stride, a.norm_w, a.rms_eps, a.cur, a.out_norm, a.out_q8, a.row_ss,
                                     a.row_cnt, a.T, sync, st);
    else
        launch_ar_hc<kWireBF16, true>(a.in_local, a.out_ar, a.x, a.coef_post, a.coef_post_stride, a.x_out, a.coef_pre,
                                      a.coef_pre_stride, a.norm_w, a.rms_eps, a.cur, a.out_norm, a.out_q8, a.row_ss,
                                      a.row_cnt, a.T, sync, st);
    check_launch("ds41_tp_ar_hc_norm_q8");
    if (!stream) cudaStreamSynchronize(nullptr);
}

void ds41_tp_ar_hc_only(const Ds41TpArHcOnlyArgs& a, const TpSync& sync, void* stream) {
    if (a.T <= 0) return;
    validate_ar_sync(a.T, a.wire, sync);
    if (!a.in_local || !a.x || !a.coef_post || !a.x_out)
        throw std::invalid_argument("deepseek41 ds41_tp_ar_hc_only: null required pointer");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.wire == Ds41WireFormat::F32)
        launch_ar_hc<kWireF32, false>(a.in_local, a.out_ar, a.x, a.coef_post, a.coef_post_stride, a.x_out, nullptr, 0,
                                      nullptr, 0.f, nullptr, nullptr, nullptr, nullptr, nullptr, a.T, sync, st);
    else
        launch_ar_hc<kWireBF16, false>(a.in_local, a.out_ar, a.x, a.coef_post, a.coef_post_stride, a.x_out, nullptr, 0,
                                       nullptr, 0.f, nullptr, nullptr, nullptr, nullptr, nullptr, a.T, sync, st);
    check_launch("ds41_tp_ar_hc_only");
    if (!stream) cudaStreamSynchronize(nullptr);
}

void ds41_moe_merge_ar_hc(const Ds41MoeMergeArHcArgs& a, const TpSync& sync, void* stream) {
    if (a.T <= 0) return;
    validate_ar_sync(a.T, a.wire, sync);
    if (a.K < 1 || a.K > kDs41TpMaxK || a.n_expert < 1 || a.n_expert > kDs41TpMaxExperts)
        throw std::invalid_argument("deepseek41 ds41_moe_merge_ar_hc: bad K or n_expert");
    if (!a.ex_rows || !a.rw || !a.rids || !a.x || !a.coef_post || !a.x_out)
        throw std::invalid_argument("deepseek41 ds41_moe_merge_ar_hc: null required pointer");
    if (a.bell && !a.seq)
        throw std::invalid_argument("deepseek41 ds41_moe_merge_ar_hc: bell requires seq");
    const bool do_norm = (a.out_norm != nullptr);
    if (do_norm && (!a.coef_pre || !a.norm_w))
        throw std::invalid_argument("deepseek41 ds41_moe_merge_ar_hc: out_norm requires coef_pre and norm_w");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.wire == Ds41WireFormat::F32) {
        if (do_norm) launch_moe_merge_ar_hc<kWireF32, true>(a, sync, st);
        else launch_moe_merge_ar_hc<kWireF32, false>(a, sync, st);
    } else {
        if (do_norm) launch_moe_merge_ar_hc<kWireBF16, true>(a, sync, st);
        else launch_moe_merge_ar_hc<kWireBF16, false>(a, sync, st);
    }
    check_launch("ds41_moe_merge_ar_hc");
    if (!stream) cudaStreamSynchronize(nullptr);
}

void ds41_plan_v8_kernel(const Ds41PlanV8Args& a, void* stream) {
    if (a.T <= 0) return;
    if (a.T > kDs41TpMaxT || a.K < 1 || a.K > kDs41TpMaxK || a.T * a.K > kDs41TpMaxPairs || a.n_expert < 1 ||
        a.n_expert > kDs41TpMaxExperts || a.layer < 0 || a.layer > 255)
        throw std::invalid_argument("deepseek41 ds41_plan_v8_kernel: bad geometry");
    if (!a.rids || !a.d_tab || !a.grp_ptr || !a.grp_start || !a.n_groups || !a.ent_dst || !a.ent_tok ||
        !a.ent_expert_ids)
        throw std::invalid_argument("deepseek41 ds41_plan_v8_kernel: null required pointer");
    if ((a.bell || a.always_ring) && !a.seq)
        throw std::invalid_argument("deepseek41 ds41_plan_v8_kernel: bell/always_ring requires seq");
    if ((a.x_src != nullptr) != (a.x_host != nullptr))
        throw std::invalid_argument("deepseek41 ds41_plan_v8_kernel: x_src and x_host must both be set or null");
    if (a.x_src && a.x_width <= 0)
        throw std::invalid_argument("deepseek41 ds41_plan_v8_kernel: bad x_width");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    bk::launch_pdl(ds41_plan_v8_dev_kernel, dim3(1), dim3(kPlanThreads), 0, st, a.rids, a.d_tab, a.d_mask,
                   a.d_ring_tab, a.T, a.K, a.n_expert, a.layer, a.grp_ptr, a.grp_start, a.n_groups, a.ent_dst,
                   a.ent_tok, a.ent_expert_ids, a.d_ring_mask, a.ids_m, a.x_src, a.x_host, a.x_width, a.bell, a.seq,
                   a.always_ring ? 1 : 0);
    check_launch("ds41_plan_v8_kernel");
    if (!stream) cudaStreamSynchronize(nullptr);
}

void ds41_tp_dspark_bcast_f32(const float* src, float* dst, int n, int width, const TpSync& sync, void* stream) {
    launch_dspark_bcast<kWireF32>(src, dst, n, width, sync, stream, "ds41_tp_dspark_bcast_f32");
}

void ds41_tp_dspark_bcast_bf16(const float* src, float* dst, int n, int width, const TpSync& sync, void* stream) {
    launch_dspark_bcast<kWireBF16>(src, dst, n, width, sync, stream, "ds41_tp_dspark_bcast_bf16");
}

void ds41_doorbell_spin_tp(Ds41MoeBell* bell, const uint32_t* seq, const TpSync& sync, void* stream, int abort_every,
                           uint32_t* ok_out) {
    if (!bell || !seq) throw std::invalid_argument("deepseek41 ds41_doorbell_spin_tp: null bell or seq");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    bk::launch_pdl(ds41_doorbell_spin_tp_kernel, dim3(1), dim3(1), 0, st, bell, seq, sync.d_abort, sync.d_timeout,
                   abort_every, ok_out);
    check_launch("ds41_doorbell_spin_tp");
    if (!stream) cudaStreamSynchronize(nullptr);
}

void ds41_doorbell_spin_plan(Ds41MoeBell* bell, const uint32_t* seq, const Ds41BusPlan* h_plan,
                             unsigned long long* d_grp_ptr, int32_t* d_grp_start, int32_t* d_n_groups,
                             int32_t* d_ent_dst, int32_t* d_ent_tok, int32_t* d_ent_expert_ids, uint8_t* d_bus_mask,
                             int pairs, const TpSync& sync, void* stream, int abort_every) {
    if (!bell || !seq || !h_plan || !d_grp_ptr || !d_grp_start || !d_n_groups || !d_ent_dst || !d_ent_tok ||
        !d_ent_expert_ids || pairs < 0 || pairs > kDs41TpMaxPairs)
        throw std::invalid_argument("deepseek41 ds41_doorbell_spin_plan: bad arguments");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    bk::launch_pdl(ds41_doorbell_spin_plan_kernel, dim3(1), dim3(kPlanThreads), 0, st, bell, seq, h_plan, d_grp_ptr,
                   d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, d_ent_expert_ids, d_bus_mask, pairs, sync.d_abort,
                   sync.d_timeout, abort_every);
    check_launch("ds41_doorbell_spin_plan");
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::models::deepseek41
