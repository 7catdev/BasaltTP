// src/models/mistral5/kernels/tp_ar_wire.cuh - the decode all-reduce of a residual update, folded into the stream step
// (tp_ar_stream_step), with the partial sent over the wire as FP32, BF16 or block-32 MXFP8.
//
// Part of tp_ops.cu: it is included there after the exchange helpers (SyncArgs, next_epoch, exchange_signal,
// exchange_wait, pair_sum, prefetch_l2_slice) and opens the same anonymous namespace. Its host code is D3's consumer
// (tp_ar_d3_ok, tp_ar_stream_step_consume), after the kernel.
//
// Rank identity: each rank sums decode(encode(its own partial)) and decode(the peer's wire), rank 0's first, so both
// ranks add the same two FP32 values in the same order and hold the same bits, whatever the wire.
//
// The wire, in the peer's FP32 slot (a row's FP32 size or less, so the inbox needs no more room):
//   kWireF32  a row is W floats (16 B a thread);
//   kWireBF16 a row is W bf16, round to nearest even (8 B a thread);
//   kWireFP8  a row is W E4M3 codes (4 B a thread) then W / 32 UE8M0 block scales (a warp's four in one 32-bit word):
//             each 32-value block (8 lanes) is scaled by the smallest power of two that brings its |max| to 448 or less.
//
// With the MoE latent (kLat, tp_ar_attn_moe_stream_step): when no pair of the layer is off the cards, the same slot also
// carries each row's masked weighted latent sum in FP32 after the wire's rows (from byte LatArgs::off), threads
// [0, lat width / 4) a float4 each - tp_latent_ar_norm_kernel's thread mapping for a latent of 1024 or less, so its sum,
// its block sum and its norm are that kernel's bits. One epoch, one signal, one wait for both.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "q8_1_put.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

constexpr int kWireF32 = 0, kWireBF16 = 1, kWireFP8 = 2;

__device__ __forceinline__ void st_wt_v2_u32(uint2* p, uint2 v) {
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void st_wt_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint2 ld_cg_v2_u32(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint2 wire_bf16_pack(float4 v) {
    const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(v.x)), b = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
    const uint32_t c = __bfloat16_as_ushort(__float2bfloat16_rn(v.z)), d = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
    return make_uint2(a | b << 16, c | d << 16);
}
__device__ __forceinline__ float4 wire_bf16_unpack(uint2 p) {
    return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u), __uint_as_float(p.y << 16),
                       __uint_as_float(p.y & 0xffff0000u));
}

// The block scale's biased exponent b (scale 2^(b - 127)) for a block whose |max| is amax: the smallest with
// amax / scale <= 448, clamped to [1, 253] so both the scale and its inverse are normal powers of two.
__device__ __forceinline__ uint32_t wire_fp8_exp(float amax) {
    const uint32_t bits = __float_as_uint(amax);
    const int e = (int) (bits >> 23 & 0xffu) - 8 + ((bits & 0x7fffffu) > 0x600000u ? 1 : 0);   // 448 = 1.75 x 2^8
    return (uint32_t) min(max(e, 1), 253);
}
__device__ __forceinline__ uint32_t wire_fp8_codes(float4 v, uint32_t b) {
    const float inv = __uint_as_float((254u - b) << 23);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    return lo | hi << 16;
}
__device__ __forceinline__ float4 wire_fp8_decode(uint32_t q, uint32_t b) {
    const float s = __uint_as_float(b << 23);
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q >> 16), __NV_E4M3)));
    return make_float4(lo.x * s, lo.y * s, hi.x * s, hi.y * s);
}

// Push this thread's 4 values of row r into the peer's slot and return what the peer will decode of them.
template <int kWire>
__device__ __forceinline__ float4 wire_push(float4 u, char* peer_slot, int r, int W, int tid) {
    if constexpr (kWire == kWireF32) {
        st_wt_v4_f32(reinterpret_cast<float4*>(peer_slot + (size_t) r * W * 4) + tid, u);
        return u;
    } else if constexpr (kWire == kWireBF16) {
        const uint2 p = wire_bf16_pack(u);
        st_wt_v2_u32(reinterpret_cast<uint2*>(peer_slot + (size_t) r * W * 2) + tid, p);
        return wire_bf16_unpack(p);
    } else {
        float amax = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint32_t b = wire_fp8_exp(amax), q = wire_fp8_codes(u, b);
        char* row = peer_slot + (size_t) r * (W + W / 32);
        st_wt_u32(reinterpret_cast<uint32_t*>(row) + tid, q);
        // lanes 0, 8, 16, 24 hold the warp's four block scales: one word, written by lane 0
        const uint32_t b1 = __shfl_sync(0xffffffffu, b, 8), b2 = __shfl_sync(0xffffffffu, b, 16),
                       b3 = __shfl_sync(0xffffffffu, b, 24);
        if ((tid & 31) == 0) st_wt_u32(reinterpret_cast<uint32_t*>(row + W) + (tid >> 5), b | b1 << 8 | b2 << 16 | b3 << 24);
        return wire_fp8_decode(q, b);
    }
}

// The peer's 4 values of row r from our slot (after the exchange).
template <int kWire>
__device__ __forceinline__ float4 wire_pull(const char* my_slot, int r, int W, int tid) {
    if constexpr (kWire == kWireF32) {
        return ld_cg_v4_f32(reinterpret_cast<const float4*>(my_slot + (size_t) r * W * 4) + tid);
    } else if constexpr (kWire == kWireBF16) {
        return wire_bf16_unpack(ld_cg_v2_u32(reinterpret_cast<const uint2*>(my_slot + (size_t) r * W * 2) + tid));
    } else {
        const char* row = my_slot + (size_t) r * (W + W / 32);
        const uint32_t q = ld_cg_u32(reinterpret_cast<const uint32_t*>(row) + tid);
        const uint32_t bw = ld_cg_u32(reinterpret_cast<const uint32_t*>(row + W) + (tid >> 5));
        return wire_fp8_decode(q, bw >> ((tid >> 3 & 3) * 8) & 0xffu);
    }
}

__device__ __forceinline__ float tp_sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct LatArgs {   // the latent that rides along (kLat)
    const float *ex_rows, *rw;
    const int32_t* ids;
    const uint8_t *own_mask, *has_cpu;   // has_cpu: the layer's device byte (null: always ride)
    const float* norm;
    float* out;
    int k, width, off;                   // off: the latent rows' first byte in the slot (16-byte aligned)
};

struct TpStepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
    const void* pf_ptr;
    size_t pf_bytes;
    LatArgs lat;
};

// 8 consecutive lanes hold 8 x 4 = 32 consecutive floats = 1 exact Q81 block.
__device__ __forceinline__ void q8_1_put4(float4 y, Q81* qrow, int tid) {
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    float sum = (y.x + y.y) + (y.z + y.w);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    Q81& dst = qrow[tid >> 3];
    const int base = (tid & 7) << 2;
    dst.qs[base + 0] = basalt::kernels::q8_1_quant(y.x, d, amax);
    dst.qs[base + 1] = basalt::kernels::q8_1_quant(y.y, d, amax);
    dst.qs[base + 2] = basalt::kernels::q8_1_quant(y.z, d, amax);
    dst.qs[base + 3] = basalt::kernels::q8_1_quant(y.w, d, amax);
    if ((tid & 7) == 0) dst.ds = basalt::kernels::q8_1_ds(d, sum);
}

// A block per row, a thread per 4 columns (width % 128 == 0, so every warp holds whole 32-value blocks).
// kD3 (tp_ar_stream_step_consume; BF16 wire over P2P): the producer GEMV already pushed this rank's BF16 row into the
// peer's slot and published the epoch (native_mmvq_mx_epilogue.cuh), leaving the same BF16 row at a.update: the kernel
// reads the epoch back, waits for the peer's and sums the two rows as wire_push / wire_pull would.
template <int kWire, bool kMulti, bool kP2P, bool kHasU2, bool kLat = false, bool kD3 = false>
__global__ void __launch_bounds__(1024) tp_ar_stream_step_kernel(const TpStepArgs a, SyncArgs sa) {
    static_assert(!kD3 || (kWire == kWireBF16 && kP2P && !kHasU2 && !kLat), "D3: the BF16 wire over P2P, one update");
    basalt::kernels::pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ float2 part[32];
    __shared__ float2 tot;
    __shared__ float lpart[32], ltot;
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const int W = a.width, nv = W >> 2;
    if (tid == 0) s_ep = kD3 ? *reinterpret_cast<const volatile uint64_t*>(sa.my_epoch) : next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (basalt::kernels::TpSync::kSlots - 1));
    char* peer_slot = reinterpret_cast<char*>(sa.peer_recv + (size_t) slot * sa.stride);
    const char* my_slot = reinterpret_cast<const char*>(sa.my_recv + (size_t) slot * sa.stride);

    float4 u;
    if constexpr (kD3) {
        (void) peer_slot;
        u = wire_bf16_unpack(reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(a.update) + (size_t) r * W)[tid]);
    } else {
        u = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[tid];
        if constexpr (kHasU2) u = add4(u, reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[tid]);
        u = wire_push<kWire>(u, peer_slot, r, W, tid);
    }
    // the latent's row (kLat, no pair off the cards): tp_latent_ar_norm_kernel's partial, pushed beside the update
    const bool dl = kLat && (a.lat.has_cpu == nullptr || *a.lat.has_cpu == 0);   // the same on every block and rank
    const bool lt = dl && tid < (a.lat.width >> 2);
    const size_t lrow = (size_t) a.lat.off + (size_t) r * a.lat.width * 4;
    float4 lv = make_float4(0.f, 0.f, 0.f, 0.f), lg = lv;
    if constexpr (kLat) {
        if (lt) {
            Slots sl;
            load_slots(sl, a.lat.rw, a.lat.ids, a.lat.own_mask, nullptr, r, a.lat.k);
            lv = masked_vec(sl, a.lat.ex_rows, nullptr, false, r, a.lat.k, a.lat.width, tid);
            st_wt_v4_f32(reinterpret_cast<float4*>(peer_slot + lrow) + tid, lv);
        }
    }
    __syncthreads();
    uint32_t arrived = 0u;
    if (!kD3 && tid == 0) arrived = exchange_signal<kMulti>(ep, sa.my_epoch, sa.peer_sig, sa.arrive_cnt);

    // Preload gates, residual streams, and next-read norms WHILE our P2P writes & peer signal are in flight!
    float wr[kStreams], ret[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * tp_sigmoidf(a.write[s]);
        ret[s] = 1.0f - a.max_forget * tp_sigmoidf(-a.retain[s]);
    }
    float4* xr = reinterpret_cast<float4*>(a.streams + (size_t) r * kStreams * W);
    float4 xv[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) xv[s] = xr[(size_t) s * nv + tid];
    float f[2][kStreams];
    float4 nrm[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j < a.reads) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) f[j][s] = tp_sigmoidf(a.read[j].logit[s]);
            nrm[j] = reinterpret_cast<const float4*>(a.read[j].norm)[tid];
        } else {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) f[j][s] = 0.f;
            nrm[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    if constexpr (kLat) {
        if (lt) lg = reinterpret_cast<const float4*>(a.lat.norm)[tid];
    }

    // Trigger dependent pre-PDL weight preloads before the P2P wait so the next GEMV overlaps the 3-5 us exchange.
    basalt::kernels::pdl_launch_dependents();
    if (tid == 0) exchange_wait<kMulti, kP2P>(ep, arrived, sa.my_sig, sa.local_ready, sa.abort_flag, sa.timeout_flag);
    else if (tid >= 32 && a.pf_ptr) prefetch_l2_slice(a.pf_ptr, a.pf_bytes, tid - 32, blockDim.x - 32, blockIdx.x, gridDim.x);
    __syncthreads();

    u = pair_sum(sa.rank, u, wire_pull<kWire>(my_slot, r, W, tid));
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        xv[s].x = xv[s].x * ret[s] + u.x * wr[s];
        xv[s].y = xv[s].y * ret[s] + u.y * wr[s];
        xv[s].z = xv[s].z * ret[s] + u.z * wr[s];
        xv[s].w = xv[s].w * ret[s] + u.w * wr[s];
        xr[(size_t) s * nv + tid] = xv[s];
    }
    float ls = 0.f;
    if constexpr (kLat) {
        if (lt) {
            lv = pair_sum(sa.rank, lv, ld_cg_v4_f32(reinterpret_cast<const float4*>(my_slot + lrow) + tid));
            ls += sq4(lv);
        }
        if (a.reads == 0 && !dl) return;
    } else {
        if (a.reads == 0) return;
    }

    float4 ov[2];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j < a.reads) {
            float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                t.x += f[j][s] * xv[s].x;
                t.y += f[j][s] * xv[s].y;
                t.z += f[j][s] * xv[s].z;
                t.w += f[j][s] * xv[s].w;
            }
            ov[j] = t;
            ss[j] = sq4(t);
        } else {
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
        if constexpr (kLat) ls += __shfl_xor_sync(0xffffffffu, ls, o);
    }
    if ((tid & 31) == 0) {
        part[tid >> 5] = make_float2(ss[0], ss[1]);
        if constexpr (kLat) lpart[tid >> 5] = ls;
    }
    __syncthreads();
    if (tid == 0) {
        float2 t = make_float2(0.f, 0.f);
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t.x += part[w].x, t.y += part[w].y;
        tot = t;
        if constexpr (kLat) {   // block_sum's order: the warps in turn from 0 (past the latent's warps, + 0 changes nothing)
            float l = 0.f;
            for (int w = 0; w < nw; ++w) l += lpart[w];
            ltot = l;
        }
    }
    __syncthreads();
    if constexpr (kLat) {
        if (lt) {
            const float il = 1.0f / sqrtf(ltot / (float) a.lat.width + a.eps);
            reinterpret_cast<float4*>(a.lat.out + (size_t) r * a.lat.width)[tid] =
                make_float4(lv.x * il * lg.x, lv.y * il * lg.y, lv.z * il * lg.z, lv.w * il * lg.w);
        }
    }
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4 y = make_float4(ov[j].x * inv[j] * nrm[j].x, ov[j].y * inv[j] * nrm[j].y,
                                     ov[j].z * inv[j] * nrm[j].z, ov[j].w * inv[j] * nrm[j].w);
        reinterpret_cast<float4*>(rd.out + (size_t) r * W)[tid] = y;
        if (rd.out_q) q8_1_put4(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W >> 5), tid);
    }
}

}  // namespace

int tp_dec_ar_wire_mode(int set, bool p2p);   // tp_ops.cu

bool tp_d3_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_M5_TP_NO_D3");
        return !(e && e[0] == '1');
    }();
    return on;
}

bool tp_ar_d3_push_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_M5_TP_D3");
        return tp_d3_enabled() && e && e[0] == '1';
    }();
    return on;
}

namespace {
// The exchange's shape fits D3 (tp_ar_d3_ok without the switch).
bool tp_ar_d3_fits(int rows, int width, const StreamRead* reads, int n_reads, const basalt::kernels::TpSync& sync) {
    constexpr int kMaxRows = 16;   // the producers' columns (basalt::kernels::kMxEpiMaxCols, the mmvf push's 16 tokens)
    if (rows < 1 || rows > kMaxRows || width <= 0 || width % 128 != 0 || width > 4096 ||
        n_reads < 0 || n_reads > 2 || (n_reads > 0 && !reads))
        return false;
    if (!sync.valid() || sync.link != basalt::kernels::TpLink::P2P || !sync.my_recv_f32 || !sync.peer_recv_f32 ||
        !sync.arrive_cnt || (int64_t) rows * width > sync.max_f32_elems || tp_dec_ar_wire_mode(-2, true) != kWireBF16)
        return false;
    for (int j = 0; j < n_reads; ++j)
        if (reads[j].out == nullptr || reads[j].out_bf16 != nullptr) return false;
    return true;
}
}  // namespace

bool tp_ar_d3_ok(int rows, int width, const StreamRead* reads, int n_reads, const basalt::kernels::TpSync& sync) {
    return tp_ar_d3_push_on() && tp_ar_d3_fits(rows, width, reads, n_reads, sync);
}

void tp_ar_stream_step_consume(float* streams, const uint16_t* update_bf16, const float* write, const float* retain,
                               float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width,
                               const basalt::kernels::TpSync& sync, void* stream, const void* pf_ptr, size_t pf_bytes) {
    if (!update_bf16 || !write || !retain || !tp_ar_d3_fits(rows, width, reads, n_reads, sync))
        throw std::runtime_error("mistral5 tp_ar_stream_step_consume: bad arguments or not a D3 exchange");
    bool al = ((uintptr_t) streams & 15u) == 0 && ((uintptr_t) update_bf16 & 7u) == 0;
    for (int j = 0; j < n_reads; ++j) al = al && ((uintptr_t) reads[j].out & 15u) == 0 && ((uintptr_t) reads[j].norm & 15u) == 0;
    if (!al) throw std::runtime_error("mistral5 tp_ar_stream_step_consume: alignment");
    TpStepArgs a{streams, reinterpret_cast<const float*>(update_bf16), nullptr, write, retain, max_forget, eps, width,
                 n_reads, {}, pf_ptr, pf_bytes, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    const SyncArgs sa = sync_args(sync);
    const dim3 g((unsigned) rows), b((unsigned) (width >> 2));
    const cudaStream_t cs = (cudaStream_t) stream;
    if (rows > 1) basalt::kernels::launch_pdl(tp_ar_stream_step_kernel<kWireBF16, true, true, false, false, true>, g, b, 0, cs, a, sa);
    else basalt::kernels::launch_pdl(tp_ar_stream_step_kernel<kWireBF16, false, true, false, false, true>, g, b, 0, cs, a, sa);
    check("tp_ar_stream_step_consume");
}

}  // namespace basalt::models::mistral5
