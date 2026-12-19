// src/kernels/cuda/tp_allreduce_fp8.cu - block-scaled FP8 E4M3 sliced 2-GPU P2P all-reduce for prefill.
//
// Each 32-element block along a row encodes as 32 E4M3 codes (32 B) + 1 UE8M0 power-of-two scale (1 B), cutting
// P2P traffic by 1.94x relative to BF16 (1.03125 vs 2 B/elem) while reusing the existing TpSync sliced receive
// buffers with zero extra VRAM.
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

struct Fp8SliceLayout {
    size_t off;         // byte offset of this slice's codes from buffer half base (16B aligned)
    size_t scale_off;   // byte offset of this slice's scales from slice's codes (16B aligned)
    size_t bytes;       // total contiguous bytes for this half-slice (16B aligned)
};

void slice_bounds(int rows, int slices, int s, int& r0, int& nr) noexcept {
    r0 = (int) ((int64_t) rows * s / slices);
    nr = (int) ((int64_t) rows * (s + 1) / slices) - r0;
}

int fp8_slice_count(int rows, int row_elems) noexcept {
    int slices = tp_sliced_count(rows);
    if (row_elems <= 1024) slices = std::min(slices, 2);
    return slices;
}

Fp8SliceLayout fp8_slice_layout(int rows, int row_elems, int slices, int s) noexcept {
    const size_t h = (size_t) (row_elems / 2);
    size_t cur = 0;
    Fp8SliceLayout out{};
    for (int i = 0; i <= s; ++i) {
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, i, r0, nr);
        const size_t half_elems = (size_t) nr * h;
        const size_t scale_off = (half_elems + 15u) & ~(size_t) 15u;
        const size_t scale_bytes = half_elems >> 5;
        const size_t half_bytes = scale_off + ((scale_bytes + 15u) & ~(size_t) 15u);
        out = {cur, scale_off, half_bytes};
        cur += half_bytes;
    }
    return out;
}

size_t fp8_total_bytes(int rows, int row_elems, int slices) noexcept {
    const Fp8SliceLayout last = fp8_slice_layout(rows, row_elems, slices, slices - 1);
    return last.off + last.bytes;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t sb) {
    uint32_t bits = (uint32_t) sb << 23;
    bits = (sb == 0u) ? 0x00400000u : bits;
    bits = (sb == 255u) ? 0u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void encode_ue8m0(float amax, uint8_t& sb, float& inv) {
    if (amax == 0.0f) {
        sb = 0u;
        inv = 0.0f;
        return;
    }
    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    if (e < -127) e = -127;
    if (e > 127) e = 127;
    sb = (uint8_t) (e + 127);
    inv = (sb == 0u)   ? __uint_as_float(0x7F000000u)
        : (sb == 254u) ? __uint_as_float(0x00400000u)
                       : __uint_as_float((uint32_t) (254 - sb) << 23);
}

__device__ __forceinline__ uint32_t f32x4_to_fp8x4(float4 v, float inv) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

__device__ __forceinline__ float4 fp8x4_to_f32x4(uint32_t packed, float scale) {
    const __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0r));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1r));
    return make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
}

// Each warp of 32 lanes covers 4 independent 32-element blocks (8 lanes per block, 1 float4 per lane).
// h is guaranteed to be a multiple of 32, so hv = h >> 2 is a multiple of 8; looping to hv_pad (multiple of 32)
// keeps all 32 lanes active for __shfl_xor_sync(0xffffffffu, ...).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_pack_fp8_half_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                        uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                        int nr, int row_elems, int c0, int h) {
    const int hv = h >> 2;
    const int hv_pad = (hv + 31) & ~31;
    const int hs = h >> 5;
    const int part = threadIdx.x & 7;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t src_off = (int64_t) row * row_elems + c0;
        uint32_t* dst_c = reinterpret_cast<uint32_t*>(out_codes + (size_t) row * h);
        uint8_t* dst_s = out_scales + (size_t) row * hs;
        for (int vi = (int) threadIdx.x; vi < hv_pad; vi += kThreads) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float amax = 0.f;
            if (vi < hv) {
                const int col = vi << 2;
                a = *reinterpret_cast<const float4*>(in_local + src_off + col);
                if (in_local2) {
                    const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + src_off + col);
                    a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
                }
                amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            }
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            uint8_t sb = 0u;
            float inv = 0.f;
            encode_ue8m0(amax, sb, inv);
            if (vi < hv) {
                dst_c[vi] = f32x4_to_fp8x4(a, inv);
                if (part == 0) dst_s[vi >> 3] = sb;
            }
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_fp8_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                         const uint8_t* __restrict__ recv_codes, const uint8_t* __restrict__ recv_scales,
                         uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                         int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    const int hv_pad = (hv + 31) & ~31;
    const int hs = h >> 5;
    const int part = threadIdx.x & 7;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const uint32_t* rc = reinterpret_cast<const uint32_t*>(recv_codes + (size_t) row * h);
        const uint8_t* rs = recv_scales + (size_t) row * hs;
        uint32_t* dst_c = reinterpret_cast<uint32_t*>(out_codes + (size_t) row * h);
        uint8_t* dst_s = out_scales + (size_t) row * hs;
        for (int vi = (int) threadIdx.x; vi < hv_pad; vi += kThreads) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float amax = 0.f;
            if (vi < hv) {
                const int col = vi << 2;
                float4 a = *reinterpret_cast<const float4*>(in_local + row_off + col);
                if (in_local2) {
                    const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + row_off + col);
                    a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
                }
                const float4 b = fp8x4_to_f32x4(rc[vi], ue8m0_to_f32(rs[vi >> 3]));
                const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
                sum = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
                amax = fmaxf(fmaxf(fabsf(sum.x), fabsf(sum.y)), fmaxf(fabsf(sum.z), fabsf(sum.w)));
            }
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            uint8_t sb = 0u;
            float inv = 0.f;
            encode_ue8m0(amax, sb, inv);
            if (vi < hv) {
                dst_c[vi] = f32x4_to_fp8x4(sum, inv);
                if (part == 0) dst_s[vi >> 3] = sb;
            }
        }
    }
}

}  // namespace

bool tp_sliced_fp8_fits(const TpSync& sync, int rows, int row_elems) noexcept {
    if (sync.link != TpLink::P2P || sync.sl_copy == nullptr || sync.dma_bar == nullptr ||
        sync.my_recv_sl == nullptr || sync.peer_recv_sl == nullptr ||
        sync.my_recv_ag_f32 == nullptr || sync.peer_recv_ag_f32 == nullptr ||
        sync.peer_dev < 0 || rows <= 0 || row_elems <= 0 || (row_elems % 64) != 0 ||
        (sync.sl_elems & 15) != 0 || (int64_t) rows * row_elems > sync.sl_elems) {
        return false;
    }
    const int slices = fp8_slice_count(rows, row_elems);
    return fp8_total_bytes(rows, row_elems, slices) <= (size_t) sync.sl_elems;
}

void tp_sliced_fp8_rows(const TpSlicedFp8& p, int s, int& r0, int& nr) noexcept {
    slice_bounds(p.rows, p.slices, s, r0, nr);
}

TpSlicedFp8 tp_sliced_begin_fp8(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                const std::function<void(int r0, int nr)>& produce, const float* in_local2) {
    if (!tp_sliced_fp8_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_fp8: %d rows of %d unsupported", rows, row_elems);
        std::exit(1);
    }
    // my_recv_sl / my_recv_ag_f32 each hold sl_elems/2 floats = 2 * sl_elems bytes; split evenly into recv + send.
    const size_t half_cap_bytes = (size_t) sync.sl_elems;
    uint8_t* const my_recv_sl = reinterpret_cast<uint8_t*>(sync.my_recv_sl);
    uint8_t* const my_send_sl = my_recv_sl + half_cap_bytes;
    uint8_t* const peer_recv_sl = reinterpret_cast<uint8_t*>(sync.peer_recv_sl);
    uint8_t* const my_recv_ag = reinterpret_cast<uint8_t*>(sync.my_recv_ag_f32);
    uint8_t* const my_send_ag = my_recv_ag + half_cap_bytes;
    uint8_t* const peer_recv_ag = reinterpret_cast<uint8_t*>(sync.peer_recv_ag_f32);

    const int slices = fp8_slice_count(rows, row_elems);
    TpSlicedFp8 p{in_local, in_local2, my_send_ag, my_recv_ag, rows, row_elems, slices, sync.rank, false};
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    const uint64_t ep = ++sync.sl_epoch;
    const int h = row_elems / 2;
    const int my_c0 = sync.rank * h;
    const int peer_c0 = (1 - sync.rank) * h;

    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, s, r0, nr);
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        if (produce) produce(r0, nr);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        uint8_t* dst_c = my_send_sl + lay.off;
        uint8_t* dst_s = dst_c + lay.scale_off;
        tp_pack_fp8_half_kernel<256><<<blocks, 256, 0, cs>>>(
            in_local + (size_t) r0 * row_elems, in2_s, dst_c, dst_s, nr, row_elems, peer_c0, h);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!detail::tp_dma_rendezvous(sync, 0, ep)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);

    auto push_rs = [&](int s) -> bool {
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_sl + lay.off, my_send_sl + lay.off, lay.bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        return detail::tp_dma_rendezvous(sync, 1, post_ep);
    };
    if (!push_rs(0)) return p;
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices && !push_rs(s + 1)) return p;
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, s, r0, nr);
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        const uint8_t* rc = my_recv_sl + lay.off;
        const uint8_t* rs = rc + lay.scale_off;
        uint8_t* oc = my_send_ag + lay.off;
        uint8_t* os = oc + lay.scale_off;
        tp_sliced_sum_fp8_kernel<256><<<blocks, 256, 0, ss>>>(
            in_local + (size_t) r0 * row_elems, in2_s, rc, rs, oc, os, nr, row_elems, my_c0, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_ag + lay.off, my_send_ag + lay.off, lay.bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[s]), cp);
    }
    if (!detail::tp_dma_rendezvous(sync, 2, ep)) return p;
    p.live = true;
    return p;
}

void tp_sliced_slice_fp8(const TpSlicedFp8& p, int s, const TpSync& sync, void* stream,
                         const uint8_t*& lo_codes, const uint8_t*& lo_scales,
                         const uint8_t*& hi_codes, const uint8_t*& hi_scales) {
    const Fp8SliceLayout lay = fp8_slice_layout(p.rows, p.row_elems, p.slices, s);
    if (p.live) {
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
    }
    const uint8_t* lo_base = (p.rank == 0 ? p.my_ag : p.peer_ag) + lay.off;
    const uint8_t* hi_base = (p.rank == 0 ? p.peer_ag : p.my_ag) + lay.off;
    lo_codes = lo_base;
    lo_scales = lo_base + lay.scale_off;
    hi_codes = hi_base;
    hi_scales = hi_base + lay.scale_off;
}

void tp_sliced_end_fp8(const TpSlicedFp8& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

}  // namespace basalt::kernels
