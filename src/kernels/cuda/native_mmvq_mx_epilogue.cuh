// src/kernels/cuda/native_mmvq_mx_epilogue.cuh - GEMV epilogues that fold the next step into the product: the clamped
// ReLU^2 + Q8_1 codes of an up projection (native_mxfp8_mmvq_relu2_q8_1), and the producer half of a TP=2 decode
// all-reduce over the BF16 wire (native_mxfp8_mmvq_tp_push, bf16_gemv_fp32_mmvf_add_tp_push).
//
// The TP push (the "D3" producer): a GEMV whose output row t (n_out values) is one rank's partial of a residual update
// writes it, rounded to BF16 (round to nearest even), both to the local y_bf16[t * n_out + j] and straight into the
// peer's all-reduce inbox (TpSync::peer_recv_f32) at slot (ep & (kSlots - 1)), byte (t * n_out + j) * 2 of the slot:
// the BF16 wire of the decode stream step. ep is *my_epoch + 1; each block fences its writes system-wide and the last
// block to arrive (arrive_cnt) resets the counter, advances *my_epoch to ep and releases ep into the peer's signal: the
// signal half of the multi-block exchange of tp_allreduce.cu, with the pushes done from the GEMV's registers. The
// consumer (after its pdl_wait, so after this grid) reads ep back from *my_epoch, waits for its own signal to reach ep
// and sums its local BF16 row and the peer's, rank 0's first. One epoch per exchange, 4-slot ring as before, so a
// captured graph replays without host updates.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::mx_epi {

/// The push's view of a TpSync (device addresses only).
struct TpPushArgs {
    char* peer_recv;        ///< the peer's inbox: kSlots slots of slot_bytes
    size_t slot_bytes;
    uint64_t* my_epoch;
    uint64_t* peer_sig;
    uint32_t* arrive_cnt;
};

inline TpPushArgs tp_push_args(const TpSync& s) {
    return TpPushArgs{reinterpret_cast<char*>(s.peer_recv_f32), (size_t) s.max_f32_elems * 4, s.my_epoch, s.peer_sig,
                      s.arrive_cnt};
}

/// Whether `sync` takes a push of rows x n_out BF16 values: a P2P pair whose slot holds them.
inline bool tp_push_fits(const TpSync& s, int rows, int n_out) {
    return s.valid() && s.link == TpLink::P2P && s.peer_recv_f32 != nullptr && s.arrive_cnt != nullptr &&
           (int64_t) rows * n_out * 2 <= (int64_t) s.max_f32_elems * 4;
}

#if defined(__CUDACC__)
/// The exchange's epoch (call after pdl_wait: the kernel before may have advanced it).
__device__ __forceinline__ uint64_t tp_push_epoch(const TpPushArgs& p) {
    return *reinterpret_cast<const volatile uint64_t*>(p.my_epoch) + 1;
}

__device__ __forceinline__ char* tp_push_slot(const TpPushArgs& p, uint64_t ep) {
    return p.peer_recv + (size_t) (ep & (uint64_t) (TpSync::kSlots - 1)) * p.slot_bytes;
}

/// Four values as the BF16 wire packs them: __float2bfloat16_rn each, the first in the low half of the first word.
__device__ __forceinline__ uint2 wire_bf16_pack4(float a, float b, float c, float d) {
    const uint32_t x = __bfloat16_as_ushort(__float2bfloat16_rn(a)), y = __bfloat16_as_ushort(__float2bfloat16_rn(b));
    const uint32_t z = __bfloat16_as_ushort(__float2bfloat16_rn(c)), w = __bfloat16_as_ushort(__float2bfloat16_rn(d));
    return make_uint2(x | y << 16, z | w << 16);
}

/// Values [off, off + 4) of the row set, to the local copy and the peer's slot.
__device__ __forceinline__ void tp_push_store(uint16_t* y_bf16, char* peer_slot, size_t off, uint2 v) {
    *reinterpret_cast<uint2*>(y_bf16 + off) = v;
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" ::"l"(peer_slot + off * 2), "r"(v.x), "r"(v.y) : "memory");
}

/// Thread 0 of each block, after a __syncthreads that follows the block's pushes: the last block publishes ep.
__device__ __forceinline__ void tp_push_arrive(const TpPushArgs& p, uint64_t ep, uint32_t total_blocks) {
    __threadfence_system();
    const uint32_t arrived = atomicAdd(p.arrive_cnt, 1u) + 1u;
    if (arrived == total_blocks) {
        *p.arrive_cnt = 0u;
        *p.my_epoch = ep;
        tp_detail::st_release_sys_u64(p.peer_sig, ep);
    }
}

/// a + b, IEEE round to nearest without flushing subnormals (the same bits in a --use_fast_math translation unit).
__device__ __forceinline__ float add_rn_noftz(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

/// The clamped ReLU^2 of x (cap * tanh(x / cap) above 0, squared; 0 at or below 0 and for NaN), quantized into the q8_1
/// block `blk` (36 bytes: half2 (d, sum) then 32 codes) from a warp, lane l holding value l: native_quantize_q8_1's
/// block arithmetic (amax and sum over the warp's xor tree, q8_1_finite scale) on the activation's exact IEEE bits.
__device__ __forceinline__ void relu2_q8_1_warp(float xi, float cap, uint8_t* blk, int lane) {
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    float amax = fabsf(r), sum = r;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    blk[4 + lane] = (uint8_t) q8_1_quant(r, d, amax);
    if (lane == 0) *reinterpret_cast<half2*>(blk) = q8_1_ds(d, sum);
}
#endif

}  // namespace basalt::kernels::mx_epi
