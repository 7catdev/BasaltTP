// src/models/qwen4exp/kernels/tp_qwen4.cu - Qwen4-specific 2-GPU TP kernels (fused MoE combine+AR, int8 head row
// gather, DFlash2 top-k push/merge). Generic TP=2 sync, all-reduce, and LM-head kernels live in src/kernels/cuda/.
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

// Multi-block fused MoE combine + PUSH FP32 All-Reduce for decode (<= 4 float4/thread in registers).
template <int kThreads, bool kP2P>
__global__ void __launch_bounds__(kThreads)
tp_moe_combine_allreduce_f32_multi_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                          const float* __restrict__ shared, float* __restrict__ out,
                                          float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                                          int n_embd_v, int k, int n_tok, int stride, int rank,
                                          uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                                          uint32_t* arrive_cnt, uint64_t* local_ready,
                                          const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ float s_w[256];
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    const int nw = n_tok * k;
    const bool use_sw = nw <= 256;
    if (use_sw && tid < nw) s_w[tid] = weights[tid];
    __syncthreads();

    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    const int n_vec = n_tok * n_embd_v;
    const float4* parts_v = reinterpret_cast<const float4*>(parts);
    const float4* shared_v = reinterpret_cast<const float4*>(shared);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[4];
    int r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const int tk = i / n_embd_v;
        const int col_v = i - tk * n_embd_v;
        const float4* p_row = parts_v + (size_t) tk * (size_t) k * (size_t) n_embd_v + col_v;
        const float* w_row = use_sw ? (s_w + tk * k) : (weights + tk * k);
        const float w0 = w_row[0];
        const float4 p0 = p_row[0];
        float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
        for (int e = 1; e < k; ++e) {
            const float we = w_row[e];
            const float4 pe = p_row[(size_t) e * (size_t) n_embd_v];
            sum.x += pe.x * we;
            sum.y += pe.y * we;
            sum.z += pe.z * we;
            sum.w += pe.w * we;
        }
        if (shared_v != nullptr) {
            const float4 sh = shared_v[i];
            sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
        }
        reg[r_idx++] = sum;
        st_wt_v4_f32(peer_v + i, sum);
    }

    __syncthreads();
    pdl_launch_dependents();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(arrive_cnt, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
        }
        if constexpr (kP2P) {
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
        } else if (arrived == (uint32_t) gridDim.x) {
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
            (void) ld_acquire_sys_u64(my_sig);
        }
    }
    __syncthreads();

    r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 a = reg[r_idx++];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 res;
        if (rank == 0) {
            res.x = a.x + b.x; res.y = a.y + b.y; res.z = a.z + b.z; res.w = a.w + b.w;
        } else {
            res.x = b.x + a.x; res.y = b.y + a.y; res.z = b.z + a.z; res.w = b.w + a.w;
        }
        out_v[i] = res;
    }
}

__global__ void __launch_bounds__(256)
tp_gather_i8_rows_kernel(const uint8_t* __restrict__ src_planes, const float* __restrict__ src_scales,
                         const int32_t* __restrict__ row_ids, int n_rows, int hidden_vec,
                         uint8_t* __restrict__ dst_planes, float* __restrict__ dst_scales) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = row_ids[r];
    if (threadIdx.x == 0) dst_scales[r] = src_r >= 0 ? src_scales[src_r] : 0.0f;
    const uint4* src = reinterpret_cast<const uint4*>(
        src_planes + (size_t) (src_r >= 0 ? src_r : 0) * ((size_t) hidden_vec << 4));
    uint4* dst = reinterpret_cast<uint4*>(dst_planes + (size_t) r * ((size_t) hidden_vec << 4));
    for (int i = (int) threadIdx.x; i < hidden_vec; i += 256) {
        const uint4 v = src_r >= 0 ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        st_wt_v4_u32(dst + i, v);
    }
}

__device__ __forceinline__ int df2_row_of(int c, int block, int per) {
    return (c / per) * block + (block - per) + (c % per);
}

__global__ void __launch_bounds__(256)
tp_dflash2_push_lp_kernel(const float* __restrict__ local_lp, const int32_t* __restrict__ row_ids,
                          float* __restrict__ peer_lp, int columns, int block, int per, int stride, int top_k,
                          uint64_t* head_epoch, uint64_t* peer_head_sig) {
    const int tid = (int) threadIdx.x;
    const int total = columns * top_k;
    for (int i = tid; i < total; i += 256) {
        const int c = i / top_k;
        const int j = i - c * top_k;
        const int r = df2_row_of(c, block, per);
        const int off = r * stride + 2 + 2 * j;
        const int32_t local_id = __float_as_int(local_lp[off]);
        const float sc = local_lp[off + 1];
        const int32_t gid = local_id >= 0 ? row_ids[local_id] : -1;
        const uint64_t pair = (uint64_t) (uint32_t) gid | ((uint64_t) __float_as_uint(sc) << 32);
        st_wt_u64(reinterpret_cast<uint64_t*>(peer_lp + off), pair);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        st_release_sys_u64(peer_head_sig, ep);
    }
}

__global__ void __launch_bounds__(256)
tp_dflash2_merge_lp_kernel(float* __restrict__ lp, const float* __restrict__ r1_lp,
                           int columns, int block, int per, int stride, int top_k,
                           uint64_t* head_epoch, const uint64_t* head_sig,
                           const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();
    for (int c = tid; c < columns; c += 256) {
        const int r = df2_row_of(c, block, per);
        float* a = lp + (size_t) r * stride + 2;
        const uint64_t* b = reinterpret_cast<const uint64_t*>(r1_lp + (size_t) r * stride + 2);
        int32_t aid[16], bid[16], oid[16];
        float asc[16], bsc[16], osc[16];
        for (int j = 0; j < top_k; ++j) {
            aid[j] = __float_as_int(a[2 * j]);
            asc[j] = a[2 * j + 1];
            const uint64_t p = ld_cg_u64(b + j);
            bid[j] = (int32_t) (uint32_t) p;
            bsc[j] = __uint_as_float((uint32_t) (p >> 32));
        }
        int ia = 0, ib = 0;
        for (int j = 0; j < top_k; ++j) {
            const bool va = ia < top_k && aid[ia] >= 0;
            const bool vb = ib < top_k && bid[ib] >= 0;
            bool take_a = true;
            if (!va && !vb) {
                oid[j] = -1; osc[j] = 0.0f;
                continue;
            } else if (!va) {
                take_a = false;
            } else if (!vb) {
                take_a = true;
            } else {
                take_a = (asc[ia] > bsc[ib]) || (asc[ia] == bsc[ib] && aid[ia] < bid[ib]);
            }
            if (take_a) { oid[j] = aid[ia]; osc[j] = asc[ia]; ++ia; }
            else        { oid[j] = bid[ib]; osc[j] = bsc[ib]; ++ib; }
        }
        for (int j = 0; j < top_k; ++j) {
            a[2 * j] = __int_as_float(oid[j]);
            a[2 * j + 1] = osc[j];
        }
    }
}

}  // namespace

void tp_moe_combine_allreduce_f32(const float* parts, const float* weights, const float* shared, float* out,
                                  int64_t n_embd, int64_t k, int n_tok, const TpSync& sync, void* stream) {
    if (n_tok < 1 || n_embd <= 0 || k < 1 || k > 15) return;
    const int64_t n_elems64 = (int64_t) n_tok * n_embd;
    const bool aligned = (n_embd & 3) == 0 &&
                         (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) out) & 15u) == 0u;
    if (!aligned || n_elems64 > (int64_t) sync.max_f32_elems || n_elems64 > 65536 || sync.my_recv_f32 == nullptr) {
        native_moe_combine_multi(parts, weights, shared, out, n_embd, k, n_tok, stream);
        tp_allreduce_f32(out, out, (int) n_elems64, sync, stream);
        return;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int n_embd_v = (int) (n_embd >> 2);
    const int n_vec = n_tok * n_embd_v;
    const int blocks = std::max(1, std::min(32, (n_vec + 127) / 128));
    if (sync.link == TpLink::P2P) {
        launch_pdl(tp_moe_combine_allreduce_f32_multi_kernel<128, true>, dim3(blocks), dim3(128), 0, cs,
                   parts, weights, shared, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_embd_v, (int) k, n_tok, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig,
                   sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    } else {
        launch_pdl(tp_moe_combine_allreduce_f32_multi_kernel<128, false>, dim3(blocks), dim3(128), 0, cs,
                   parts, weights, shared, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_embd_v, (int) k, n_tok, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig,
                   sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream) {
    if (n_rows <= 0 || hidden <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_gather_i8_rows_kernel<<<(unsigned) n_rows, 256, 0, cs>>>(
        src_planes, src_scales, row_ids, n_rows, hidden >> 4, dst_planes, dst_scales);
}

void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_push_lp_kernel<<<1, 256, 0, cs>>>(
        local_lp, row_ids, peer_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.peer_head_sig);
}

void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_merge_lp_kernel<<<1, 256, 0, cs>>>(
        lp, r1_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
}

}  // namespace basalt::kernels
