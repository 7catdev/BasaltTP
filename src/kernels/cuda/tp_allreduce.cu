// src/kernels/cuda/tp_allreduce.cu - model-agnostic 2-GPU All-Reduce and sync pair over P2P or host memory
// (see include/basalt/kernels/tp_allreduce.hpp).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

// Single-block PUSH FP32 All-Reduce (keeps up to 8 float4 per thread in registers for small decode payloads).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_1blk_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                             float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                             int n_elems, int stride, int rank,
                             uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                             const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    pdl_wait();
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[8];
    int r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 v = in_v[i];
        if (r_idx < 8) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }

    __syncthreads();
    pdl_launch_dependents();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();

    r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 a = (r_idx < 8) ? reg[r_idx++] : in_v[i];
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

// One-warp PUSH FP32 all-max of up to 64 floats in place (both ranks take fmaxf(rank 0's, rank 1's) in that order).
__global__ void __launch_bounds__(32)
tp_allmax_f32_kernel(float* __restrict__ buf, float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                     int n_elems, int stride, int rank, uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                     const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    const int tid = threadIdx.x;
    uint64_t ep = 0;
    if (tid == 0) {
        ep = *my_epoch + 1;
        *my_epoch = ep;
    }
    ep = __shfl_sync(0xffffffffu, ep, 0);
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
    float* peer = peer_recv_base + (size_t) slot * (size_t) stride;
    const float* mine = my_recv_base + (size_t) slot * (size_t) stride;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 32 * j;
        v[j] = i < n_elems ? buf[i] : 0.0f;
        if (i < n_elems) __stwt(peer + i, v[j]);
    }
    __syncwarp();
    pdl_launch_dependents();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 32 * j;
        if (i >= n_elems) continue;
        const float o = __ldcg(mine + i);
        buf[i] = rank == 0 ? fmaxf(v[j], o) : fmaxf(o, v[j]);
    }
}

// Multi-block PUSH FP32 All-Reduce for larger payloads.
template <int kThreads, bool kP2P>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_multi_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                              float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                              int n_elems, int stride, int rank,
                              uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                              uint32_t* arrive_cnt, uint64_t* local_ready,
                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[4];
    int r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 v = in_v[i];
        if (r_idx < 4) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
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
        const float4 a = (r_idx < 4) ? reg[r_idx++] : in_v[i];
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

struct TpDmaBarrier {
    struct alignas(64) Rank {
        std::atomic<uint64_t> sent{0};
        std::atomic<uint64_t> posted{0};
        std::atomic<uint64_t> summed{0};
    } r[2];
};

bool rendezvous(TpDmaBarrier& bar, std::atomic<uint64_t> TpDmaBarrier::Rank::*field, int rank, uint64_t ep,
                const uint32_t* h_abort) {
    (bar.r[rank].*field).store(ep, std::memory_order_release);
    while ((bar.r[1 - rank].*field).load(std::memory_order_acquire) < ep) {
        if (h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(h_abort) != 0u) return false;
        std::this_thread::yield();
    }
    return true;
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_kernel(const float* __restrict__ in_local, const float* __restrict__ recv,
                     uint16_t* __restrict__ out16, int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t recv_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            const int64_t at = row_off + col;
            const float4 a = *reinterpret_cast<const float4*>(in_local + at);
            const float4 b = ld_cg_v4_f32(reinterpret_cast<const float4*>(recv + recv_off + col));
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
            const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
            *reinterpret_cast<uint2*>(out16 + at) = v;
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_f32_kernel(const float* __restrict__ in_local, const float* __restrict__ recv,
                         float* __restrict__ out32, int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t recv_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            const int64_t at = row_off + col;
            const float4 a = *reinterpret_cast<const float4*>(in_local + at);
            const float4 b = ld_cg_v4_f32(reinterpret_cast<const float4*>(recv + recv_off + col));
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            *reinterpret_cast<float4*>(out32 + at) = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_pack_bf16_half_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                         uint16_t* __restrict__ out16, int nr, int row_elems, int c0, int h) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t src_off = (int64_t) row * row_elems + c0;
        const int64_t dst_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            float4 a = *reinterpret_cast<const float4*>(in_local + src_off + col);
            if (in_local2) {
                const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + src_off + col);
                a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
            }
            const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(a.z, a.w);
            *reinterpret_cast<uint2*>(out16 + dst_off + col) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_bf16_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                          const uint16_t* __restrict__ recv16, uint16_t* __restrict__ out16,
                          int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t half_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            float4 a = *reinterpret_cast<const float4*>(in_local + row_off + col);
            if (in_local2) {
                const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + row_off + col);
                a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
            }
            const uint2 rb = *reinterpret_cast<const uint2*>(recv16 + half_off + col);
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.y));
            const float4 b = make_float4(b0.x, b0.y, b1.x, b1.y);
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
            *reinterpret_cast<uint2*>(out16 + half_off + col) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    }
}

template <typename OutT>
bool sliced_begin_impl(const float* in_local, OutT* out, OutT* my_recv_ag, OutT* peer_recv_ag,
                       int rows, int row_elems, int slices, const TpSync& sync, void* stream,
                       const std::function<void(int r0, int nr)>& produce) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    const uint64_t ep = ++sync.sl_epoch;
    auto slice_bounds = [&](int s, int& r0, int& nr) {
        r0 = (int) ((int64_t) rows * s / slices);
        nr = (int) ((int64_t) rows * (s + 1) / slices) - r0;
    };
    for (int s = 0; s < slices; ++s) {
        if (produce) {
            int r0 = 0, nr = 0;
            slice_bounds(s, r0, nr);
            produce(r0, nr);
        }
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::sent, sync.rank, ep, sync.h_abort)) return false;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    const int h = row_elems / 2;
    const size_t my_c0 = (size_t) sync.rank * (size_t) h;
    const size_t peer_c0 = (size_t) (1 - sync.rank) * (size_t) h;
    auto enqueue_push = [&](int sl) {
        int r0 = 0, nr = 0;
        slice_bounds(sl, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[sl]), 0);
        cudaMemcpy2DAsync(peer_recv_ag + half_off, (size_t) h * sizeof(OutT), out + off + my_c0,
                          (size_t) row_elems * sizeof(OutT), (size_t) h * sizeof(OutT), (size_t) nr,
                          cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[sl]), cp);
    };
    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        const size_t src_off = off + peer_c0;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpy2DAsync(sync.peer_recv_sl + half_off, (size_t) h * sizeof(float), in_local + src_off,
                          (size_t) row_elems * sizeof(float), (size_t) h * sizeof(float), (size_t) nr,
                          cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        if (s > 0) enqueue_push(s - 1);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        if (!rendezvous(*bar, &TpDmaBarrier::Rank::posted, sync.rank, post_ep, sync.h_abort)) return false;
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* recv = sync.my_recv_sl + half_off;
        if (sync.sl_stage != nullptr) {
            float* const st = sync.sl_stage + half_off;
            cudaMemcpyAsync(st, recv, (size_t) nr * (size_t) h * sizeof(float), cudaMemcpyDefault, ss);
            recv = st;
        }
        if constexpr (std::is_same_v<OutT, uint16_t>) {
            tp_sliced_sum_kernel<256><<<blocks, 256, 0, ss>>>(in_local + off, recv, out + off,
                                                              nr, row_elems, sync.rank * h, h, sync.rank);
        } else {
            tp_sliced_sum_f32_kernel<256><<<blocks, 256, 0, ss>>>(in_local + off, recv, out + off,
                                                                  nr, row_elems, sync.rank * h, h, sync.rank);
        }
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
    }
    enqueue_push(slices - 1);
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::summed, sync.rank, ep, sync.h_abort)) return false;
    cudaStream_t as = static_cast<cudaStream_t>(sync.sl_ag);
    cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(s, r0, nr);
        const size_t pc = (size_t) r0 * (size_t) row_elems + peer_c0;
        const size_t half_off = (size_t) r0 * (size_t) h;
        cudaStreamWaitEvent(as, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
        cudaMemcpy2DAsync(out + pc, (size_t) row_elems * sizeof(OutT), my_recv_ag + half_off,
                          (size_t) h * sizeof(OutT), (size_t) h * sizeof(OutT), (size_t) nr,
                          cudaMemcpyDefault, as);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), as);
    }
    return true;
}

}  // namespace

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err) {
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, dev0, dev1) != cudaSuccess) c01 = 0;
    if (cudaDeviceCanAccessPeer(&c10, dev1, dev0) != cudaSuccess) c10 = 0;
    (void) cudaGetLastError();
    const bool p2p = c01 && c10;
    if (force == "host") {
        link = TpLink::Host;
    } else if (force == "p2p") {
        if (!p2p) {
            err = "--diag-tensor-link p2p: CUDA reports no peer access both ways between GPU " + std::to_string(dev0) +
                  " and GPU " + std::to_string(dev1) + " (" + std::to_string(c01) + "/" + std::to_string(c10) + ")";
            return false;
        }
        link = TpLink::P2P;
    } else {
        link = p2p ? TpLink::P2P : TpLink::Host;
    }
    return true;
}

const char* tp_link_name(TpLink link) { return link == TpLink::P2P ? "P2P" : "host memory"; }

bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err, bool sliced_f32) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    if (dev0 < 0 || dev1 < 0) {
        err = "tp_sync_alloc: requires two CUDA devices";
        return false;
    }
    const bool host = link == TpLink::Host;
    const bool prompt = sliced_elems > 0;
    const bool head = !prompt && max_f32_elems >= 65536;
    auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t f32_bytes = max_f32_elems > 0 ? up((size_t) TpSync::kSlots * (size_t) max_f32_elems * sizeof(float)) : 0;
    const size_t sl_half_elems = prompt ? (size_t) (sliced_elems / 2) : 0;
    const size_t sl_bytes = prompt ? up(sl_half_elems * sizeof(float)) : 0;
    const size_t ag_bytes = prompt && !sliced_f32 ? up(sl_half_elems * sizeof(uint16_t)) : 0;
    const size_t ag_f32_bytes = prompt && sliced_f32 ? up(sl_half_elems * sizeof(float)) : 0;
    const size_t topk_bytes = head ? up((size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                                        sizeof(uint64_t)) : 0;
    const size_t words = 6 * 256;
    const size_t total = words + (host ? 2 * f32_bytes + topk_bytes + 2 * sl_bytes + 2 * ag_bytes + 2 * ag_f32_bytes : 0);
    uint8_t* h = nullptr;
    {
        const basalt::core::OnDevice on(dev0);
        if (cudaHostAlloc((void**) &h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_alloc: cannot pin " + std::to_string(total >> 20) + " MiB of host memory for the link";
            return false;
        }
    }
    std::memset(h, 0, total);
    uint8_t* const f32_h[2] = {h + words, h + words + f32_bytes};
    uint8_t* const topk_h = h + words + 2 * f32_bytes;
    uint8_t* const sl_h[2] = {topk_h + topk_bytes, topk_h + topk_bytes + sl_bytes};
    uint8_t* const ag_h[2] = {sl_h[1] + sl_bytes, sl_h[1] + sl_bytes + ag_bytes};
    uint8_t* const ag32_h[2] = {ag_h[1] + ag_bytes, ag_h[1] + ag_bytes + ag_f32_bytes};

    const int devs[2] = {dev0, dev1};
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const basalt::core::OnDevice on(devs[r]);
        if (!host && dev0 != dev1) {
            const cudaError_t pe = cudaDeviceEnablePeerAccess(devs[1 - r], 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                err = std::string("tp_sync_alloc: cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
                ok = false;
                break;
            }
            (void) cudaGetLastError();
        }
        auto dp = [&](void* hp) -> void* {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, hp, 0) != cudaSuccess) { ok = false; return nullptr; }
            return d;
        };
        TpSync& s = pair[r];
        s.dev = devs[r];
        s.rank = r;
        s.link = link;
        s.max_f32_elems = max_f32_elems;
        s.sl_elems = sliced_elems;
        s.h_region = h;
        s.h_abort = reinterpret_cast<uint32_t*>(h);
        s.h_timeout = reinterpret_cast<uint32_t*>(h + 256);
        s.d_abort = static_cast<uint32_t*>(dp(h));
        s.d_timeout = static_cast<uint32_t*>(dp(h + 256));
        if (host) {
            s.my_sig = static_cast<uint64_t*>(dp(h + (2 + r) * 256));
            s.head_sig = static_cast<uint64_t*>(dp(h + (4 + r) * 256));
            if (max_f32_elems > 0) s.my_recv_f32 = static_cast<float*>(dp(f32_h[r]));
            if (prompt) s.my_recv_sl = static_cast<float*>(dp(sl_h[r]));
            if (prompt && !sliced_f32) s.my_recv_ag = static_cast<uint16_t*>(dp(ag_h[r]));
            if (prompt && sliced_f32) {
                s.my_recv_ag_f32 = static_cast<float*>(dp(ag32_h[r]));
                s.my_recv_ag = reinterpret_cast<uint16_t*>(s.my_recv_ag_f32);
            }
            if (prompt) ok = ok && cudaMalloc(&s.sl_stage, (size_t) sliced_elems / 2 * sizeof(float)) == cudaSuccess;
            if (head && r == 0) s.my_head_topk = static_cast<uint64_t*>(dp(topk_h));
        } else {
            ok = ok && cudaMalloc(&s.my_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMalloc(&s.head_sig, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.my_sig, 0, sizeof(uint64_t)) == cudaSuccess &&
                 cudaMemset(s.head_sig, 0, sizeof(uint64_t)) == cudaSuccess;
            if (ok && max_f32_elems > 0)
                ok = cudaMalloc(&s.my_recv_f32, f32_bytes) == cudaSuccess && cudaMemset(s.my_recv_f32, 0, f32_bytes) == cudaSuccess;
            if (ok && prompt) {
                ok = cudaMalloc(&s.my_recv_sl, sl_bytes) == cudaSuccess;
                if (ok && !sliced_f32) ok = cudaMalloc(&s.my_recv_ag, ag_bytes) == cudaSuccess;
                if (ok && sliced_f32) {
                    ok = cudaMalloc(&s.my_recv_ag_f32, ag_f32_bytes) == cudaSuccess;
                    s.my_recv_ag = reinterpret_cast<uint16_t*>(s.my_recv_ag_f32);
                }
            }
            if (ok && head && r == 0)
                ok = cudaMalloc(&s.my_head_topk, topk_bytes) == cudaSuccess &&
                     cudaMemset(s.my_head_topk, 0, topk_bytes) == cudaSuccess;
        }
        ok = ok &&
             cudaMalloc(&s.my_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.arrive_cnt, sizeof(uint32_t)) == cudaSuccess &&
             cudaMalloc(&s.local_ready, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_arrive, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.my_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.arrive_cnt, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.local_ready, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_arrive, 0, sizeof(uint32_t)) == cudaSuccess;
        if (ok && prompt) {
            const auto event = [&](void*& slot_ev) {
                cudaEvent_t ev = nullptr;
                ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                slot_ev = ev;
            };
            int prio_lo = 0, prio_hi = 0;
            (void) cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
            cudaStream_t cs = nullptr, ss = nullptr, as = nullptr, ps = nullptr;
            ok = ok && cudaStreamCreateWithPriority(&cs, cudaStreamNonBlocking, prio_hi) == cudaSuccess &&
                 cudaStreamCreateWithPriority(&ss, cudaStreamNonBlocking, prio_hi) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&as, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess;
            s.sl_copy = cs;
            s.sl_sum = ss;
            s.sl_ag = as;
            s.sl_push = ps;
            event(s.sl_used_ev);
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
                event(s.sl_in_ev[sl]);
                event(s.sl_sent_ev[sl]);
                event(s.sl_sum_ev[sl]);
                event(s.sl_push_ev[sl]);
                event(s.sl_ag_ev[sl]);
            }
        }
        if (ok && r == 0 && head) {
            const size_t r0_bytes = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * sizeof(uint64_t);
            const size_t arr_bytes = (size_t) TpSync::kHeadMaxT * sizeof(uint32_t);
            ok = cudaMalloc(&s.head_r0_arg, r0_bytes) == cudaSuccess &&
                 cudaMalloc(&s.head_row_arr, arr_bytes) == cudaSuccess &&
                 cudaMemset(s.head_r0_arg, 0, r0_bytes) == cudaSuccess &&
                 cudaMemset(s.head_row_arr, 0, arr_bytes) == cudaSuccess;
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok && err.empty())
            err = std::string("tp_sync_alloc: CUDA") + std::to_string(devs[r]) + " allocation failed: " +
                  cudaGetErrorString(cudaGetLastError());
    }
    if (!ok) {
        if (pair[0].h_region == nullptr && pair[1].h_region == nullptr) cudaFreeHost(h);
        tp_sync_free(pair);
        return false;
    }
    TpDmaBarrier* bar = prompt ? new TpDmaBarrier() : nullptr;
    for (int r = 0; r < 2; ++r) {
        pair[r].peer_dev = devs[1 - r];
        pair[r].peer_sig = pair[1 - r].my_sig;
        pair[r].peer_recv_f32 = pair[1 - r].my_recv_f32;
        pair[r].peer_recv_sl = pair[1 - r].my_recv_sl;
        pair[r].peer_recv_ag = pair[1 - r].my_recv_ag;
        pair[r].peer_recv_ag_f32 = pair[1 - r].my_recv_ag_f32;
        pair[r].dma_bar = bar;
        for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
            pair[r].peer_sl_sent_ev[sl] = pair[1 - r].sl_sent_ev[sl];
            pair[r].peer_sl_push_ev[sl] = pair[1 - r].sl_push_ev[sl];
        }
        pair[r].peer_sl_used_ev = pair[1 - r].sl_used_ev;
        pair[r].peer_head_sig = pair[1 - r].head_sig;
        pair[r].peer_head_topk = pair[1 - r].my_head_topk;
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    uint8_t* h = pair[0].h_region ? pair[0].h_region : pair[1].h_region;
    if (h) *reinterpret_cast<volatile uint32_t*>(h) = 1u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    TpDmaBarrier* bar = static_cast<TpDmaBarrier*>(pair[0].dma_bar ? pair[0].dma_bar : pair[1].dma_bar);
    for (int r = 0; r < 2; ++r) {
        if (pair[r].dev >= 0) {
            const basalt::core::OnDevice on(pair[r].dev);
            (void) cudaDeviceSynchronize();
            if (pair[r].sl_copy) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_copy));
            if (pair[r].sl_sum) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_sum));
            if (pair[r].sl_ag) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_ag));
            if (pair[r].sl_push) cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_push));
            if (pair[r].sl_used_ev) cudaEventDestroy(static_cast<cudaEvent_t>(pair[r].sl_used_ev));
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl)
                for (void* ev : {pair[r].sl_in_ev[sl], pair[r].sl_sent_ev[sl], pair[r].sl_sum_ev[sl],
                                  pair[r].sl_push_ev[sl], pair[r].sl_ag_ev[sl]})
                    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
            if (pair[r].link == TpLink::P2P) {
                if (pair[r].my_sig) cudaFree(pair[r].my_sig);
                if (pair[r].head_sig) cudaFree(pair[r].head_sig);
                if (pair[r].my_recv_f32) cudaFree(pair[r].my_recv_f32);
                if (pair[r].my_recv_sl) cudaFree(pair[r].my_recv_sl);
                if (pair[r].my_recv_ag_f32) cudaFree(pair[r].my_recv_ag_f32);
                else if (pair[r].my_recv_ag) cudaFree(pair[r].my_recv_ag);
                if (pair[r].my_head_topk) cudaFree(pair[r].my_head_topk);
            }
            if (pair[r].sl_stage) cudaFree(pair[r].sl_stage);
            if (pair[r].my_epoch) cudaFree(pair[r].my_epoch);
            if (pair[r].arrive_cnt) cudaFree(pair[r].arrive_cnt);
            if (pair[r].local_ready) cudaFree(pair[r].local_ready);
            if (pair[r].head_epoch) cudaFree(pair[r].head_epoch);
            if (pair[r].head_arrive) cudaFree(pair[r].head_arrive);
            if (pair[r].head_r0_arg) cudaFree(pair[r].head_r0_arg);
            if (pair[r].head_row_arr) cudaFree(pair[r].head_row_arr);
        }
        pair[r] = TpSync{};
    }
    if (h) cudaFreeHost(h);
    delete bar;
}

void tp_sync_abort(const TpSync& sync) {
    if (sync.h_abort != nullptr) {
        *reinterpret_cast<volatile uint32_t*>(sync.h_abort) = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

bool tp_sync_timed_out(const TpSync& sync) {
    return (sync.h_timeout != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_timeout) != 0u) ||
           (sync.h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_abort) != 0u);
}

bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err) {
    if (!tp_sync_timed_out(pair[0]) && !tp_sync_timed_out(pair[1])) return true;
    tp_sync_abort(pair[0]);
    struct Drain {
        std::atomic<int> done{0};
        cudaError_t e[2] = {cudaSuccess, cudaSuccess};
        int dev[2];
    };
    auto* d = new Drain;
    d->dev[0] = pair[0].dev;
    d->dev[1] = pair[1].dev;
    std::thread([d] {
        for (int r = 0; r < 2; ++r) {
            const basalt::core::OnDevice on(d->dev[r]);
            d->e[r] = cudaDeviceSynchronize();
        }
        if (d->done.exchange(1) == 2) delete d;
    }).detach();
    const auto t0 = std::chrono::steady_clock::now();
    while (d->done.load() == 0 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(wait_ms))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (d->done.exchange(2) == 0) {
        err = "the cards did not finish within " + std::to_string(wait_ms) + " ms after an all-reduce timed out";
        return false;
    }
    const cudaError_t e0 = d->e[0], e1 = d->e[1];
    delete d;
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        err = std::string("a card failed after an all-reduce timed out: ") +
              cudaGetErrorString(e0 != cudaSuccess ? e0 : e1);
        return false;
    }
    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        const basalt::core::OnDevice on(s.dev);
        auto zero = [&](void* p, size_t b) { if (p != nullptr) ok = ok && cudaMemset(p, 0, b) == cudaSuccess; };
        zero(s.my_epoch, sizeof(uint64_t));
        zero(s.arrive_cnt, sizeof(uint32_t));
        zero(s.local_ready, sizeof(uint64_t));
        zero(s.head_epoch, sizeof(uint64_t));
        zero(s.head_arrive, sizeof(uint32_t));
        zero(s.head_row_arr, (size_t) TpSync::kHeadMaxT * sizeof(uint32_t));
        zero(s.my_head_topk, s.my_head_topk != nullptr && s.rank == 0
                                 ? (size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                                       sizeof(uint64_t) : 0);
        zero(s.my_sig, sizeof(uint64_t));
        zero(s.head_sig, sizeof(uint64_t));
        ok = ok && cudaDeviceSynchronize() == cudaSuccess;
        s.sl_epoch = 0;
    }
    if (auto* bar = static_cast<TpDmaBarrier*>(pair[0].dma_bar)) {
        for (int r = 0; r < 2; ++r) {
            bar->r[r].sent = 0;
            bar->r[r].posted = 0;
            bar->r[r].summed = 0;
        }
    }
    if (!ok) {
        err = std::string("the link's counters could not be reset: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile uint32_t*>(pair[0].h_timeout) = 0u;
    *reinterpret_cast<volatile uint32_t*>(pair[0].h_abort) = 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || sync.max_f32_elems <= 0 || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allreduce_f32: invalid n_elems=%d (max %d)", n_elems, sync.max_f32_elems);
        std::exit(1);
    }
    if (n_elems > sync.max_f32_elems) {
        const int cap = sync.max_f32_elems & ~3;
        for (int off = 0; off < n_elems; off += cap)
            tp_allreduce_f32(in_local + off, out + off, std::min(cap, n_elems - off), sync, stream);
        return;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_elems <= 4096) {
        launch_pdl(tp_allreduce_f32_1blk_kernel<512>, dim3(1), dim3(512), 0, cs,
                   in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_elems, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
    } else {
        const int n_vec = n_elems >> 2;
        const int blocks = std::max(1, std::min(16, (n_vec + 255) / 256));
        if (sync.link == TpLink::P2P) {
            launch_pdl(tp_allreduce_f32_multi_kernel<256, true>, dim3(blocks), dim3(256), 0, cs,
                       in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                       n_elems, sync.max_f32_elems, sync.rank,
                       sync.my_epoch, sync.my_sig, sync.peer_sig,
                       sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
        } else {
            launch_pdl(tp_allreduce_f32_multi_kernel<256, false>, dim3(blocks), dim3(256), 0, cs,
                       in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                       n_elems, sync.max_f32_elems, sync.rank,
                       sync.my_epoch, sync.my_sig, sync.peer_sig,
                       sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
        }
    }
}

void tp_allmax_f32(float* buf, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if (n_elems > kTpAllmaxMax || n_elems > sync.max_f32_elems || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allmax_f32: invalid n_elems=%d (max %d)", n_elems,
                           std::min(kTpAllmaxMax, sync.max_f32_elems));
        std::exit(1);
    }
    launch_pdl(tp_allmax_f32_kernel, dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), buf, sync.my_recv_f32,
               sync.peer_recv_f32, n_elems, sync.max_f32_elems, sync.rank, sync.my_epoch, sync.my_sig, sync.peer_sig,
               sync.d_abort, sync.d_timeout);
}

bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.my_recv_ag != nullptr && sync.peer_recv_ag != nullptr &&
           sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

bool tp_sliced_f32_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.my_recv_ag_f32 != nullptr && sync.peer_recv_ag_f32 != nullptr &&
           sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

int tp_sliced_count(int rows) {
    return std::max(1, std::min({rows / 1024, TpSync::kMaxSlices, rows / 257}));
}

void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

void tp_sliced_f32_rows(const TpSlicedF32& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSliced tp_sliced_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync,
                         void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSliced p{in_local, out16, rows, row_elems, tp_sliced_count(rows), false};
    if (!tp_sliced_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    p.live = sliced_begin_impl<uint16_t>(in_local, out16, sync.my_recv_ag, sync.peer_recv_ag,
                                         rows, row_elems, p.slices, sync, stream, produce);
    return p;
}

const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.out16 + off;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), 0);
    return p.out16 + off;
}

void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

TpSlicedF32 tp_sliced_begin_f32(const float* in_local, float* out32, int rows, int row_elems, const TpSync& sync,
                                void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSlicedF32 p{in_local, out32, rows, row_elems, tp_sliced_count(rows), false};
    if (!tp_sliced_f32_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_f32: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    p.live = sliced_begin_impl<float>(in_local, out32, sync.my_recv_ag_f32, sync.peer_recv_ag_f32,
                                      rows, row_elems, p.slices, sync, stream, produce);
    return p;
}

const float* tp_sliced_slice_f32(const TpSlicedF32& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_f32_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.out32 + off;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_ag_ev[s]), 0);
    return p.out32 + off;
}

void tp_sliced_end_f32(const TpSlicedF32& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

bool tp_sliced_bf16_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.link == TpLink::P2P && (sync.sl_elems & 7) == 0 && (row_elems & 7) == 0 &&
           tp_sliced_f32_fits(sync, rows, row_elems);
}

void tp_sliced_bf16_rows(const TpSlicedBf16& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSlicedBf16 tp_sliced_begin_bf16(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                  const std::function<void(int r0, int nr)>& produce, const float* in_local2) {
    if (!tp_sliced_bf16_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_bf16: %d rows of %d unsupported", rows, row_elems);
        std::exit(1);
    }
    const size_t half_cap = (size_t) sync.sl_elems / 2;
    uint16_t* const my_recv_sl = reinterpret_cast<uint16_t*>(sync.my_recv_sl);
    uint16_t* const my_send_sl = my_recv_sl + half_cap;
    uint16_t* const peer_recv_sl = reinterpret_cast<uint16_t*>(sync.peer_recv_sl);
    uint16_t* const my_recv_ag = reinterpret_cast<uint16_t*>(sync.my_recv_ag_f32);
    uint16_t* const my_send_ag = my_recv_ag + half_cap;
    uint16_t* const peer_recv_ag = reinterpret_cast<uint16_t*>(sync.peer_recv_ag_f32);

    int slices = tp_sliced_count(rows);
    if (row_elems <= 1024) slices = std::min(slices, 2);
    TpSlicedBf16 p{in_local, in_local2, my_send_ag, my_recv_ag, rows, row_elems, slices, sync.rank, false};
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    const uint64_t ep = ++sync.sl_epoch;
    const int h = row_elems / 2;
    const int my_c0 = sync.rank * h;
    const int peer_c0 = (1 - sync.rank) * h;

    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        if (produce) produce(r0, nr);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        tp_pack_bf16_half_kernel<256><<<blocks, 256, 0, cs>>>(
            in_local + (size_t) r0 * row_elems, in2_s, my_send_sl + (size_t) r0 * h, nr, row_elems, peer_c0, h);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::sent, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);

    auto push_rs = [&](int s) -> bool {
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        const size_t half_off = (size_t) r0 * (size_t) h;
        const size_t bytes = (size_t) nr * (size_t) h * sizeof(uint16_t);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_sl + half_off, my_send_sl + half_off, bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        return rendezvous(*bar, &TpDmaBarrier::Rank::posted, sync.rank, post_ep, sync.h_abort);
    };
    if (!push_rs(0)) return p;
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices && !push_rs(s + 1)) return p;
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        const size_t half_off = (size_t) r0 * (size_t) h;
        const size_t bytes = (size_t) nr * (size_t) h * sizeof(uint16_t);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        tp_sliced_sum_bf16_kernel<256><<<blocks, 256, 0, ss>>>(
            in_local + (size_t) r0 * row_elems, in2_s, my_recv_sl + half_off, my_send_ag + half_off,
            nr, row_elems, my_c0, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_ag + half_off, my_send_ag + half_off, bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[s]), cp);
    }
    if (!rendezvous(*bar, &TpDmaBarrier::Rank::summed, sync.rank, ep, sync.h_abort)) return p;
    p.live = true;
    return p;
}

namespace detail {
bool tp_dma_rendezvous(const TpSync& sync, int which, uint64_t ep) noexcept {
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    auto field = which == 0 ? &TpDmaBarrier::Rank::sent
               : which == 1 ? &TpDmaBarrier::Rank::posted
                            : &TpDmaBarrier::Rank::summed;
    return rendezvous(*bar, field, sync.rank, ep, sync.h_abort);
}
}  // namespace detail

void tp_sliced_slice_bf16(const TpSlicedBf16& p, int s, const TpSync& sync, void* stream,
                          const uint16_t*& lo_bf16, const uint16_t*& hi_bf16) {
    int r0 = 0, nr = 0;
    tp_sliced_bf16_rows(p, s, r0, nr);
    const size_t half_off = (size_t) r0 * (size_t) (p.row_elems / 2);
    if (p.live) {
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
    }
    lo_bf16 = (p.rank == 0 ? p.my_ag : p.peer_ag) + half_off;
    hi_bf16 = (p.rank == 0 ? p.peer_ag : p.my_ag) + half_off;
}

void tp_sliced_end_bf16(const TpSlicedBf16& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

}  // namespace basalt::kernels
