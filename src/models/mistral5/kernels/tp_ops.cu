// src/models/mistral5/kernels/tp_ops.cu - Mistral 5 TP=2 CUDA kernels (basalt/models/mistral5/kernels.hpp, the "2-GPU
// tensor parallelism" section): the vocab-sharded head's row gather, the masked MoE latent partial, and the fused
// exchange kernels that fold a partial into the pair's deterministic FP32 all-reduce.
//
// The fused kernels follow src/kernels/cuda/tp_allreduce.cu's protocol exactly: posted PUSH writes into the peer's
// 4-slot ring at `slot = ep & 3`, a system-scope release of the epoch into the peer's signal, an acquire spin on our
// own, then `rank 0 + rank 1` in that order on both ranks (IEEE addition commutes, so both ranks hold the same bits).
// Every kernel launched through launch_pdl calls pdl_wait() before its first global load (tools/check_pdl_order.py).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
using bk::TpLink;
using bk::TpSync;
using namespace bk::tp_detail;

constexpr int kSlotsMax = 16;    // the routed slots a row at most (latent_combine's kMaxSlots)
constexpr int kRowThreads = 256; // a row's block
constexpr int kOneThreads = 512; // the single-block exchanges

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

bool aligned16(const void* p) { return ((uintptr_t) p & 15u) == 0; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order: ops.cu's block_sum for kT threads.
template <int kT>
__device__ float block_sum(float v) {
    __shared__ float part[kT / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kT / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// rank 0's value first on both ranks
__device__ __forceinline__ float4 pair_sum(int rank, float4 mine, float4 peer) {
    return rank == 0 ? add4(mine, peer) : add4(peer, mine);
}
__device__ __forceinline__ float sq4(float4 v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }

// The row's routed slots this rank sums: weight, and whether the slot is taken (a skipped slot's e row is never read).
struct Slots {
    float w[kSlotsMax];
    bool on[kSlotsMax];
};

__device__ __forceinline__ void load_slots(Slots& s, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                           int64_t row, int k) {
#pragma unroll
    for (int j = 0; j < kSlotsMax; ++j) {
        bool ok = false;
        if (j < k) {
            const int32_t id = ids[row * k + j];
            ok = id >= 0 && (own_mask == nullptr || own_mask[id] != 0);
        }
        s.on[j] = ok;
        s.w[j] = ok ? w[row * k + j] : 0.f;
    }
}

// Columns [4 v, 4 v + 4) of the row's masked weighted sum, in slot order.
__device__ __forceinline__ float4 masked_vec(const Slots& s, const float* e, int64_t row, int k, int width, int v) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int j = 0; j < kSlotsMax; ++j) {
        if (j < k && s.on[j]) {
            const float4 x = reinterpret_cast<const float4*>(e + (size_t) (row * k + j) * (size_t) width)[v];
            acc.x += s.w[j] * x.x;
            acc.y += s.w[j] * x.y;
            acc.z += s.w[j] * x.z;
            acc.w += s.w[j] * x.w;
        }
    }
    return acc;
}

// Thread 0 of each block: our pushes are out, the peer's are in (the multi-block form: the last block to arrive publishes
// the epoch; over the host link the others wait for its local broadcast before they read the mapped inbox).
template <bool kMulti, bool kP2P>
__device__ __forceinline__ void exchange(uint64_t ep, uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                                         uint32_t* arrive_cnt, uint64_t* local_ready, const uint32_t* abort_flag,
                                         uint32_t* timeout_flag) {
    __threadfence_system();
    if constexpr (!kMulti) {
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    } else {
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
}

// The epoch this exchange runs under (thread 0 only): the single-block form owns the counter, the multi-block form reads
// it and lets the last block to arrive advance it.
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

SyncArgs sync_args(const TpSync& s) {
    return SyncArgs{s.my_recv_f32, s.peer_recv_f32, s.max_f32_elems, s.rank, s.my_epoch, s.my_sig, s.peer_sig,
                    s.arrive_cnt, s.local_ready, s.d_abort, s.d_timeout};
}

// ---- gather_rows_tp2 ------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kRowThreads)
gather_rows_tp2_kernel(const uint8_t* __restrict__ h0, const uint8_t* __restrict__ h1, int64_t r0, int64_t row_bytes,
                       const int32_t* __restrict__ ids, uint8_t* __restrict__ dst, bool vec) {
    const int64_t i = blockIdx.x;
    const int32_t id = ids[i];
    if (id < 0) return;
    const uint8_t* src = id < r0 ? h0 + (int64_t) id * row_bytes : h1 + ((int64_t) id - r0) * row_bytes;
    uint8_t* out = dst + i * row_bytes;
    int64_t done = 0;
    if (vec) {
        const int64_t nv = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(out);
        for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) d4[v] = s4[v];
        done = nv << 4;
    }
    for (int64_t b = done + threadIdx.x; b < row_bytes; b += blockDim.x) out[b] = src[b];
}

// ---- latent_masked_sum ----------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kRowThreads)
latent_masked_sum_kernel(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int k, int width,
                         float* out) {
    bk::pdl_wait();
    const int64_t r = blockIdx.x;
    Slots s;
    load_slots(s, w, ids, own_mask, r, k);
    float* o = out + (size_t) r * (size_t) width;
    for (int c = threadIdx.x; c < width; c += kRowThreads) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kSlotsMax; ++j)
            if (j < k && s.on[j]) v += s.w[j] * e[(size_t) (r * k + j) * (size_t) width + c];
        o[c] = v;
    }
}

// ---- tp_latent_combine_allreduce_norm -------------------------------------------------------------------------------

// A block per row (width <= 4096, so a thread holds at most 4 float4 of it).
template <bool kMulti, bool kP2P>
__global__ void __launch_bounds__(kRowThreads)
tp_latent_ar_norm_kernel(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int k, int width,
                         const float* norm, float eps, float* out, SyncArgs sa) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int nv = width >> 2;
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride + (size_t) r * width);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride + (size_t) r * width);

    Slots s;
    load_slots(s, w, ids, own_mask, r, k);
    float4 reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            reg[i] = masked_vec(s, e, r, k, width, v);
            st_wt_v4_f32(peer_v + v, reg[i]);
        }
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    if (tid == 0)
        exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    __syncthreads();

    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            reg[i] = pair_sum(sa.rank, reg[i], ld_cg_v4_f32(my_v + v));
            ss += sq4(reg[i]);
        }
    }
    const float inv = 1.0f / sqrtf(block_sum<kRowThreads>(ss) / (float) width + eps);
    float4* o = reinterpret_cast<float4*>(out + (size_t) r * width);
    const float4* nm = reinterpret_cast<const float4*>(norm);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = tid + i * kRowThreads;
        if (v < nv) {
            const float4 g = nm[v];
            o[v] = make_float4(reg[i].x * inv * g.x, reg[i].y * inv * g.y, reg[i].z * inv * g.z, reg[i].w * inv * g.w);
        }
    }
}

// ---- tp_add_allreduce_f32 -------------------------------------------------------------------------------------------

// out = (a + b) of rank 0 + (a + b) of rank 1. `out` may alias `a` or `b`: a thread reads its elements before it writes
// them and no other thread touches them, so nothing here is __restrict__.
template <int kThreads, int kRegs, bool kMulti, bool kP2P>
__global__ void __launch_bounds__(kThreads)
tp_add_ar_kernel(const float* a, const float* b, float* out, int n_elems, SyncArgs sa) {
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int nv = n_elems >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);
    float4* out4 = reinterpret_cast<float4*>(out);

    float4 reg[kRegs];
    int ri = 0;
    for (int i = gtid; i < nv; i += gstride) {
        const float4 t = add4(a4[i], b4[i]);
        if (ri < kRegs) reg[ri++] = t;
        st_wt_v4_f32(peer_v + i, t);
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    if (tid == 0)
        exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                               sa.timeout_flag);
    __syncthreads();
    ri = 0;
    for (int i = gtid; i < nv; i += gstride) {
        const float4 t = ri < kRegs ? reg[ri++] : add4(a4[i], b4[i]);
        out4[i] = pair_sum(sa.rank, t, ld_cg_v4_f32(my_v + i));
    }
}

// ---- tp_mtp_sdsa_moe_ar ---------------------------------------------------------------------------------------------

// One block: the payload [sdsa partial (width_e) | masked latent partial of row 0 (width_l)] in one exchange; then
// res_out = x_in + sdsa sum and lat_out = rms_norm(latent sum) * lat_norm. width_l == 0: the sdsa part alone (the
// fallback's pieces). res_out may alias x_in or sdsa_partial (each element is read before its own thread writes it).
__global__ void __launch_bounds__(kOneThreads)
tp_mtp_ar_kernel(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows, const float* rw,
                 const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l, const float* lat_norm,
                 float eps, float* lat_out, SyncArgs sa) {
    constexpr int kRegs = 2;
    bk::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    if (tid == 0) s_ep = next_epoch<false>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int ne = width_e >> 2, nl = width_l >> 2, nv = ne + nl;
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);
    const float4* sp4 = reinterpret_cast<const float4*>(sdsa_partial);

    Slots s;
    if (nl > 0) load_slots(s, rw, ids, own_mask, 0, k);
    auto partial = [&](int v) { return v < ne ? sp4[v] : masked_vec(s, ex_rows, 0, k, width_l, v - ne); };
    float4 reg[kRegs];
    int ri = 0;
    for (int v = tid; v < nv; v += kOneThreads) {
        const float4 p = partial(v);
        if (ri < kRegs) reg[ri++] = p;
        st_wt_v4_f32(peer_v + v, p);
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    if (tid == 0)
        exchange<false, true>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready, sa.abort_flag,
                              sa.timeout_flag);
    __syncthreads();

    const float4* x4 = reinterpret_cast<const float4*>(x_in);
    float4* res4 = reinterpret_cast<float4*>(res_out);
    float4* lat4 = reinterpret_cast<float4*>(lat_out);
    float ss = 0.f;
    ri = 0;
    for (int v = tid; v < nv; v += kOneThreads) {
        const float4 p = ri < kRegs ? reg[ri++] : partial(v);
        const float4 t = pair_sum(sa.rank, p, ld_cg_v4_f32(my_v + v));
        if (v < ne) {
            res4[v] = add4(x4[v], t);
        } else {
            lat4[v - ne] = t;   // scaled below, by this same thread
            ss += sq4(t);
        }
    }
    if (nl == 0) return;   // uniform across the block
    const float inv = 1.0f / sqrtf(block_sum<kOneThreads>(ss) / (float) width_l + eps);
    const float4* nm = reinterpret_cast<const float4*>(lat_norm);
    for (int v = tid; v < nv; v += kOneThreads) {
        if (v < ne) continue;
        const float4 t = lat4[v - ne], g = nm[v - ne];
        lat4[v - ne] = make_float4(t.x * inv * g.x, t.y * inv * g.y, t.z * inv * g.z, t.w * inv * g.w);
    }
}

// ---- conversions ----------------------------------------------------------------------------------------------------

__global__ void f32_to_bf16_strided_kernel(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols) {
    bk::pdl_wait();
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const float* xr = x + r * ldx;
        uint16_t* yr = y + r * cols;
        for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += (int64_t) gridDim.x * blockDim.x)
            yr[c] = __bfloat16_as_ushort(__float2bfloat16_rn(xr[c]));
    }
}

__global__ void bf16_to_f32_bulk_kernel(const uint16_t* x, float* y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __uint_as_float((uint32_t) x[i] << 16);
}

unsigned elems_grid(int64_t n, int threads) {
    return (unsigned) std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 4096));
}

void need_sync(const TpSync& sync, const char* what) {
    if (!sync.valid() || sync.my_recv_f32 == nullptr || sync.peer_recv_f32 == nullptr || sync.max_f32_elems < 4)
        throw std::runtime_error(std::string("mistral5 ") + what + ": the pair has no FP32 inbox");
}

void tp_mtp_sdsa_piece(const float* x_in, const float* sdsa_partial, float* res_out, int n, const TpSync& sync,
                       cudaStream_t cs) {
    bk::launch_pdl(tp_mtp_ar_kernel, dim3(1), dim3(kOneThreads), 0, cs, x_in, sdsa_partial, res_out,
                   (const float*) nullptr, (const float*) nullptr, (const int32_t*) nullptr, (const uint8_t*) nullptr, 0,
                   n, 0, (const float*) nullptr, 0.f, (float*) nullptr, sync_args(sync));
    check("tp_mtp_sdsa_moe_ar");
}

}  // namespace

void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, int64_t row_bytes, const int32_t* ids,
                     int64_t n_rows, uint8_t* dst, void* stream) {
    if (n_rows <= 0 || row_bytes <= 0) return;
    const bool vec = aligned16(h0) && aligned16(h1) && aligned16(dst) && (row_bytes & 15) == 0;
    gather_rows_tp2_kernel<<<(unsigned) n_rows, kRowThreads, 0, (cudaStream_t) stream>>>(h0, h1, r0, row_bytes, ids,
                                                                                         dst, vec);
    check("gather_rows_tp2");
}

void latent_masked_sum(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int rows, int k,
                       int width, float* out, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (k < 0 || k > kSlotsMax) throw std::runtime_error("mistral5 latent_masked_sum: more than 16 slots a row");
    bk::launch_pdl(latent_masked_sum_kernel, dim3(rows), dim3(kRowThreads), 0, (cudaStream_t) stream, e, w, ids, own_mask,
                   k, width, out);
    check("latent_masked_sum");
}

void tp_latent_combine_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                      int rows, int k, int width, const float* norm, float eps, float* out,
                                      const basalt::kernels::TpSync& sync, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if (k < 0 || k > kSlotsMax) throw std::runtime_error("mistral5 tp_latent_combine_allreduce_norm: more than 16 slots a row");
    need_sync(sync, "tp_latent_combine_allreduce_norm");
    cudaStream_t cs = (cudaStream_t) stream;
    // rows <= kBatchCap keeps every block of the multi-block form resident at once (they wait on each other)
    const bool fast = k >= 1 && (width & 3) == 0 && width <= 4096 && rows <= kBatchCap &&
                      (int64_t) rows * width <= sync.max_f32_elems && aligned16(e) && aligned16(out) && aligned16(norm);
    if (!fast) {
        latent_masked_sum(e, w, ids, own_mask, rows, k, width, out, stream);
        bk::tp_allreduce_f32(out, out, rows * width, sync, stream);
        bk::rms_norm_rows(out, norm, out, rows, width, eps, stream);
        check("tp_latent_combine_allreduce_norm");
        return;
    }
    const SyncArgs sa = sync_args(sync);
    if (rows == 1)
        bk::launch_pdl(tp_latent_ar_norm_kernel<false, true>, dim3(1), dim3(kRowThreads), 0, cs, e, w, ids, own_mask, k,
                       width, norm, eps, out, sa);
    else if (sync.link == TpLink::P2P)
        bk::launch_pdl(tp_latent_ar_norm_kernel<true, true>, dim3(rows), dim3(kRowThreads), 0, cs, e, w, ids, own_mask,
                       k, width, norm, eps, out, sa);
    else
        bk::launch_pdl(tp_latent_ar_norm_kernel<true, false>, dim3(rows), dim3(kRowThreads), 0, cs, e, w, ids, own_mask,
                       k, width, norm, eps, out, sa);
    check("tp_latent_combine_allreduce_norm");
}

void tp_add_allreduce_f32(const float* a, const float* b, float* out, int n_elems, const basalt::kernels::TpSync& sync,
                          void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || !aligned16(a) || !aligned16(b) || !aligned16(out))
        throw std::runtime_error("mistral5 tp_add_allreduce_f32: n_elems % 4 and 16-byte alignment required");
    need_sync(sync, "tp_add_allreduce_f32");
    cudaStream_t cs = (cudaStream_t) stream;
    const int cap = sync.max_f32_elems & ~3;
    for (int off = 0; off < n_elems; off += cap) {
        const int n = std::min(cap, n_elems - off);
        const SyncArgs sa = sync_args(sync);
        if (n <= 4096) {
            bk::launch_pdl(tp_add_ar_kernel<kOneThreads, 2, false, true>, dim3(1), dim3(kOneThreads), 0, cs, a + off,
                           b + off, out + off, n, sa);
        } else {
            const int blocks = std::max(1, std::min(16, ((n >> 2) + 255) / 256));
            if (sync.link == TpLink::P2P)
                bk::launch_pdl(tp_add_ar_kernel<256, 4, true, true>, dim3(blocks), dim3(256), 0, cs, a + off, b + off,
                               out + off, n, sa);
            else
                bk::launch_pdl(tp_add_ar_kernel<256, 4, true, false>, dim3(blocks), dim3(256), 0, cs, a + off, b + off,
                               out + off, n, sa);
        }
        check("tp_add_allreduce_f32");
    }
}

void tp_mtp_sdsa_moe_ar(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows,
                        const float* rw, const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l,
                        const float* lat_norm, float eps, float* lat_out, const basalt::kernels::TpSync& sync,
                        void* stream) {
    if ((width_e & 3) != 0 || (width_l & 3) != 0 || width_e < 0 || width_l < 0 || k < 0 || k > kSlotsMax)
        throw std::runtime_error("mistral5 tp_mtp_sdsa_moe_ar: widths % 4 and at most 16 slots required");
    need_sync(sync, "tp_mtp_sdsa_moe_ar");
    cudaStream_t cs = (cudaStream_t) stream;
    const bool al = aligned16(x_in) && aligned16(sdsa_partial) && aligned16(res_out) && aligned16(ex_rows) &&
                    aligned16(lat_out) && aligned16(lat_norm);
    const bool fast = al && width_l > 0 && width_e + width_l <= 4096 && width_e + width_l <= sync.max_f32_elems;
    if (fast) {
        bk::launch_pdl(tp_mtp_ar_kernel, dim3(1), dim3(kOneThreads), 0, cs, x_in, sdsa_partial, res_out, ex_rows, rw,
                       ids, own_mask, k, width_e, width_l, lat_norm, eps, lat_out, sync_args(sync));
        check("tp_mtp_sdsa_moe_ar");
        return;
    }
    // too large for one exchange: the sdsa sum in inbox-sized pieces (each still x_in + (r0 + r1)), then the latent
    if (!aligned16(x_in) || !aligned16(sdsa_partial) || !aligned16(res_out))
        throw std::runtime_error("mistral5 tp_mtp_sdsa_moe_ar: 16-byte alignment required");
    const int cap = std::min(sync.max_f32_elems, 4096) & ~3;
    for (int off = 0; off < width_e; off += cap)
        tp_mtp_sdsa_piece(x_in + off, sdsa_partial + off, res_out + off, std::min(cap, width_e - off), sync, cs);
    if (width_l > 0)
        tp_latent_combine_allreduce_norm(ex_rows, rw, ids, own_mask, 1, k, width_l, lat_norm, eps, lat_out, sync, stream);
}

void f32_to_bf16_strided(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const dim3 grid((unsigned) std::min<int64_t>((cols + 255) / 256, 64), (unsigned) std::min(rows, 65535));
    bk::launch_pdl(f32_to_bf16_strided_kernel, grid, dim3(256), 0, (cudaStream_t) stream, x, ldx, y, rows, cols);
    check("f32_to_bf16_strided");
}

void bf16_to_f32_bulk(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(bf16_to_f32_bulk_kernel, dim3(elems_grid(n, 256)), dim3(256), 0, (cudaStream_t) stream, x, y, n);
    check("bf16_to_f32_bulk");
}

}  // namespace basalt::models::mistral5
