// src/core/expert_tier_unpermute.cu - the inverse of kernels::cpu::mxfp4_permute_down_colmajor on a card: a RAM expert's
// column-major MXFP4 W_down back to block_mxfp4 rows as it is copied into a slot or a prompt's staging.
//
// A block transposes a tile of 64 rows x 16 groups of 32 columns (17,408 B) through shared memory, so the column-major
// reads (a 32-byte run of a column holds 64 rows' codes) and the row-major writes (16 blocks of 17 B a row) are both
// coalesced. Nothing here keeps state per device: every call launches on its stream on the current device.
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace basalt::core {
namespace {

constexpr int kTileRows = 64;
constexpr int kTileGroups = 16;
constexpr int kTileRowStride = kTileGroups * 17;   // 272 bytes (a multiple of 16)
constexpr int kTileBytes = kTileRows * kTileRowStride;
constexpr unsigned kThreads = 256;
constexpr int kAutoSlotsCap = 32;   // the strided call's own scratch: at most this many W_down (53 MiB at 768 x 4096)

bool shape_ok(int64_t n_out, int64_t n_in) {
    return n_out > 0 && n_in > 0 && n_out % 64 == 0 && n_in % 32 == 0 && n_out <= INT_MAX && n_in <= INT_MAX;
}

// The tile's rows [ch * 64, +64) x groups [cg0, cg0 + tg) of the column-major `src` into smem as block_mxfp4 rows.
__device__ __forceinline__ void unpermute_tile_to_smem(const uint8_t* __restrict__ src, uint8_t* __restrict__ smem,
                                                       int n_embd, int cg0, int tg, int ch, int tid_block,
                                                       int n_threads) {
    const size_t col_stride = (size_t) (n_embd >> 1);
    const int total = tg * kTileRows;
    for (int wi = tid_block; wi < total; wi += n_threads) {
        const int tid = wi & 63;   // the row in the chunk
        const int gl = wi >> 6;    // the group in the tile
        const int cg = cg0 + gl;
        const int r = ch * kTileRows + tid;
        const uint8_t* g = src + (size_t) cg * ((size_t) n_embd * 17u);
        const uint8_t* cols = g + (size_t) n_embd;
        uint8_t* out = smem + (size_t) tid * (size_t) kTileRowStride + (size_t) gl * 17u;
        out[0] = g[r];
        const size_t row_byte = (size_t) ch * 32u + (size_t) (tid & 31);
        const int shift = (tid >= 32) ? 4 : 0;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint8_t b_lo = cols[(size_t) m * col_stride + row_byte];
            const uint8_t b_hi = cols[(size_t) (m + 16) * col_stride + row_byte];
            out[1 + m] = (uint8_t) (((b_lo >> shift) & 0x0Fu) | (((b_hi >> shift) & 0x0Fu) << 4));
        }
    }
}

// The tile's rows from smem into the row-major `dst`, a warp a row, in 4-byte words where every address allows.
__device__ __forceinline__ void store_tile_from_smem(const uint8_t* __restrict__ smem, uint8_t* __restrict__ dst,
                                                     int n_groups, int cg0, int tg, int ch, int tid_block,
                                                     int n_threads) {
    const size_t row_stride = (size_t) n_groups * 17u;
    const size_t cg_off = (size_t) cg0 * 17u;
    const int tg_bytes = tg * 17;
    const int warp_id = tid_block >> 5;
    const int lane = tid_block & 31;
    const int n_warps = n_threads >> 5;
    const bool aligned4 = ((row_stride & 3u) == 0u) && ((cg_off & 3u) == 0u) && ((tg_bytes & 3) == 0) &&
                          ((((uintptr_t) dst) & 3u) == 0u);
    if (aligned4) {
        const int words_per_row = tg_bytes >> 2;
        for (int rl = warp_id; rl < kTileRows; rl += n_warps) {
            const int r = ch * kTileRows + rl;
            const uint32_t* s4 = (const uint32_t*) (smem + (size_t) rl * (size_t) kTileRowStride);
            uint32_t* d4 = (uint32_t*) (dst + (size_t) r * row_stride + cg_off);
            for (int wc = lane; wc < words_per_row; wc += 32) d4[wc] = s4[wc];
        }
    } else {
        for (int rl = warp_id; rl < kTileRows; rl += n_warps) {
            const int r = ch * kTileRows + rl;
            const uint8_t* sb = smem + (size_t) rl * (size_t) kTileRowStride;
            uint8_t* db = dst + (size_t) r * row_stride + cg_off;
            for (int bc = lane; bc < tg_bytes; bc += 32) db[bc] = sb[bc];
        }
    }
}

// One tile a block: grid (group tiles, 64-row chunks).
__global__ void __launch_bounds__(kThreads) unpermute_mxfp4_down_kernel(const uint8_t* __restrict__ src,
                                                                        uint8_t* __restrict__ dst, int n_embd,
                                                                        int n_groups) {
    __shared__ alignas(16) uint8_t smem[kTileBytes];
    const int cg0 = (int) blockIdx.x * kTileGroups;
    const int tg = (cg0 + kTileGroups <= n_groups) ? kTileGroups : (n_groups - cg0);
    const int ch = (int) blockIdx.y;
    unpermute_tile_to_smem(src, smem, n_embd, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    store_tile_from_smem(smem, dst, n_groups, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
}

__global__ void __launch_bounds__(kThreads) copy_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                                           size_t n_vec) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec) dst[i] = src[i];
}

// One tile a block of expert blockIdx.z of a batch, the experts `stride` apart in `src` and down_bytes apart in `dst`.
__global__ void __launch_bounds__(kThreads) unpermute_mxfp4_down_batch_kernel(const uint8_t* __restrict__ src,
                                                                              size_t stride, uint8_t* __restrict__ dst,
                                                                              int n_embd, int n_groups) {
    __shared__ alignas(16) uint8_t smem[kTileBytes];
    const size_t down_bytes = (size_t) n_embd * (size_t) n_groups * 17u;
    const int cg0 = (int) blockIdx.x * kTileGroups;
    const int tg = (cg0 + kTileGroups <= n_groups) ? kTileGroups : (n_groups - cg0);
    const int ch = (int) blockIdx.y;
    unpermute_tile_to_smem(src + (size_t) blockIdx.z * stride, smem, n_embd, cg0, tg, ch, (int) threadIdx.x,
                           (int) blockDim.x);
    __syncthreads();
    store_tile_from_smem(smem, dst + (size_t) blockIdx.z * down_bytes, n_groups, cg0, tg, ch, (int) threadIdx.x,
                         (int) blockDim.x);
}

}  // namespace

size_t mxfp4_down_bytes(int64_t n_out, int64_t n_in) {
    return n_out > 0 && n_in > 0 ? (size_t) n_out * (size_t) (n_in / 32) * 17u : 0;
}

cudaError_t unpermute_mxfp4_down_gpu(const uint8_t* src_colmajor, uint8_t* dst_rowmajor, int n_embd, int n_ff,
                                     cudaStream_t stream) {
    if (!src_colmajor || !dst_rowmajor || !shape_ok(n_embd, n_ff)) return cudaErrorInvalidValue;
    const int n_groups = n_ff / 32;
    const dim3 grid((unsigned) ((n_groups + kTileGroups - 1) / kTileGroups), (unsigned) (n_embd / kTileRows), 1u);
    unpermute_mxfp4_down_kernel<<<grid, kThreads, 0, stream>>>(src_colmajor, dst_rowmajor, n_embd, n_groups);
    return cudaPeekAtLastError();
}

cudaError_t unpermute_mxfp4_down_inplace_gpu(uint8_t* down_dev, uint8_t* scratch_dev, int n_embd, int n_ff,
                                             cudaStream_t stream) {
    if (!down_dev || !scratch_dev || !shape_ok(n_embd, n_ff)) return cudaErrorInvalidValue;
    if (const cudaError_t ce = unpermute_mxfp4_down_gpu(down_dev, scratch_dev, n_embd, n_ff, stream); ce != cudaSuccess)
        return ce;
    const size_t bytes = mxfp4_down_bytes(n_embd, n_ff);
    if ((((uintptr_t) down_dev | (uintptr_t) scratch_dev) & 15u) != 0u)
        return cudaMemcpyAsync(down_dev, scratch_dev, bytes, cudaMemcpyDeviceToDevice, stream);
    const size_t n_vec = bytes / 16u;
    const unsigned blocks = (unsigned) ((n_vec + kThreads - 1u) / kThreads);
    copy_u4_kernel<<<blocks, kThreads, 0, stream>>>((const uint4*) scratch_dev, (uint4*) down_dev, n_vec);
    return cudaPeekAtLastError();
}

cudaError_t unpermute_mxfp4_down_inplace_gpu(void* down_dev, int64_t n_out, int64_t n_in, cudaStream_t stream) {
    if (!down_dev || !shape_ok(n_out, n_in)) return cudaErrorInvalidValue;
    void* scratch = nullptr;
    if (const cudaError_t ce = cudaMallocAsync(&scratch, mxfp4_down_bytes(n_out, n_in), stream); ce != cudaSuccess)
        return ce;
    const cudaError_t ce =
        unpermute_mxfp4_down_inplace_gpu((uint8_t*) down_dev, (uint8_t*) scratch, (int) n_out, (int) n_in, stream);
    const cudaError_t fe = cudaFreeAsync(scratch, stream);
    return ce != cudaSuccess ? ce : fe;
}

cudaError_t unpermute_mxfp4_down_batch_inplace_gpu(uint8_t* down_base, size_t slot_stride, int n_experts,
                                                   uint8_t* scratch_dev, int scratch_slots, int n_embd, int n_ff,
                                                   cudaStream_t stream) {
    if (n_experts == 0) return cudaSuccess;
    const size_t db = mxfp4_down_bytes(n_embd, n_ff);
    if (!down_base || !scratch_dev || n_experts < 0 || scratch_slots <= 0 || !shape_ok(n_embd, n_ff) ||
        (n_experts > 1 && slot_stride < db))
        return cudaErrorInvalidValue;
    // every tile of up to scratch_slots experts at once into the scratch, then the rows back over them in one copy
    // (a block an expert at a time, #3406's first form, ran a 768 x 4096 batch of 8 at a hundredth of the bandwidth)
    const int n_groups = n_ff / 32;
    const unsigned gx = (unsigned) ((n_groups + kTileGroups - 1) / kTileGroups), gy = (unsigned) (n_embd / kTileRows);
    for (int b0 = 0; b0 < n_experts; b0 += scratch_slots) {
        const int nb = n_experts - b0 < scratch_slots ? n_experts - b0 : scratch_slots;
        uint8_t* base = down_base + (size_t) b0 * slot_stride;
        unpermute_mxfp4_down_batch_kernel<<<dim3(gx, gy, (unsigned) nb), kThreads, 0, stream>>>(base, slot_stride,
                                                                                                scratch_dev, n_embd,
                                                                                                n_groups);
        if (const cudaError_t ce = cudaPeekAtLastError(); ce != cudaSuccess) return ce;
        if (const cudaError_t ce = cudaMemcpy2DAsync(base, slot_stride, scratch_dev, db, db, (size_t) nb,
                                                     cudaMemcpyDeviceToDevice, stream);
            ce != cudaSuccess)
            return ce;
    }
    return cudaSuccess;
}

cudaError_t unpermute_mxfp4_down_strided_inplace_gpu(void* base, int count, size_t stride_bytes, int64_t n_out,
                                                     int64_t n_in, cudaStream_t stream, int max_slots) {
    if (count == 0) return cudaSuccess;
    if (!base || count < 0 || !shape_ok(n_out, n_in)) return cudaErrorInvalidValue;
    int slots = max_slots > 0 ? max_slots : kAutoSlotsCap;
    if (slots > count) slots = count;
    void* scratch = nullptr;
    if (const cudaError_t ce = cudaMallocAsync(&scratch, (size_t) slots * mxfp4_down_bytes(n_out, n_in), stream);
        ce != cudaSuccess)
        return ce;
    const cudaError_t ce = unpermute_mxfp4_down_batch_inplace_gpu((uint8_t*) base, stride_bytes, count,
                                                                  (uint8_t*) scratch, slots, (int) n_out, (int) n_in,
                                                                  stream);
    const cudaError_t fe = cudaFreeAsync(scratch, stream);
    return ce != cudaSuccess ? ce : fe;
}

}  // namespace basalt::core
