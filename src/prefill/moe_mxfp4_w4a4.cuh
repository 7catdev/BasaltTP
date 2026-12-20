// src/prefill/moe_mxfp4_w4a4.cuh - Native SM120 mxf4nvf4 2X (m16n8k64, E2M1 x E2M1, UE8M0) W4A4 prefill MoE kernel.
// Included by src/prefill/moe_mxfp8.cu. Both activations (quantize_tokens_fp4) and weights (ggml block_mxfp4) use
// the identical block-32 nibble layout (value j in low nibble of byte j, value j + 16 in high nibble of byte j),
// so the dot product inside m16n8k64 needs zero nibble repacking on B and reads MXFP4 expert weights directly in place.
#pragma once

#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::mxfp8::w4a4 {

constexpr int kTileTokens = 48;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 96 tokens per CTA (matches kBlockTokensW4 / plan_blocks_w4)
constexpr int kBR = 128;                         // 128 weight rows per CTA
constexpr int kBK = 128;                         // 128 K values per stage (= 4 MXFP4 blocks = 2 x k64 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages (33,536 B -> 2 CTA/SM < 66 KiB)
constexpr int kB4Block = 17;                     // 1 UE8M0 scale + 16 B of E2M1 pairs
constexpr int kB4Row = 4 * kB4Block;             // 68 B per weight row per stage
constexpr int kBRowStride = 80;                  // 16B-aligned staging for 5 x cp.async16 (covers pad <= 12 + 68)
constexpr int kACodeRow = kBK / 2;               // 64 B per activation row per stage (half of W4A8!)
constexpr int kACodeBytes = kBT * kACodeRow;     // 6144 B
constexpr int kAScaleBytes = kBT * 4;            // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;   // 6528 B
template <bool CM> __host__ __device__ constexpr int ns_for() { return CM ? 3 : 2; }
template <bool CM> __host__ __device__ constexpr int brow_for() { return CM ? kB4Row : kBRowStride; }
template <bool CM> __host__ __device__ constexpr int bstage_for() { return kBR * brow_for<CM>(); }
template <bool CM> __host__ __device__ constexpr int smem_for() { return ns_for<CM>() * (kAStage + bstage_for<CM>()); }
constexpr int kSmemBytes = smem_for<false>();     // 33536 B (CM=false: 2 stages, 80B stride)
constexpr int kSmemBytesCM = smem_for<true>();    // 45696 B (CM=true:  3 stages, 68B stride)
static_assert(kBT == kBlockTokensW4, "W4A4 block tokens must match kBlockTokensW4");

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(smem_addr(dst)), "l"(src), "r"(src_size));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Conflict-free 64-byte row swizzle for ldmatrix.m8n8.x4 (4 x 16B chunks per row).
__device__ __forceinline__ int swa4(int rr, int lb) {
    return (rr << 6) + (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Native SM120 mxf4nvf4 2X block-scaled m16n8k64 MMA (E2M1 x E2M1 -> FP32, UE8M0 scale per 32 values).
// KS == 0 selects bytes [1:0] (bid=0, k = 0..63), KS == 1 selects bytes [3:2] (bid=2, k = 64..127).
template <int KS>
__device__ __forceinline__ void mma_mxfp4_2x(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                             unsigned sfa, unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short kBid = (unsigned short) (KS * 2);
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void) c; (void) a; (void) b0; (void) b1; (void) sfa; (void) sfb;
#endif
}

// ---------------------------------------------------------------------------------------- E2M1 quantizer

__device__ __forceinline__ uint32_t cvt_e2m1x2_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }"
        : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    auto enc = [](float v) -> uint32_t {
        uint32_t s = v < 0.0f ? 8u : 0u;
        float a = fabsf(v);
        if (a > 6.0f) a = 6.0f;
        uint32_t c = 0u;
        if (a > 5.0f) c = 7u;        // 6.0 (tie 5.0 -> 4.0 even)
        else if (a >= 3.5f) c = 6u;  // 4.0 (tie 3.5 -> 4.0 even)
        else if (a > 2.5f) c = 5u;   // 3.0 (tie 2.5 -> 2.0 even)
        else if (a >= 1.75f) c = 4u; // 2.0 (tie 1.75 -> 2.0 even)
        else if (a > 1.25f) c = 3u;  // 1.5 (tie 1.25 -> 1.0 even)
        else if (a >= 0.75f) c = 2u; // 1.0 (tie 0.75 -> 1.0 even)
        else if (a > 0.25f) c = 1u;  // 0.5 (tie 0.25 -> 0.0 even)
        return s | c;
    };
    return enc(lo) | (enc(hi) << 4);
#endif
}

// One warp quantizes up to 8 x 32-value MXFP4 blocks (256 cols) per iteration; 4 consecutive lanes share one 32-value
// block (tig = 0..3). Each lane loads 4 values from [0..15] and the paired 4 values from [16..31], packs them into
// block_mxfp4 nibble order (low = j, high = j + 16), and writes one coalesced uint32_t.
__global__ void quantize_mxfp4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int64_t r = (int64_t) blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int tig = lane & 3;
    const int blk_in_warp = lane >> 2;   // 0..7
    const int nblk = (int) (cols >> 5);  // 32-value blocks per row
    const int blk = (int) blockIdx.y * ((blockDim.x >> 5) * 8) + (int) (threadIdx.x >> 5) * 8 + blk_in_warp;
    if (r >= rows || blk >= nblk) return;

    const int col0 = (blk << 5) + (tig << 2);
    const float4 lo = *reinterpret_cast<const float4*>(x + r * ld + col0);
    const float4 hi = *reinterpret_cast<const float4*>(x + r * ld + col0 + 16);

    float amax = fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 6.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u)
                       : (sb < 254u ? __uint_as_float((uint32_t) (254 - sb) << 23) : __uint_as_float(0x00400000u));
    }

    const uint32_t b0 = cvt_e2m1x2_pair(lo.x * inv, hi.x * inv);
    const uint32_t b1 = cvt_e2m1x2_pair(lo.y * inv, hi.y * inv);
    const uint32_t b2 = cvt_e2m1x2_pair(lo.z * inv, hi.z * inv);
    const uint32_t b3 = cvt_e2m1x2_pair(lo.w * inv, hi.w * inv);
    *reinterpret_cast<uint32_t*>(codes + r * (cols >> 1) + (blk << 4) + (tig << 2)) =
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (tig == 0) scales[r * nblk + blk] = sb;
}

// ---------------------------------------------------------------------------------------- W4A4 GEMM

struct GemmArgsW4A4 {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, row_tiles;
    uint8_t* mx_codes;
    uint8_t* mx_scales;
    float relu2_cap;
};

struct CmRegs {
    uint4 a, b, sc;
};

template <bool TAIL_K64>
__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w_src, int64_t w_rows, int kt, int nkt, int rb) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * kB4Block, cstride = (size_t) w_rows / 2;
    const bool partial = TAIL_K64 && (kt == nkt - 1);
    if (!partial || gi < 2) {
        const uint8_t* col = w_src + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + (size_t) rb * 64 + part * 16;
        r.a = __ldg(reinterpret_cast<const uint4*>(col + (size_t) m * cstride));
        r.b = __ldg(reinterpret_cast<const uint4*>(col + (size_t) (m + 16) * cstride));
    }
    if (t < 32 && (!partial || (t >> 3) < 2))
        r.sc = __ldg(reinterpret_cast<const uint4*>(w_src + (size_t) (kt * 4 + (t >> 3)) * gbytes + (size_t) rb * kBR +
                                                    (t & 7) * 16));
}

template <bool TAIL_K64>
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs, int kt, int nkt) {
    constexpr int BRow = brow_for<true>();
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const bool partial = TAIL_K64 && (kt == nkt - 1);
    if (!partial || gi < 2) {
        uint8_t* dst = bs + ((part >> 1) * 64 + (part & 1) * 16) * BRow + gi * kB4Block + 1 + m;
        const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
            const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                dst[(4 * w + q) * BRow] = (uint8_t) (lo >> (8 * q));
                dst[(32 + 4 * w + q) * BRow] = (uint8_t) (hi >> (8 * q));
            }
        }
    }
    if (t < 32 && (!partial || (t >> 3) < 2)) {
        const uint32_t S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        uint8_t* sd = bs + (t & 7) * 16 * BRow + (t >> 3) * kB4Block;
#pragma unroll
        for (int p = 0; p < 16; ++p) sd[p * BRow] = (uint8_t) (S[p >> 2] >> (8 * (p & 3)));
    }
}

template <bool GATHER, bool CM, bool TAIL_K64>
__device__ __forceinline__ void load_stage(int stage, int kt, int nkt, uint8_t* smem, const int32_t* tok_s,
                                           int ntiles, int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           const uint8_t* w_end, size_t row_bytes, int rb, int row_tiles) {
    constexpr int NS = ns_for<CM>();
    constexpr int BRow = brow_for<CM>();
    constexpr int BStage = bstage_for<CM>();
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + NS * kAStage + stage * BStage;
    const int n_rows = ntiles * kTileTokens;
    const bool partial = TAIL_K64 && (kt == nkt - 1);
    const int a_row_bytes = w_cols >> 1;
    const int s_row_bytes = w_cols >> 5;
    const int q_cnt = partial ? 2 : 4;

    for (int i = threadIdx.x; i < n_rows * q_cnt; i += kThreads) {
        const int r = partial ? (i >> 1) : (i >> 2);
        const int q = partial ? (i & 1) : (i & 3);
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa4(r, q << 4),
                   a_codes + (size_t) src_row * (size_t) a_row_bytes + (size_t) kt * kACodeRow + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        const uint8_t* sp = a_scales + (size_t) src_row * (size_t) s_row_bytes + (size_t) kt * 4;
        if constexpr (TAIL_K64) {
            // When w_cols % 128 == 64, s_row_bytes is 2 (mod 4), so copy as 2 x uint16_t (16-bit safe).
            uint16_t* dp = reinterpret_cast<uint16_t*>(as + kACodeBytes + r * 4);
            dp[0] = *reinterpret_cast<const uint16_t*>(sp);
            dp[1] = partial ? 0u : *reinterpret_cast<const uint16_t*>(sp + 2);
        } else {
            cp_async4(as + kACodeBytes + r * 4, sp);
        }
    }
    if constexpr (!CM) {
        if constexpr (TAIL_K64) {
            const int n_u16 = partial ? kB4Block : (kB4Row / 2);
            for (int i = threadIdx.x; i < kBR * n_u16; i += kThreads) {
                const int row = i / n_u16, h = i - row * n_u16;
                *reinterpret_cast<uint16_t*>(bs + row * BRow + 2 * h) =
                    *reinterpret_cast<const uint16_t*>(w_src + (size_t) (rb * kBR + row) * row_bytes +
                                                       (size_t) kt * kB4Row + 2 * h);
            }
        } else if (rb < row_tiles - 1 || kt < nkt - 1) {
            // CTA-uniform fast path: 5 x 16B cp.async16 (.cg) per row, zero branch divergence.
            for (int i = threadIdx.x; i < kBR * 5; i += kThreads) {
                const int row = i / 5, part = i - row * 5;
                const uint8_t* src = w_src + (size_t) (rb * kBR + row) * row_bytes + (size_t) kt * kB4Row;
                const uint8_t* src_al =
                    reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15u);
                cp_async16(bs + row * BRow + part * 16, src_al + part * 16);
            }
        } else {
            for (int i = threadIdx.x; i < kBR * 5; i += kThreads) {
                const int row = i / 5, part = i - row * 5;
                const uint8_t* src = w_src + (size_t) (rb * kBR + row) * row_bytes + (size_t) kt * kB4Row;
                const uint8_t* src_al =
                    reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15u);
                const uint8_t* sp = src_al + part * 16;
                uint8_t* dp = bs + row * BRow + part * 16;
                const ptrdiff_t avail = w_end - sp;
                cp_async16_z(dp, sp, avail >= 16 ? 16 : (int) avail);
            }
        }
    }
}

template <bool GATHER, bool CM, bool TAIL_K64>
__global__ __launch_bounds__(kThreads, 2) void gemm_w4a4_kernel(const GemmArgsW4A4 a) {
    constexpr int MT = kTileTokens / 16;   // 3
    constexpr int NS = ns_for<CM>();
    constexpr int BRow = brow_for<CM>();
    constexpr int BStage = bstage_for<CM>();
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int rt = a.row_tiles;
    const int key = (int) blockIdx.x;
    if (key >= a.blk_off[a.n] * rt) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] * rt <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int nb = a.blk_off[j + 1] - a.blk_off[j];
    const int local = key - a.blk_off[j] * rt;
    const int rb = local / nb;
    const int tp = local - rb * nb;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = (a.w_cols + kBK - 1) / kBK;
    const size_t row_bytes = (size_t) (a.w_cols >> 5) * kB4Block;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int64_t w_rows_all = (int64_t) a.row_tiles * kBR;
    const uint8_t* w_end = w_src + (size_t) w_rows_all * row_bytes;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = warp_n * 32 + r * 8 + group;
        const uint8_t* base_row = w_src + (size_t) (rb * kBR + sr) * row_bytes;
        b_base_mod16[r] = (CM || TAIL_K64) ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mt_live[mt] = first + warp_m * kTileTokens + mt * 16 < cnt;

    float acc[MT][4][4] = {};
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, CM, TAIL_K64>(s0, s0, nkt, smem, tok_s, ntiles, brow0, cnt, first,
                                             a.a_codes, a.a_scales, a.w_cols, w_src, w_end, row_bytes, rb, a.row_tiles);
        cp_commit();
    }

    CmRegs cm;
    if constexpr (CM) {
        cm_load<TAIL_K64>(cm, w_src, w_rows_all, 0, nkt, rb);
        cm_store<TAIL_K64>(cm, smem + NS * kAStage, 0, nkt);
    }

    for (int kt = 0; kt < nkt; ++kt) {
        if constexpr (CM) {
            if (kt + 1 < nkt) cm_load<TAIL_K64>(cm, w_src, w_rows_all, kt + 1, nkt, rb);
        }
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, CM, TAIL_K64>((kt + NS - 1) % NS, kt + NS - 1, nkt, smem, tok_s, ntiles, brow0, cnt,
                                             first, a.a_codes, a.a_scales, a.w_cols, w_src, w_end, row_bytes, rb,
                                             a.row_tiles);
        cp_commit();
        cp_wait<NS - 1>();
        __syncthreads();

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = smem + NS * kAStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);
            const bool partial = TAIL_K64 && (kt == nkt - 1);

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * kTileTokens + mt * 16 + sfa_row];

                unsigned sfb[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = warp_n * 32 + r * 8 + group;
                    const int pad = (CM || TAIL_K64) ? 0 : (int) ((b_base_mod16[r] + (unsigned) (kt << 2)) & 15u);
                    const uint8_t* p = bs + sr * BRow + pad;
                    bp[r] = p;
                    unsigned v = (unsigned) p[0] | ((unsigned) p[kB4Block] << 8);
                    if (!partial)
                        v |= ((unsigned) p[2 * kB4Block] << 16) | ((unsigned) p[3 * kB4Block] << 24);
                    sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                }

                auto step = [&]<int KS>() {
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa4(warp_m * kTileTokens + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        // Read raw 17-byte blocks KS*2 and KS*2+1 (16 B each, offset 1 mod 17) via funnelshift.
                        constexpr int kOff0 = ((KS * 2) * kB4Block + 1) & 3;
                        constexpr int kOff1 = ((KS * 2 + 1) * kB4Block + 1) & 3;
                        const uint32_t* w0 =
                            reinterpret_cast<const uint32_t*>(bp[r] + (KS * 2) * kB4Block + 1 - kOff0 + 4 * tig);
                        const uint32_t* w1 =
                            reinterpret_cast<const uint32_t*>(bp[r] + (KS * 2 + 1) * kB4Block + 1 - kOff1 + 4 * tig);
                        const unsigned b0 = kOff0 ? __funnelshift_r(w0[0], w0[1], 8 * kOff0) : w0[0];
                        const unsigned b1 = kOff1 ? __funnelshift_r(w1[0], w1[1], 8 * kOff1) : w1[0];
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_mxfp4_2x<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                    }
                };
                step.template operator()<0>();
                if (!partial) step.template operator()<1>();
            };

            if (mt_live[2]) compute.template operator()<3>();
            else if (mt_live[1]) compute.template operator()<2>();
            else compute.template operator()<1>();
        }
        if constexpr (CM) {
            if (kt + 1 < nkt) cm_store<TAIL_K64>(cm, smem + NS * kAStage + ((kt + 1) % NS) * BStage, kt + 1, nkt);
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * kTileTokens + group;
    if (a.mx_codes) {
        const float cap = a.relu2_cap, inv_cap = 1.0f / cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float x = acc[mt][r][2 * h + e];
                        const float c = x > 0.0f ? cap * fast_tanh(x * inv_cap) : 0.0f;
                        v[2 * r + e] = c * c;
                        amax = fmaxf(amax, v[2 * r + e]);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (!row_live) continue;
                uint8_t sb = 0u;
                float inv = 0.0f;
                if (amax > 0.0f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                    e = max(-127, min(127, e));
                    sb = (uint8_t) (e + 127);
                    inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                }
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row = a.mx_codes + out_row * F + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

inline void ck_err(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp4 w4a4: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void run_w4a4(const Product& p, void* stream) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn, int bytes) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp4 w4a4: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_w4a4_kernel<true, false, false>, kSmemBytes);
        opt(gemm_w4a4_kernel<false, false, false>, kSmemBytes);
        opt(gemm_w4a4_kernel<true, true, false>, kSmemBytesCM);
        opt(gemm_w4a4_kernel<false, true, false>, kSmemBytesCM);
        opt(gemm_w4a4_kernel<true, false, true>, kSmemBytes);
        opt(gemm_w4a4_kernel<false, false, true>, kSmemBytes);
        opt(gemm_w4a4_kernel<true, true, true>, kSmemBytesCM);
        opt(gemm_w4a4_kernel<false, true, true>, kSmemBytesCM);
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgsW4A4 a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off_fp4(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.row_tiles = (int) (p.w_rows / kBR);
    if (p.relu2_act) {
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + scale_off(p.relu2_rows, p.w_rows);
        a.relu2_cap = p.relu2_cap;
    }
    const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
    const bool tail64 = (p.w_cols & 64) != 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (!tail64) {
        if (p.colmajor_w4) {
            if (p.ids) gemm_w4a4_kernel<true, true, false><<<wgrid, kThreads, kSmemBytesCM, s>>>(a);
            else       gemm_w4a4_kernel<false, true, false><<<wgrid, kThreads, kSmemBytesCM, s>>>(a);
        } else if (p.ids) {
            gemm_w4a4_kernel<true, false, false><<<wgrid, kThreads, kSmemBytes, s>>>(a);
        } else {
            gemm_w4a4_kernel<false, false, false><<<wgrid, kThreads, kSmemBytes, s>>>(a);
        }
    } else {
        if (p.colmajor_w4) {
            if (p.ids) gemm_w4a4_kernel<true, true, true><<<wgrid, kThreads, kSmemBytesCM, s>>>(a);
            else       gemm_w4a4_kernel<false, true, true><<<wgrid, kThreads, kSmemBytesCM, s>>>(a);
        } else if (p.ids) {
            gemm_w4a4_kernel<true, false, true><<<wgrid, kThreads, kSmemBytes, s>>>(a);
        } else {
            gemm_w4a4_kernel<false, false, true><<<wgrid, kThreads, kSmemBytes, s>>>(a);
        }
    }
    ck_err("run");
}

}  // namespace basalt::prefill::mxfp8::w4a4
