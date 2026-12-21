// src/kernels/cuda/exl3_band_mul1.cuh - fused multi-rate EXL3 mul1 kernels for exl3_expert_grouped_v8.
// Adapts the cp.async.cg band-pair design of exl3_band_pair.cuh to EXL3 mul1's output-major [OT][IT][tile] layout:
//  - `exl3_mul1_bands_v8_kernel<NWARP>`: processes contiguous band pairs (2k, 2k+1) in one block using a 2-stage
//    cp.async.cg + L2::evict_first pipeline into warp-private SMEM (<= 4 tiles per band x 2 bands x 64 B/tile <= 1024 B/stage
//    for 2K <= 8), reusing transformed activations 2x across both bands with zero register spills (STACK:0).
//    Unrolls wide (nc=5..8) loops with activation prefetches ahead of cp_async_wait and interleaves t0/t1 SMEM loads.
//  - `exl3_mul1_rows_v8_kernel<NWARP>`: single-band fallback for small grids (< 512 band-pair blocks) so all
//    active EXL3 mul1 rate buckets still fuse into a single launch with block-uniform rate dispatch.
// Bit-exact with exl3_rows_kernel<K2, 0, NWARP> (same NWARP, same tile order, same block accumulation order).
#pragma once

#include "exl3_band_pair.cuh"

namespace basalt::kernels {
namespace {

constexpr int kMaxMul1V8Buckets = 11;

struct Mul1V8Bucket {
    int32_t off, end, idx_off, k2;
    size_t up_off;
};

struct Mul1V8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out, total_groups, n_buckets;
    Mul1V8Bucket buckets[kMaxMul1V8Buckets];
};

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async_cg_16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void) pol;
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

__device__ __forceinline__ void mul1_frag_from_states(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
    const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
    constexpr int kStep[4] = {0, 4, 2, 6};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
        const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
        a[r] = *(const uint32_t*) &w;
    }
}

template<int K2>
struct FastMul1LaneWin {
    static constexpr int W = 4 * K2;
    static constexpr int kind = LaneWin<K2, 0>::kind;
    static constexpr int NW = LaneWin<K2, 0>::NW;
    int idx[NW];
    int sh[kind];
    __device__ __forceinline__ explicit FastMul1LaneWin(int lane) {
        const int e0 = 4 * lane * K2;
#pragma unroll
        for (int g = 0; g < kind; ++g) {
            const int e = e0 + (kind == 1 ? step_end(K2, 7) : step_end(K2, 4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            idx[2 * g] = hi;
            idx[2 * g + 1] = m1;
        }
    }
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return LaneWin<K2, 0>::field16(v, o);
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i] = ext16(v, step_end(K2, 7) - step_end(K2, i));
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
#pragma unroll
                for (int i = 0; i < 4; ++i) st[4 * g + i] = ext16(v, step_end(K2, 4 * g + 3) - step_end(K2, 4 * g + i));
            }
        }
    }
};

struct DynMul1LaneWin2 {
    int idx[4], sh[2], d0[4], d1[4];
    __device__ __forceinline__ DynMul1LaneWin2(int lane, int k2) {
        const int W = 4 * k2, e0 = 4 * lane * k2;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int end_g = step_end(k2, 4 * g + 3), e = e0 + end_g;
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            idx[2 * g] = hi;
            idx[2 * g + 1] = m1;
            int* d = (g == 0) ? d0 : d1;
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i] = end_g - step_end(k2, 4 * g + i);
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[4], uint32_t (&a)[4]) const {
        uint32_t st[8];
        const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
        const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { st[i] = (v0 >> d0[i]) & 0xffffu; st[4 + i] = (v1 >> d1[i]) & 0xffffu; }
        mul1_frag_from_states(st, a);
    }
};

__device__ __forceinline__ void issue_mul1_pair_half_ef(uint32_t* dst, const uint32_t* tiles0, const uint32_t* tiles1,
                                                        int k2, int hidx, int lane, uint64_t pol) {
    const int n4 = 4 * k2;
    const size_t woff = (size_t) hidx * (size_t) (16 * k2);
    if (lane < n4) {
        cp_async_cg_16_ef(((uint4*) dst) + lane, ((const uint4*) (tiles0 + woff)) + lane, pol);
        cp_async_cg_16_ef(((uint4*) (dst + 16 * k2)) + lane, ((const uint4*) (tiles1 + woff)) + lane, pol);
    }
    cp_async_commit();
}

template<int K2>
__device__ __forceinline__ void mul1_pair_cpasync_narrow_v2(
    const uint32_t* __restrict__ tiles0, const uint32_t* __restrict__ tiles1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0, uint64_t pol) {
    constexpr int W = 4 * K2, n4 = 4 * K2;
    using LW = FastMul1LaneWin<K2>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rh1[4] = {0.f, 0.f, 0.f, 0.f};
    if (b0 < b1) {
        if (!preloaded_stage0) {
            const size_t woff = (size_t) (2 * b0) * (size_t) (16 * K2);
            if (lane < n4) {
                cp_async_cg_16_ef(((uint4*) wsmem[0]) + lane, ((const uint4*) (tiles0 + woff)) + lane, pol);
                cp_async_cg_16_ef(((uint4*) (wsmem[0] + 16 * K2)) + lane, ((const uint4*) (tiles1 + woff)) + lane, pol);
            }
            cp_async_commit();
        }
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) {
                    const size_t woff = (size_t) (2 * b + half + 1) * (size_t) (16 * K2);
                    uint32_t* dst = wsmem[stage ^ 1];
                    if (lane < n4) {
                        cp_async_cg_16_ef(((uint4*) dst) + lane, ((const uint4*) (tiles0 + woff)) + lane, pol);
                        cp_async_cg_16_ef(((uint4*) (dst + 16 * K2)) + lane, ((const uint4*) (tiles1 + woff)) + lane, pol);
                    }
                    cp_async_commit();
                }
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur0 = wsmem[stage];
                const uint32_t* cur1 = cur0 + 16 * K2;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur0 + i * W;
                    const uint32_t* t1 = cur1 + i * W;
                    uint32_t w0[LW::NW], w1[LW::NW], st0[8], st1[8], a0[4], a1[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) {
                        w0[j] = t0[lw.idx[j]];
                        w1[j] = t1[lw.idx[j]];
                    }
                    lw.states(w0, st0);
                    mul1_frag_from_states(st0, a0);
                    mma16816(dh0, a0, h[i].x, h[i].y);
                    lw.states(w1, st1);
                    mul1_frag_from_states(st1, a1);
                    mma16816(dh1, a1, h[i].x, h[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) { part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2]; part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2]; }
    if (ec1 < nc) { part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3]; part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3]; }
}

template<int K2>
__device__ __forceinline__ void mul1_pair_cpasync_wide_v2(
    const uint32_t* __restrict__ tiles0, const uint32_t* __restrict__ tiles1,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0, uint64_t pol) {
    constexpr int W = 4 * K2, n4 = 4 * K2;
    using LW = FastMul1LaneWin<K2>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float run0[4] = {0.f, 0.f, 0.f, 0.f}, run1[4] = {0.f, 0.f, 0.f, 0.f};
    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) { p0[j * 32 + lane] = 0.f; p1[j * 32 + lane] = 0.f; }
        if (!preloaded_stage0) {
            const size_t woff = (size_t) (2 * b0) * (size_t) (16 * K2);
            if (lane < n4) {
                cp_async_cg_16_ef(((uint4*) wsmem[0]) + lane, ((const uint4*) (tiles0 + woff)) + lane, pol);
                cp_async_cg_16_ef(((uint4*) (wsmem[0] + 16 * K2)) + lane, ((const uint4*) (tiles1 + woff)) + lane, pol);
            }
            cp_async_commit();
        }
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f}, dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) {
                    const size_t woff = (size_t) (2 * b + half + 1) * (size_t) (16 * K2);
                    uint32_t* dst = wsmem[stage ^ 1];
                    if (lane < n4) {
                        cp_async_cg_16_ef(((uint4*) dst) + lane, ((const uint4*) (tiles0 + woff)) + lane, pol);
                        cp_async_cg_16_ef(((uint4*) (dst + 16 * K2)) + lane, ((const uint4*) (tiles1 + woff)) + lane, pol);
                    }
                    cp_async_commit();
                }
                uint2 hv[4], lv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hv[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    lv[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur0 = wsmem[stage];
                const uint32_t* cur1 = cur0 + 16 * K2;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur0 + i * W;
                    const uint32_t* t1 = cur1 + i * W;
                    uint32_t w0[LW::NW], w1[LW::NW], st[8], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) { w0[j] = t0[lw.idx[j]]; w1[j] = t1[lw.idx[j]]; }
                    lw.states(w0, st);
                    mul1_frag_from_states(st, a);
                    mma16816(dh0, a, hv[i].x, hv[i].y);
                    mma16816(dl0, a, lv[i].x, lv[i].y);
                    lw.states(w1, st);
                    mul1_frag_from_states(st, a);
                    mma16816(dh1, a, hv[i].x, hv[i].y);
                    mma16816(dl1, a, lv[i].x, lv[i].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(x.inv + inv_off0 + b), s1 = __ldg(x.inv + inv_off1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { run0[j] = rh0[j] + rl0[j]; run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane]; }
        __syncwarp();
    }
    if (ec0 < nc) { part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2]; part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2]; }
    if (ec1 < nc) { part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3]; part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3]; }
}

template<bool NARROW>
__device__ __forceinline__ void mul1_pair_cpasync_dyn2_v2(
    const uint32_t* __restrict__ tiles0, const uint32_t* __restrict__ tiles1, int k2,
    int b0, int b1, const ActRef& x, size_t row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[256], int lane, bool preloaded_stage0, uint64_t pol) {
    const int W = 4 * k2;
    const DynMul1LaneWin2 lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float run0[4] = {0.f, 0.f, 0.f, 0.f}, run1[4] = {0.f, 0.f, 0.f, 0.f};
    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rl0[4] = {0.f, 0.f, 0.f, 0.f}, rh1[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0]; float* p1 = &part1[0][0];
        if constexpr (!NARROW) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { p0[j * 32 + lane] = 0.f; p1[j * 32 + lane] = 0.f; }
        }
        if (!preloaded_stage0) issue_mul1_pair_half_ef(wsmem[0], tiles0, tiles1, k2, 2 * b0, lane, pol);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f}, dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f}, dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_mul1_pair_half_ef(wsmem[stage ^ 1], tiles0, tiles1, k2, 2 * b + half + 1, lane, pol);
                if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur0 = wsmem[stage]; const uint32_t* cur1 = cur0 + 16 * k2;
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    uint2 lv;
                    if constexpr (!NARROW) lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    uint32_t w0[4], a[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) w0[j] = cur0[i * W + lw.idx[j]];
                    lw.frag(w0, a); mma16816(dh0, a, hv.x, hv.y);
                    if constexpr (!NARROW) mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                    for (int j = 0; j < 4; ++j) w0[j] = cur1[i * W + lw.idx[j]];
                    lw.frag(w0, a); mma16816(dh1, a, hv.x, hv.y);
                    if constexpr (!NARROW) mma16816(dl1, a, lv.x, lv.y);
                }
                __syncwarp(); stage ^= 1;
            }
            const float s0 = __ldg(x.inv + inv_off0 + b), s1 = __ldg(x.inv + inv_off1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                if constexpr (NARROW) rh1[j] = fmaf(dh1[j], sc, rh1[j]);
                else { rl0[j] = fmaf(dl0[j], sc, rl0[j]); p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]); p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]); }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh0[j], 2) : rl0[j]);
            run1[j] = NARROW ? (rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2)) : (p0[j * 32 + lane] + p1[j * 32 + lane]);
        }
        if constexpr (!NARROW) __syncwarp();
    }
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2]; part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2]; }
    if (ec1 < nc) { part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3]; part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3]; }
}

template<int NWARP, bool STATIC_ONLY = false>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 8 ? 3 : 4)
exl3_mul1_bands_v8_kernel(Mul1V8Args a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    const uint64_t pol = l2_evict_first_policy();
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const Mul1V8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int k20 = bk0.k2;
            const size_t band_w = (size_t) kt_n * (size_t) (4 * k20);
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) + (size_t) (2 * pb) * band_w;
            issue_mul1_pair_half_ef(wsmem[warp][0], t0, t0 + band_w, k20, 2 * b0, lane, pol);
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const Mul1V8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int k2 = bk.k2;
        const size_t band_w = (size_t) kt_n * (size_t) (4 * k2);
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const uint32_t* tiles0 = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + (size_t) (2 * pb) * band_w;
        const uint32_t* tiles1 = tiles0 + band_w;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            if (nc <= 4) {
                switch (k2) {
                    case 2: mul1_pair_cpasync_narrow_v2<2>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 3: mul1_pair_cpasync_narrow_v2<3>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 4: mul1_pair_cpasync_narrow_v2<4>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 5: mul1_pair_cpasync_narrow_v2<5>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    default:
                        if constexpr (!STATIC_ONLY)
                            mul1_pair_cpasync_dyn2_v2<true>(tiles0, tiles1, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol);
                        break;
                }
            } else {
                switch (k2) {
                    case 2: mul1_pair_cpasync_wide_v2<2>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 3: mul1_pair_cpasync_wide_v2<3>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 4: mul1_pair_cpasync_wide_v2<4>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    case 5: mul1_pair_cpasync_wide_v2<5>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol); break;
                    default:
                        if constexpr (!STATIC_ONLY)
                            mul1_pair_cpasync_dyn2_v2<false>(tiles0, tiles1, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre, pol);
                        break;
                }
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

// Single-band multi-rate EXL3 mul1 fallback for small grids (< 512 band-pair blocks).
template<int K2, bool NARROW>
__device__ __forceinline__ void mul1_band_rows_static(const uint32_t* __restrict__ tiles, int b0, int b1,
                                                      const ActRef& x, size_t row0, int nc, int n_in,
                                                      float (*part)[16], int lane) {
    band_rows<K2, 0, NARROW>(tiles, b0, b1, x, row0, nc, n_in, part, lane);
}

template<bool NARROW>
__device__ __forceinline__ void mul1_band_rows_dyn2(const uint32_t* __restrict__ tiles, int k2, int b0, int b1,
                                                    const ActRef& x, size_t row0, int nc, int n_in,
                                                    float (*part)[16], int lane) {
    const int W = 4 * k2;
    const DynMul1LaneWin2 lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) W;
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            uint32_t w[4], a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = __ldg(tb + (size_t) i * (size_t) W + lw.idx[j]);
            const uint2 hv = __ldg(xh + 32 * b + 4 * i);
            lw.frag(w, a);
            mma16816(dh, a, hv.x, hv.y);
            if constexpr (!NARROW) {
                const uint2 lv = __ldg(xl + 32 * b + 4 * i);
                mma16816(dl, a, lv.x, lv.y);
            }
        }
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 5 ? 6 : (NWARP == 6 ? 5 : 4))
exl3_mul1_rows_v8_kernel(Mul1V8Args a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    if ((int) blockIdx.y < a.total_groups) {
        int bi0 = 0;
        while (bi0 + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[bi0].end) ++bi0;
        const Mul1V8Bucket& bk0 = a.buckets[bi0];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
        const size_t bw = (size_t) kt_n * (size_t) (4 * bk0.k2);
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) + (size_t) band * bw * 4;
        for (int o = 128 * threadIdx.x; o < (int) (bw * 4); o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const Mul1V8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int k2 = bk.k2;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) +
                                (size_t) band * (size_t) kt_n * (size_t) (4 * k2);
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            if (nc <= 4) {
                switch (k2) {
                    case 2: mul1_band_rows_static<2, true>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 3: mul1_band_rows_static<3, true>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 4: mul1_band_rows_static<4, true>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 5: mul1_band_rows_static<5, true>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    default: mul1_band_rows_dyn2<true>(tiles, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                }
            } else {
                switch (k2) {
                    case 2: mul1_band_rows_static<2, false>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 3: mul1_band_rows_static<3, false>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 4: mul1_band_rows_static<4, false>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    case 5: mul1_band_rows_static<5, false>(tiles, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                    default: mul1_band_rows_dyn2<false>(tiles, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], lane); break;
                }
            }
            __syncthreads();
            if (threadIdx.x < 16 * nc) {
                const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
                float v = part[0][c][o];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
                om[(size_t) (e + c) * a.n_out + 16 * band + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

struct Mul1DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_exp;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out, is_down;
};

// Device-side expert grouping (supports arbitrary pairs <= 256; matches dspark_moe_group live semantics).
__global__ void __launch_bounds__(32)
exl3_mul1_dev_plan_kernel(const unsigned long long* __restrict__ expert_ptrs, int n_experts,
                          const int32_t* __restrict__ ids, int pairs, int k_used,
                          const int32_t* __restrict__ live, int live_stride,
                          unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                          int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst,
                          int32_t* __restrict__ ent_tok, int32_t* __restrict__ ent_exp) {
    if (threadIdx.x != 0) return;
    int ng = 0, ne = 0;
    int32_t grp_id[256];
    for (int p = 0; p < pairs; ++p) {
        bool is_live = true;
        if (live) {
            const int t = p / k_used;
            const int lim = live_stride > 0 ? live[t / live_stride] : *live;
            const int loc = live_stride > 0 ? (t % live_stride) : t;
            is_live = loc < lim;
        }
        const int ex = is_live ? ids[p] : -1;
        if (ex < 0 || ex >= n_experts) {
            ent_exp[p] = -1;
            continue;
        }
        ent_exp[p] = ex;
        bool seen = false;
        for (int g = 0; g < ng; ++g)
            if (grp_id[g] == ex) { seen = true; break; }
        if (!seen) {
            grp_id[ng] = ex;
            grp_ptr[ng] = expert_ptrs[ex];
            ++ng;
        }
    }
    for (int g = 0; g < ng; ++g) {
        grp_start[g] = ne;
        const int ex = grp_id[g];
        for (int p = 0; p < pairs; ++p) {
            if (ent_exp[p] == ex) {
                ent_dst[ne] = p;
                ent_tok[ne] = p / k_used;
                ++ne;
            }
        }
    }
    grp_start[ng] = ne;
    *n_groups = ng;
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 8 ? 3 : 4)
exl3_mul1_bands_v8_dev_kernel(Mul1DevArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    const uint64_t pol = l2_evict_first_policy();
    pdl_launch_dependents();
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_exp[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& ds = a.descs[ex];
        const int k2 = (int) (a.is_down ? ds.d_n : ds.gu_n);
        const size_t band_w = (size_t) kt_n * (size_t) (4 * k2);
        const size_t moff = a.is_down ? (size_t) ds.down_off : (size_t) m * (size_t) ds.up_off;
        const uint32_t* tiles0 = (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) (2 * pb) * band_w;
        const uint32_t* tiles1 = tiles0 + band_w;
        const bool more_groups = g + (int) gridDim.y < ng;
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            if (nc <= 4) {
                switch (k2) {
                    case 2: mul1_pair_cpasync_narrow_v2<2>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 3: mul1_pair_cpasync_narrow_v2<3>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 4: mul1_pair_cpasync_narrow_v2<4>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 5: mul1_pair_cpasync_narrow_v2<5>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    default: mul1_pair_cpasync_dyn2_v2<true>(tiles0, tiles1, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                }
            } else {
                switch (k2) {
                    case 2: mul1_pair_cpasync_wide_v2<2>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 3: mul1_pair_cpasync_wide_v2<3>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 4: mul1_pair_cpasync_wide_v2<4>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    case 5: mul1_pair_cpasync_wide_v2<5>(tiles0, tiles1, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                    default: mul1_pair_cpasync_dyn2_v2<false>(tiles0, tiles1, k2, b0, b1, xm, (size_t) e, nc, a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false, pol); break;
                }
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
