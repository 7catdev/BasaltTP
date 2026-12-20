// src/models/mistral5/kernels/prefill_tp2_ops.cu - TP=2 prefill kernels (SM-balanced gdp_scan_prompt_tp2,
// block-scaled FP8 sliced-AR stream_step_fp8_halves and rms_norm_fp8_halves_kshard).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += part[w];
    return tot;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t sb) {
    uint32_t bits = (uint32_t) sb << 23;
    bits = (sb == 0u) ? 0x00400000u : bits;
    bits = (sb == 255u) ? 0u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float fp8_to_f32(uint8_t code, float scale) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr)) * scale;
}

__device__ __forceinline__ float4 fp8x4_to_f32x4(uint32_t packed, float scale) {
    const __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0r));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1r));
    return make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
}

// ---- SM-balanced gdp_scan_prompt_tp2 --------------------------------------------------------------------------------
// Hybrid-producer, batch-staged DeltaProduct prompt scan for TP=2 prefill (sm_120).
// On RTX 5070 Ti (70 SMs, 4 SMSPs/SM):
// - Baseline 6-TMA producer (lane 0 issuing 6 cp.async.bulk/row) hits a per-SM TMA serialization wall (~3.07 ms at
//   rows=14856, heads=12, n=3, independent of warp count).
// - Splitting the producer warp (lane 0: TMA q, lane 1: TMA k, lanes 2..1+RVA: cp.async.cg rec+v) drops TMA ops from
//   6 -> 2/row and cuts producer-only time 3.07 ms -> 1.20 ms (2.56x), fully hidden behind consumer compute.
// - Batching BatchRows=16 rows per mbarrier (Stages=2 double-buffered, 72 KiB SMEM for N=3) cuts mbarrier traffic 16x,
//   and __launch_bounds__(..., 1) + #pragma unroll 8 lets ptxas software-pipeline SMEM loads across rows (0 spills,
//   215 regs): 3.48 ms -> 2.11 ms (1.65x, +44 ms/32L), bit-exact (0.0e+00) for LanesRow=8.
// Supports BlkWarps = 1, 2, 4 (LanesRow=8, RowsWarp=4) and BlkWarps = 8 (LanesRow=16, RowsWarp=2, BlkRows=16).
constexpr int kScanStages = 2;
constexpr int kScanBatchRows = 16;
constexpr int kScanRec = 16;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
}

template <int N, int BlkWarps, int LanesRow>
__global__ void __launch_bounds__((BlkWarps + 1) * 32, 1)
gdp_scan_prompt_tp2_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                           const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                           float* __restrict__ out) {
    constexpr int RowsWarp = 32 / LanesRow;
    constexpr int BlkRows = BlkWarps * RowsWarp;
    constexpr int Chunks = (kGdpK / 4) / LanesRow;
    static_assert(kGdpV % BlkRows == 0 && (kGdpK / 4) % LanesRow == 0, "gdp_scan tiling");
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * BlkRows;
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    constexpr int StageFloats = kScanBatchRows * RS;
    constexpr int RVA = (kScanRec / 4) + N * (BlkRows / 4);
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0 && (2 + RVA) <= 32, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * StageFloats);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const int part = lane & (LanesRow - 1), rl = lane / LanesRow;
    const int h = blockIdx.x / (kGdpV / BlkRows), v0 = (blockIdx.x % (kGdpV / BlkRows)) * BlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 2 + RVA), mbar_init(empty + i, BlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int full_b = rows / kScanBatchRows;
    if (wl == BlkWarps) {
        if (lane >= 2 + RVA) return;
        if (lane < 2) {
            const float* src = (lane == 0) ? (conv + (size_t) h * kGdpK) : (conv + qc + (size_t) h * N * kGdpK);
            const int dst_off = (lane == 0) ? 0 : kGdpK;
            const uint32_t bytes = (lane == 0) ? (kGdpK * 4) : (N * kGdpK * 4);
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (kScanBatchRows * bytes));
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (bn * bytes));
                for (int b = 0; b < bn; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
        } else {
            const int id = lane - 2;
            const float* src;
            int dst_off;
            int64_t stride;
            if (id < kScanRec / 4) {
                src = ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + id * 4;
                dst_off = REC + id * 4;
                stride = ld_ab;
            } else {
                const int vv = id - (kScanRec / 4);
                const int j = vv / (BlkRows / 4), vo = (vv % (BlkRows / 4)) * 4;
                src = conv + qc + kc + ((size_t) h * N + j) * kGdpV + v0 + vo;
                dst_off = VOFF + j * BlkRows + vo;
                stride = cols;
            }
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                for (int b = 0; b < bn; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
        }
        return;
    }
    const int vl = wl * RowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[Chunks * 4];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * LanesRow + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    auto do_row = [&](const float* row, int r) {
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                const float4 k =
                    *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * LanesRow + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = LanesRow / 2; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        constexpr int ScVecs = (N == 4) ? (kScanRec / 4) : 3;
        float sc[ScVecs * 4];
#pragma unroll
        for (int i = 0; i < ScVecs; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * BlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * LanesRow + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
    };
    for (int bi = 0; bi < full_b; ++bi) {
        const int sl = bi % kScanStages;
        mbar_wait(full + sl, (bi / kScanStages) & 1);
        const int r0 = bi * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
#pragma unroll 8
        for (int b = 0; b < kScanBatchRows; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
    if (full_b * kScanBatchRows < rows) {
        const int sl = full_b % kScanStages;
        mbar_wait(full + sl, (full_b / kScanStages) & 1);
        const int r0 = full_b * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
        for (int b = 0; b < rows - r0; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < Chunks; ++c)
        *reinterpret_cast<float4*>(orow + (c * LanesRow + part) * 4) =
            make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// ---- stream_step_fp8_halves -----------------------------------------------------------------------------------------
constexpr int kSplit = 8;
constexpr int kStepThreads = 128;
constexpr int kPer = 4;

struct Fp8StepArgs {
    float* streams;
    const uint8_t *lo_codes, *lo_scales, *hi_codes, *hi_scales;
    const float *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

__global__ void __launch_bounds__(kSplit * kStepThreads) step_fp8_rows_kernel(const Fp8StepArgs a) {
    __shared__ float2 part[kSplit][kStepThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit;
    const int sl = threadIdx.x / kStepThreads, tt = threadIdx.x % kStepThreads;
    const int base = sl * n, h = W >> 1, hs = h >> 5;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kStepThreads;
        if (tt + k * kStepThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            const int hi_i = i - h;
            const uint8_t code = (i < h) ? a.lo_codes[(size_t) r * h + i] : a.hi_codes[(size_t) r * h + hi_i];
            const uint8_t sb =
                (i < h) ? a.lo_scales[(size_t) r * hs + (i >> 5)] : a.hi_scales[(size_t) r * hs + (hi_i >> 5)];
            u = fp8_to_f32(code, ue8m0_to_f32(sb));
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kStepThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kStepThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kStepThreads >= n) break;
            const int i = base + tt + k * kStepThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            if (rd.out_bf16) rd.out_bf16[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        }
    }
}

// Vectorized 4-wide (float4 / uint32_t FP8x4) stream_step_fp8_halves fast path for prefill (out_q == nullptr,
// width <= 4096, width % 64 == 0): 1 thread per 4 elements (768 threads for W=3072), 1 __syncthreads(), 128-bit R/W.
__global__ void __launch_bounds__(1024) step_fp8_rows_v4_kernel(const Fp8StepArgs a) {
    __shared__ float2 part[32];
    __shared__ float2 tot;
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, nv = W >> 2;
    const int tid = threadIdx.x;
    const int i = tid << 2, h = W >> 1, hs = h >> 5;
    float4* x = reinterpret_cast<float4*>(a.streams + (size_t) r * kStreams * W);
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    if (a.write) {
        const bool is_lo = (i < h);
        const int li = is_lo ? i : (i - h);
        const uint8_t* cp = is_lo ? (a.lo_codes + (size_t) r * h + li) : (a.hi_codes + (size_t) r * h + li);
        const uint8_t sb =
            is_lo ? a.lo_scales[(size_t) r * hs + (li >> 5)] : a.hi_scales[(size_t) r * hs + (li >> 5)];
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(cp);
        u = fp8x4_to_f32x4(packed, ue8m0_to_f32(sb));
    }
    float4 xv[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float4 v = x[(size_t) s * nv + tid];
        if (a.write) {
            v.x = v.x * ret[s] + u.x * wr[s];
            v.y = v.y * ret[s] + u.y * wr[s];
            v.z = v.z * ret[s] + u.z * wr[s];
            v.w = v.w * ret[s] + u.w * wr[s];
            x[(size_t) s * nv + tid] = v;
        }
        xv[s] = v;
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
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
            ss[j] = t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
        } else {
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
    }
    if ((tid & 31) == 0) part[tid >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tid == 0) {
        float2 t = make_float2(0.f, 0.f);
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t.x += part[w].x, t.y += part[w].y;
        tot = t;
    }
    __syncthreads();
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4 nrm = reinterpret_cast<const float4*>(rd.norm)[tid];
        const float4 y = make_float4(ov[j].x * inv[j] * nrm.x, ov[j].y * inv[j] * nrm.y,
                                     ov[j].z * inv[j] * nrm.z, ov[j].w * inv[j] * nrm.w);
        if (rd.out) reinterpret_cast<float4*>(rd.out + (size_t) r * W)[tid] = y;
        if (rd.out_bf16) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(y.x, y.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(y.z, y.w);
            ushort4 p4;
            p4.x = __bfloat16_as_ushort(b0.x);
            p4.y = __bfloat16_as_ushort(b0.y);
            p4.z = __bfloat16_as_ushort(b1.x);
            p4.w = __bfloat16_as_ushort(b1.y);
            reinterpret_cast<ushort4*>(rd.out_bf16 + (size_t) r * W)[tid] = p4;
        }
    }
}

// ---- rms_norm_fp8_halves_kshard -------------------------------------------------------------------------------------
constexpr int kRowThreads = 256;

__global__ void __launch_bounds__(kRowThreads)
rms_norm_fp8_halves_kshard_kernel(const uint8_t* __restrict__ lo_codes, const uint8_t* __restrict__ lo_scales,
                                  const uint8_t* __restrict__ hi_codes, const uint8_t* __restrict__ hi_scales,
                                  const float* __restrict__ norm, int width, int rank, float eps,
                                  uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    const int half = width >> 1, nv = width >> 2, nvh = half >> 2, hs = half >> 5;
    const uint32_t* lc = reinterpret_cast<const uint32_t*>(lo_codes + (size_t) r * half);
    const uint8_t* ls = lo_scales + (size_t) r * hs;
    const uint32_t* hc = reinterpret_cast<const uint32_t*>(hi_codes + (size_t) r * half);
    const uint8_t* hs_p = hi_scales + (size_t) r * hs;
    const float4* nm4 = reinterpret_cast<const float4*>(norm);
    uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + (size_t) r * half);
    auto load_x = [&](int v) -> float4 {
        if (v < nvh) return fp8x4_to_f32x4(lc[v], ue8m0_to_f32(ls[v >> 3]));
        const int hv = v - nvh;
        return fp8x4_to_f32x4(hc[hv], ue8m0_to_f32(hs_p[hv >> 3]));
    };
    auto pack = [](float4 v) -> uint2 {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    };
    float ss = 0.f;
    float4 saved = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int v = tid; v < nv; v += kRowThreads) {
        const float4 x = load_x(v);
        if (v == tid) saved = x;
        ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    const float inv = rsqrtf(block_sum<kRowThreads>(ss) / (float) width + eps);
    const int my0 = rank * nvh, my1 = my0 + nvh;
    for (int v = tid; v < nv; v += kRowThreads) {
        if (v < my0 || v >= my1) continue;
        const float4 x = (v == tid) ? saved : load_x(v);
        const float4 g = nm4[v];
        dst2[v - my0] = pack(make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w));
    }
}

template <int BlkWarps, int LanesRow>
void launch_gdp_scan_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, cudaStream_t st) {
    constexpr int RowsWarp = 32 / LanesRow;
    constexpr int BlkRows = BlkWarps * RowsWarp;
    const dim3 grid((unsigned) (s.heads * (kGdpV / BlkRows)));
    const auto go = [&](auto kernel, int n) {
        const size_t smem =
            (size_t) kScanStages * kScanBatchRows * (kGdpK * (1 + n) + kScanRec + n * BlkRows) * sizeof(float) +
            2 * kScanStages * 8;
        if (smem > 48 * 1024) {
            static int set_smem[16][5] = {};
            int dev = 0;
            cudaGetDevice(&dev);
            const int di = (dev >= 0 && dev < 16) ? dev : 0;
            const int ni = (n >= 1 && n <= 4) ? n : 0;
            if ((int) smem > set_smem[di][ni]) {
                if (const cudaError_t e =
                        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
                    e != cudaSuccess)
                    throw std::runtime_error(std::string("mistral5 gdp_scan_prompt_tp2 smem: ") + cudaGetErrorString(e));
                set_smem[di][ni] = (int) smem;
            }
        }
        bk::launch_pdl(kernel, grid, dim3((BlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
    };
    switch (s.n) {
        case 1: go(gdp_scan_prompt_tp2_kernel<1, BlkWarps, LanesRow>, 1); break;
        case 2: go(gdp_scan_prompt_tp2_kernel<2, BlkWarps, LanesRow>, 2); break;
        case 3: go(gdp_scan_prompt_tp2_kernel<3, BlkWarps, LanesRow>, 3); break;
        case 4: go(gdp_scan_prompt_tp2_kernel<4, BlkWarps, LanesRow>, 4); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt_tp2: 1 to 4 Householder steps");
    }
}

}  // namespace

void gdp_scan_prompt_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    // cp.async.cg requires 16-byte aligned global addresses; fall back to ops.cu baseline for unaligned odd shapes.
    const bool aligned = ((ld_ab & 3) == 0) && (((s.heads * (1 + s.n)) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(conv) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(ab) & 15) == 0);
    if (!aligned) {
        gdp_scan_prompt(conv, ab, ld_ab, state, state_out, rows, s, out, stream);
        return;
    }
    static const int env_warps = []() -> int {
        const char* e = std::getenv("BASALT_M5_GDP_SCAN_WARPS");
        if (!e || !*e) return 0;
        const int v = std::atoi(e);
        return (v == 1 || v == 2 || v == 4 || v == 8) ? v : 0;
    }();
    int bw = env_warps;
    if (bw == 0) {
        // Measured on 2x RTX 5070 Ti (sm_120, 70 SMs): keep <= 1 CTA/SM with 1 consumer warp/SMSP.
        // At heads=12, rows=14856, n=3: bw=4/l=8 (48 CTAs) = 2.11 ms vs bw=8/l=16 = 2.85 ms vs baseline 3.48 ms.
        bw = (s.heads * (kGdpV / 8) <= 70) ? 2 : 4;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (bw == 1) launch_gdp_scan_tp2<1, 8>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    else if (bw == 2) launch_gdp_scan_tp2<2, 8>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    else if (bw == 8) launch_gdp_scan_tp2<8, 16>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    else launch_gdp_scan_tp2<4, 8>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    check("gdp_scan_prompt_tp2");
}

void stream_step_fp8_halves(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                            const uint8_t* hi_scales, const float* write, const float* retain, float max_forget,
                            const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kStepThreads * kPer || n_reads < 0 || n_reads > 2 || !write ||
        !lo_codes || !lo_scales || !hi_codes || !hi_scales) {
        throw std::runtime_error("mistral5 stream_step_fp8_halves: width, reads or update");
    }
    Fp8StepArgs a{streams, lo_codes, lo_scales, hi_codes, hi_scales, write, retain, max_forget, eps, width, n_reads,
                  {}};
    bool any_q = false;
    for (int j = 0; j < n_reads; ++j) {
        a.read[j] = reads[j];
        any_q = any_q || (reads[j].out_q != nullptr);
    }
    static const bool use_v4 = [] {
        const char* e = std::getenv("BASALT_M5_TP_FP8_SCALAR");
        return !(e && e[0] == '1');
    }();
    if (use_v4 && !any_q && width <= 4096 && (width % 64) == 0 && (width / 4) % 32 == 0) {
        bk::launch_pdl(step_fp8_rows_v4_kernel, dim3((unsigned) rows), dim3((unsigned) (width / 4)), 0,
                       (cudaStream_t) stream, a);
    } else {
        bk::launch_pdl(step_fp8_rows_kernel, dim3((unsigned) rows), dim3(kSplit * kStepThreads), 0,
                       (cudaStream_t) stream, a);
    }
    check("stream_step_fp8_halves");
}

void rms_norm_fp8_halves_kshard(const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                                const uint8_t* hi_scales, const float* norm, int rows, int width, int rank, float eps,
                                uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width % 64 != 0 || !lo_codes || !lo_scales || !hi_codes || !hi_scales || !norm || !out_bf16) {
        throw std::runtime_error("mistral5 rms_norm_fp8_halves_kshard: invalid arguments");
    }
    bk::launch_pdl(rms_norm_fp8_halves_kshard_kernel, dim3((unsigned) rows), dim3(kRowThreads), 0,
                   (cudaStream_t) stream, lo_codes, lo_scales, hi_codes, hi_scales, norm, width, rank, eps, out_bf16);
    check("rms_norm_fp8_halves_kshard");
}

namespace {

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- Fused gdp_conv_prep_gram_prompt (TAPS == 4, N == 3) ------------------------------------------------------------
constexpr int kConvGramRows = 16;

template <bool Aligned>
__global__ void __launch_bounds__(kGdpK)
gdp_conv_prep_gram_prompt_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                 const float* __restrict__ state, int cols, int rows, int heads,
                                 float* __restrict__ out, float* __restrict__ in_copy, float* __restrict__ ab,
                                 int64_t ld_ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias) {
    __shared__ __align__(16) float qk_s[2][4][kGdpK];
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int r0 = blockIdx.y * kConvGramRows;
    const int r1 = min(r0 + kConvGramRows, rows);

    if (blockIdx.x >= (unsigned) heads) {
        // V channel CTA: 128 channels/CTA, 4-tap conv + SiLU (no L2-norm).
        const int c = heads * 4 * kGdpK + (int) (blockIdx.x - (unsigned) heads) * kGdpK + tid;
        if (c >= cols) return;
        float wt[4], xs[3];
        if constexpr (Aligned) {
            const float4 wf = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
            wt[0] = wf.x, wt[1] = wf.y, wt[2] = wf.z, wt[3] = wf.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) wt[j] = w[(size_t) c * 4 + j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int tt = r0 - 3 + j;
            xs[j] = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (3 + tt) * cols + c];
        }
        for (int r = r0; r < r1; ++r) {
            const float cur = proj[(size_t) r * ld + c];
            const float acc = wt[0] * xs[0] + wt[1] * xs[1] + wt[2] * xs[2] + wt[3] * cur;
            if (in_copy) in_copy[(size_t) r * cols + c] = cur;
            xs[0] = xs[1], xs[1] = xs[2], xs[2] = cur;
            out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
        }
        return;
    }

    // Q/K + Gram CTA: 4 warps (warp 0 = q, warps 1..3 = k0..k2), 4 contiguous floats/lane.
    const int h = (int) blockIdx.x;
    const int wl = tid >> 5, lane = tid & 31;
    const int vec = (wl == 0) ? h : (heads + h * 3 + (wl - 1));
    const int c0 = vec * kGdpK + lane * 4;
    float wt[4][4], xs[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (Aligned) {
            const float4 wf = *reinterpret_cast<const float4*>(w + (size_t) (c0 + i) * 4);
            wt[i][0] = wf.x, wt[i][1] = wf.y, wt[i][2] = wf.z, wt[i][3] = wf.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) wt[i][j] = w[(size_t) (c0 + i) * 4 + j];
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = r0 - 3 + j;
        const float* src = tt >= 0 ? (proj + (size_t) tt * ld + c0) : (state + (size_t) (3 + tt) * cols + c0);
        if constexpr (Aligned) {
            const float4 v = *reinterpret_cast<const float4*>(src);
            xs[0][j] = v.x, xs[1][j] = v.y, xs[2][j] = v.z, xs[3][j] = v.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) xs[i][j] = src[i];
        }
    }
    float al_exp = 0.f, db = 0.f;
    if (wl == 0) {
        al_exp = expf(a_log[h]);
        db = dt_bias[h];
    }
    for (int r = r0; r < r1; ++r) {
        const int sl = r & 1;
        float cur[4];
        if constexpr (Aligned) {
            const float4 cv = *reinterpret_cast<const float4*>(proj + (size_t) r * ld + c0);
            cur[0] = cv.x, cur[1] = cv.y, cur[2] = cv.z, cur[3] = cv.w;
            if (in_copy) *reinterpret_cast<float4*>(in_copy + (size_t) r * cols + c0) = cv;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                cur[i] = proj[(size_t) r * ld + c0 + i];
                if (in_copy) in_copy[(size_t) r * cols + c0 + i] = cur[i];
            }
        }
        float y[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float acc = wt[i][0] * xs[i][0] + wt[i][1] * xs[i][1] + wt[i][2] * xs[i][2] + wt[i][3] * cur[i];
            xs[i][0] = xs[i][1], xs[i][1] = xs[i][2], xs[i][2] = cur[i];
            y[i] = acc / (1.0f + expf(-acc));
            ss += y[i] * y[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
        const float4 yf = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        if constexpr (Aligned) {
            *reinterpret_cast<float4*>(out + (size_t) r * cols + c0) = yf;
        } else {
            out[(size_t) r * cols + c0 + 0] = yf.x;
            out[(size_t) r * cols + c0 + 1] = yf.y;
            out[(size_t) r * cols + c0 + 2] = yf.z;
            out[(size_t) r * cols + c0 + 3] = yf.w;
        }
        *reinterpret_cast<float4*>(qk_s[sl][wl] + lane * 4) = yf;
        __syncthreads();
        if (wl == 0) {
            const float4 qv = *reinterpret_cast<const float4*>(qk_s[sl][0] + lane * 4);
            const float4 k0 = *reinterpret_cast<const float4*>(qk_s[sl][1] + lane * 4);
            const float4 k1 = *reinterpret_cast<const float4*>(qk_s[sl][2] + lane * 4);
            const float4 k2 = *reinterpret_cast<const float4*>(qk_s[sl][3] + lane * 4);
            const float d01 = warp_sum(k0.x * k1.x + k0.y * k1.y + k0.z * k1.z + k0.w * k1.w);
            const float d02 = warp_sum(k0.x * k2.x + k0.y * k2.y + k0.z * k2.z + k0.w * k2.w);
            const float d12 = warp_sum(k1.x * k2.x + k1.y * k2.y + k1.z * k2.z + k1.w * k2.w);
            const float d0q = warp_sum(k0.x * qv.x + k0.y * qv.y + k0.z * qv.z + k0.w * qv.w);
            const float d1q = warp_sum(k1.x * qv.x + k1.y * qv.y + k1.z * qv.z + k1.w * qv.w);
            const float d2q = warp_sum(k2.x * qv.x + k2.y * qv.y + k2.z * qv.z + k2.w * qv.w);
            float* abr = ab + (size_t) r * ld_ab;
            float val = 0.f;
            if (lane < 4) {
                const int idx = (lane == 0) ? h : (heads + h * 3 + lane - 1);
                const float raw = abr[idx];
                val = (lane == 0) ? expf(-al_exp * softplusf(raw + db)) : (1.0f / (1.0f + expf(-raw)));
                abr[idx] = val;
            }
            if (lane < 16) {
                float rv = val;
                if (lane == 4) rv = d01;
                else if (lane == 5) rv = d02;
                else if (lane == 6) rv = d12;
                else if (lane == 7) rv = d0q;
                else if (lane == 8) rv = d1q;
                else if (lane == 9) rv = d2q;
                else if (lane >= 10) rv = 0.f;
                abr[(size_t) heads * 4 + (size_t) h * 16 + lane] = rv;
            }
        }
    }
}

// ---- Fused gdp_gate_norm_mxfp8 --------------------------------------------------------------------------------------
constexpr int kGateNormWarps = 8;

__device__ __forceinline__ void mxfp8_scale_inv(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

__global__ void __launch_bounds__(kGateNormWarps * 32)
gdp_gate_norm_mxfp8_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                           const float* __restrict__ w, float eps, int rows, int heads, uint8_t* __restrict__ codes,
                           uint8_t* __restrict__ scales) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y * kGateNormWarps + warp;
    if (r >= rows) return;
    const float wn0 = w[h * kGdpV + lane];
    const float wn1 = w[h * kGdpV + lane + 32];
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    const float g0 = gr[lane], g1 = gr[lane + 32];
    const float t0 = xr[lane] * (g0 / (1.0f + expf(-g0)));
    const float t1 = xr[lane + 32] * (g1 / (1.0f + expf(-g1)));
    float ss = __fmul_rn(t0, t0);
    ss = __fmaf_rn(t1, t1, ss);
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float v0 = __fmul_rn(__fmul_rn(t0, inv), wn0);
    float v1 = __fmul_rn(__fmul_rn(t1, inv), wn1);
    float amax0 = fabsf(v0), amax1 = fabsf(v1);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, m));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, m));
    }
    uint8_t sb0, sb1;
    float qinv0, qinv1;
    mxfp8_scale_inv(amax0, sb0, qinv0);
    mxfp8_scale_inv(amax1, sb1, qinv1);
    const float s0 = v0 * qinv0, s1 = v1 * qinv1;
    const float s0n = __shfl_down_sync(0xffffffffu, s0, 1);
    const float s1n = __shfl_down_sync(0xffffffffu, s1, 1);
    if ((lane & 1) == 0) {
        uint8_t* cr = codes + ((size_t) r * heads + h) * kGdpV;
        *reinterpret_cast<uint16_t*>(cr + lane) =
            (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s0, s0n), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint16_t*>(cr + 32 + lane) =
            (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s1, s1n), __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) {
        *reinterpret_cast<uint16_t*>(scales + ((size_t) r * heads + h) * 2) =
            (uint16_t) sb0 | ((uint16_t) sb1 << 8);
    }
}

}  // namespace

void gdp_conv_prep_gram_prompt(const float* proj, int64_t ld, const float* w, const float* state, int rows,
                               const GdpShape& s, float* out, float* in_copy, float* ab, int64_t ld_ab,
                               const float* a_log, const float* dt_bias, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    if (s.conv != 4 || s.n != 3 || ld_ab < (int64_t) s.heads * (1 + s.n + s.rec_n())) {
        gdp_conv_prep(proj, ld, w, state, rows, s, out, in_copy, ab, ld_ab, a_log, dt_bias, stream);
        gdp_gram(out, ab, ld_ab, rows, s, stream);
        return;
    }
    const int cols = s.conv_cols();
    const int v_ctas = (s.v_cols() + kGdpK - 1) / kGdpK;
    const dim3 grid((unsigned) (s.heads + v_ctas), (unsigned) ((rows + kConvGramRows - 1) / kConvGramRows));
    const bool aligned = ((ld & 3) == 0) && ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(proj) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
                         (!in_copy || (reinterpret_cast<uintptr_t>(in_copy) & 15) == 0);
    if (aligned) {
        bk::launch_pdl(gdp_conv_prep_gram_prompt_kernel<true>, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w,
                       state, cols, rows, s.heads, out, in_copy, ab, ld_ab, a_log, dt_bias);
    } else {
        bk::launch_pdl(gdp_conv_prep_gram_prompt_kernel<false>, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld,
                       w, state, cols, rows, s.heads, out, in_copy, ab, ld_ab, a_log, dt_bias);
    }
    check("gdp_conv_prep_gram_prompt");
}

void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows,
                         const GdpShape& s, void* act, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    if (!x || !gate || !w || !act) throw std::runtime_error("mistral5 gdp_gate_norm_mxfp8: null pointer");
    const int64_t cols = (int64_t) s.heads * kGdpV;
    uint8_t* codes = static_cast<uint8_t*>(act);
    uint8_t* scales = codes + (((size_t) rows * (size_t) cols + 15) & ~(size_t) 15);
    const dim3 grid((unsigned) s.heads, (unsigned) ((rows + kGateNormWarps - 1) / kGateNormWarps));
    bk::launch_pdl(gdp_gate_norm_mxfp8_kernel, grid, dim3(kGateNormWarps * 32), 0, (cudaStream_t) stream, x, gate, ld, w,
                   eps, rows, s.heads, codes, scales);
    check("gdp_gate_norm_mxfp8");
}

}  // namespace basalt::models::mistral5
