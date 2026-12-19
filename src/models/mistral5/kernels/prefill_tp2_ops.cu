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
// Exact mirror of ops.cu's gdp_scan_prompt_kernel, templated on BlkWarps (1 => 4 value rows/block => 192 CTAs for
// 12 heads on 70 SMs; 2 => 8 value rows/block => 96 CTAs). Bit-identical 8-lane reduction order and s[16] layout.
constexpr int kScanStages = 8;
constexpr int kScanRec = 16;
constexpr int kScanRowsWarp = 4;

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

template <int N, int BlkWarps>
__global__ void __launch_bounds__((BlkWarps + 1) * 32)
gdp_scan_prompt_tp2_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                           const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                           float* __restrict__ out) {
    constexpr int BlkRows = BlkWarps * kScanRowsWarp;
    static_assert(kGdpV % BlkRows == 0, "kGdpV must be divisible by BlkRows");
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * BlkRows;
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / BlkRows), v0 = blockIdx.x % (kGdpV / BlkRows) * BlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, BlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == BlkWarps) {
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            float* dst = stage + (size_t) sl * RS;
            const float* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, RS * 4);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 4, full + sl);
            bulk_copy(dst + kGdpK, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 4, full + sl);
            bulk_copy(dst + REC, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec,
                      kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + VOFF + j * BlkRows, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0, BlkRows * 4,
                          full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const float* row = stage + (size_t) sl * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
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
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) =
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

template <int BlkWarps>
void launch_gdp_scan_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, cudaStream_t st) {
    constexpr int BlkRows = BlkWarps * kScanRowsWarp;
    const dim3 grid((unsigned) (s.heads * (kGdpV / BlkRows)));
    const auto go = [&](auto kernel, int n) {
        const size_t smem =
            (size_t) kScanStages * (kGdpK * (1 + n) + kScanRec + n * BlkRows) * sizeof(float) + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((BlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
    };
    switch (s.n) {
        case 1: go(gdp_scan_prompt_tp2_kernel<1, BlkWarps>, 1); break;
        case 2: go(gdp_scan_prompt_tp2_kernel<2, BlkWarps>, 2); break;
        case 3: go(gdp_scan_prompt_tp2_kernel<3, BlkWarps>, 3); break;
        case 4: go(gdp_scan_prompt_tp2_kernel<4, BlkWarps>, 4); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt_tp2: 1 to 4 Householder steps");
    }
}

}  // namespace

void gdp_scan_prompt_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    static const int env_warps = []() -> int {
        const char* e = std::getenv("BASALT_M5_GDP_SCAN_WARPS");
        if (!e || !*e) return 0;
        const int v = std::atoi(e);
        return (v == 1 || v == 2 || v == 4) ? v : 0;
    }();
    int bw = env_warps;
    if (bw == 0) {
        // Measured on 2x RTX 5070 Ti (sm_120, 70 SMs): gdp_scan_prompt is serial-chain latency-bound per value row,
        // so keeping <= 1 CTA/SM matters more than filling every SM (heads=12, rows=4096, n=3:
        // bw=4 [48 CTAs] = 0.98 ms, bw=2 [96 CTAs] = 1.42 ms, bw=1 [192 CTAs] = 1.81 ms;
        // heads<=8 [<=64 CTAs] with bw=2 = 0.91 ms, 7% faster than bw=4's 0.98 ms).
        bw = (s.heads * (kGdpV / 8) <= 70) ? 2 : 4;
    }
    if (bw == 4) {
        gdp_scan_prompt(conv, ab, ld_ab, state, state_out, rows, s, out, stream);
        return;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (bw == 1) launch_gdp_scan_tp2<1>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    else launch_gdp_scan_tp2<2>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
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
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    bk::launch_pdl(step_fp8_rows_kernel, dim3((unsigned) rows), dim3(kSplit * kStepThreads), 0, (cudaStream_t) stream,
                   a);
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

}  // namespace basalt::models::mistral5
