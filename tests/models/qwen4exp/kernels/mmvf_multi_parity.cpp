// tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, over the window widths a batch
// window reaches (and the strided-x 384- and 3072-column shapes of a sharded decode step); the widest windows' time per
// launch is printed.  --bench: only the decode shapes' time per launch, weights cold (a ring of copies past L2) and hot, each plain and
// with programmatic dependent launch.
//   mmvf_multi_parity [iters] | mmvf_multi_parity --bench [iters]
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
// x rows at stride ldx (n_in used), one weight [n_out, n_in]: multi against per-token single-row calls, and the weight as
// pairs split at each of `splits`
int check_strided(std::mt19937& rng, int n_in, int64_t ldx, int n_out, const std::vector<int>& splits) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 33;
    std::vector<uint16_t> w((size_t) n_out * n_in);
    for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
    std::vector<float> x((size_t) max_tok * ldx);
    for (auto& v : x) v = nd(rng);
    uint16_t* dw = dalloc<uint16_t>(w.size());
    float* dx = dalloc<float>(x.size());
    float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
    for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * ldx, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
    const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
    int bad = 0;
    for (int n_tok = 1; n_tok <= max_tok; n_tok += n_tok < 17 ? 1 : 8) {
        ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
        k::bf16_gemv_fp32_mmvf_multi(dx, ldx, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
        std::vector<float> got = down(dy, (size_t) n_tok * n_out);
        const size_t d = ndiff(got, std::vector<float>(ref.begin(), ref.begin() + (size_t) n_tok * n_out));
        if (d) { std::printf("multi n_in %d ldx %lld n_out %d n_tok %d: %zu outputs differ\n", n_in, (long long) ldx, n_out, n_tok, d); ++bad; }
        for (const int n0 : splits) {
            const int n1 = n_out - n0;
            float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
            k::bf16_gemv_fp32_mmvf_pair(dx, ldx, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
            const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
            size_t dp = 0;
            for (int t = 0; t < n_tok; ++t) {
                dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
            }
            if (dp) { std::printf("pair n_in %d ldx %lld n0 %d n1 %d n_tok %d: %zu rows differ\n", n_in, (long long) ldx, n0, n1, n_tok, dp); ++bad; }
            cudaFree(y0); cudaFree(y1);
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
    return bad;
}

// time per launch with the weights cold: each launch reads the next of a ring of weight copies over 192 MB (past L2);
// n1 > 0: a pair (n0 rows then n1 rows, from neighbouring copies)
void bench(int iters) {
    const size_t ring = (size_t) 192 << 20;
    uint16_t* dw = dalloc<uint16_t>(ring / 2);
    float* dx = dalloc<float>((size_t) 16 * 3072);
    float* dy = dalloc<float>((size_t) 16 * 4096);
    float* dy1 = dalloc<float>((size_t) 16 * 4096);
    struct Shape { const char* name; int n_in; int64_t ldx; int n0, n1; std::vector<int> toks; };
    const std::vector<Shape> shapes = {
        {"multi 384x3072 ldx 768", 384, 768, 3072, 0, {1, 2, 4, 8, 9}},
        {"pair  3072x(512+768)  ", 3072, 3072, 512, 768, {1, 2, 4, 8, 9}},
        {"multi 3072x48         ", 3072, 3072, 48, 0, {1, 2, 4, 8, 9}},
        {"multi 3072x136        ", 3072, 3072, 136, 0, {1, 2, 4, 8, 9}},
        {"multi 3072x768        ", 3072, 3072, 768, 0, {1, 2, 4, 8, 9}},
        {"multi 2048x512        ", 2048, 2048, 512, 0, {1, 2, 4, 8, 9, 16}},
    };
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (const Shape& s : shapes) {
        const size_t wsz = (size_t) (s.n0 + s.n1) * s.n_in;   // elements a launch
        const size_t copies = ring / 2 / wsz;
        for (const int T : s.toks) {
            float us[4];
            for (int m = 0; m < 4; ++m) {
                const int hot = m >> 1;
                const k::PdlScope pdl((m & 1) != 0);
                auto run = [&](int i) {
                    const uint16_t* w = dw + (hot ? 0 : (size_t) (i % copies) * wsz);
                    if (s.n1) k::bf16_gemv_fp32_mmvf_pair(dx, s.ldx, w, dy, s.n0, s.n0, w + (size_t) s.n0 * s.n_in, dy1, s.n1, s.n1, s.n_in, T, nullptr);
                    else k::bf16_gemv_fp32_mmvf_multi(dx, s.ldx, w, dy, s.n0, s.n_in, s.n0, T, nullptr);
                };
                for (int i = 0; i < 20; ++i) run(i);
                cudaEventRecord(a);
                for (int i = 0; i < iters; ++i) run(i);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float ms = 0;
                cudaEventElapsedTime(&ms, a, b);
                us[m] = 1000.f * ms / iters;
            }
            std::printf("bench %s T=%2d: %6.2f us cold %6.2f pdl | %6.2f us hot %6.2f pdl\n", s.name, T, us[0], us[1], us[2], us[3]);
        }
    }
    ck(cudaDeviceSynchronize(), "bench");
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dy1);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(argc > 2 ? std::atoi(argv[2]) : 2000);
        return 0;
    }
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 256;
    int bad = 0;
    for (const int n_in : {2048, 4096, 512}) {
        for (const int n_out : {32, 128, 257, 512, 2048}) {
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
                if (d) { std::printf("multi n_in %d n_out %d n_tok %d: %zu outputs differ\n", n_in, n_out, n_tok, d); ++bad; }
                if (n_out >= 2) {   // the same weight as two halves of a pair (plus 256+1 and unaligned 127+130 on 257)
                    std::vector<int> splits = {n_out / 2};
                    if (n_out == 257) { splits.push_back(256); splits.push_back(127); }
                    for (const int n0 : splits) {
                        const int n1 = n_out - n0;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
                        size_t dp = 0;
                        for (int t = 0; t < n_tok; ++t) {
                            dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                            dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
                        }
                        if (dp) { std::printf("pair n_in %d n0 %d n1 %d n_tok %d: %zu rows differ\n", n_in, n0, n1, n_tok, dp); ++bad; }
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            if (n_in == 2048 && (n_out == 128 || n_out == 257 || n_out == 512)) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                for (const int n_tok : {64, 110, 240}) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.1f us\n", n_in, n_out, n_tok, 1000.0 * ms / iters);
                    if (n_out == 257) {
                        const int n0 = 256, n1 = 1;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        cudaEventRecord(a);
                        for (int i = 0; i < iters; ++i)
                            k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        cudaEventElapsedTime(&ms, a, b);
                        std::printf("pair  n_in %d n0 256 n1 1 n_tok %d: %.1f us\n", n_in, n_tok, 1000.0 * ms / iters);
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    // the sharded decode shapes: a K-split 384-column half of a 768-wide x, 3072-column rows (and their pair splits)
    bad += check_strided(rng, 384, 768, 3072, {512, 1536});
    bad += check_strided(rng, 384, 384, 257, {127, 256});
    bad += check_strided(rng, 3072, 3072, 1280, {512});
    for (const int n_out : {48, 136, 257, 768}) bad += check_strided(rng, 3072, 3072, n_out, {n_out / 2});
    bad += check_strided(rng, 3072, 6144, 136, {});
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
