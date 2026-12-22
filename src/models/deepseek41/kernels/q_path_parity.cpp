// Query-path parity: q_latent's normed latent against a double-precision CPU norm of the same projection, its fused
// q8_1 rows against native_quantize_q8_1 of the latent (byte for byte), each token independent of the call's width.
// Prints a microbench line.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>

#include <random>
#include <stdexcept>

using namespace basalt::models::deepseek41;
using dstest::Dev;
namespace K = basalt::kernels;

namespace {

constexpr int kType = 14, kBsz = 210, kBlocks = kAttnEmbd / 256;   // Q6_K rows of wq_a

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}

}  // namespace

int main() {
    dstest::Verdict v;
    cudaStream_t st;
    dstest::check(cudaStreamCreate(&st), "stream");
    std::vector<uint8_t> w((size_t) kAttnQRank * kBlocks * kBsz);
    std::mt19937 g(99);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kAttnQRank * kBlocks; ++i) put_half(&w[i * kBsz + 208], 0.003f + 0.001f * (float) (g() % 7));
    std::vector<float> norm = dstest::randn(kAttnQRank, 5, 0.3f, 1.f);
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    Dev<float> dn(norm);
    const int TM = kAttnMaxTokens;
    const std::vector<float> x = dstest::randn((size_t) TM * kAttnEmbd, 17, 2.f);
    Dev<float> dx(x), qr((size_t) TM * kAttnQRank), raw((size_t) TM * kAttnQRank), qr1((size_t) TM * kAttnQRank);
    const size_t qb = q_path_scratch_bytes(1);
    Dev<uint8_t> xq(K::native_q8_1_bytes(kAttnEmbd, TM)), q8(q_path_scratch_bytes(TM)), q8_ref(q_path_scratch_bytes(TM)), q81(q_path_scratch_bytes(TM));
    K::native_quantize_q8_1(dx.p, xq.p, kAttnEmbd, TM, st);
    QPathWeights qw{dw.p, kType, dn.p, nullptr, 0, 1e-6f};
    q_latent(xq.p, qw, TM, qr.p, q8.p, st);
    K::native_mmvq(kType, dw.p, xq.p, raw.p, kAttnEmbd, kAttnQRank, TM, st);
    K::native_quantize_q8_1(qr.p, q8_ref.p, kAttnQRank, TM, st);
    const size_t xb = K::native_q8_1_bytes(kAttnEmbd, 1);
    for (int t = 0; t < TM; ++t)
        q_latent(xq.p + t * xb, qw, 1, qr1.p + (size_t) t * kAttnQRank, q81.p + t * qb, st);
    dstest::check(cudaStreamSynchronize(st), "q_latent");
    const auto got = qr.down(), r = raw.down(), got1 = qr1.down();
    const auto b = q8.down(), bref = q8_ref.down(), b1 = q81.down();
    double se = 0, sr = 0, worst = 0;
    for (int t = 0; t < TM; ++t) {
        double ss = 0;
        for (int i = 0; i < kAttnQRank; ++i) ss += (double) r[(size_t) t * kAttnQRank + i] * r[(size_t) t * kAttnQRank + i];
        const double s = 1.0 / std::sqrt(ss / kAttnQRank + 1e-6);
        for (int i = 0; i < kAttnQRank; ++i) {
            const double want = r[(size_t) t * kAttnQRank + i] * s * norm[i], d = got[(size_t) t * kAttnQRank + i] - want;
            se += d * d;
            sr += want * want;
            worst = std::max(worst, std::fabs(d));
        }
    }
    const bool q_same = b == bref, width = got == got1 && b == b1;
    std::printf("q_latent T=%d: latent vs CPU norm rel RMS %.3g max abs %.3g; q8_1 rows vs native_quantize_q8_1 %s; "
                "independent of the call's width %s\n", TM, std::sqrt(se / sr), worst, q_same ? "bitwise" : "DIFFER",
                width ? "yes" : "NO");
    v.expect(std::sqrt(se / sr) < 1e-6, "latent vs CPU norm");
    v.expect(q_same, "q8_1 rows equal native_quantize_q8_1 bitwise");
    v.expect(width, "token independent of the call's width");
    for (int T : {1, 3}) {
        const double us = dstest::bench_stream_us([&](void* s) { q_latent(xq.p, qw, T, qr.p, q8.p, s); }, 300);
        char name[64];
        std::snprintf(name, sizeof name, "q_latent T=%d", T);
        dstest::bench_line(name, us, (double) kAttnQRank * kBlocks * kBsz + (double) T * kAttnQRank * 4 * 2);
    }
    // q_heads TP=2 slice (n_heads = 32) vs first 32 heads of n_heads = 64, token independence, and CPU RoPE
    {
        constexpr int kQBlocks = kAttnQRank / 256;
        constexpr int kQRows = kAttnHeads * kAttnHeadDim;
        constexpr int kHalfHeads = kAttnHeads / 2;
        std::vector<uint8_t> wqb((size_t) kQRows * kQBlocks * kBsz);
        std::mt19937 gq(123);
        for (auto& byte : wqb) byte = (uint8_t) gq();
        for (size_t i = 0; i < (size_t) kQRows * kQBlocks; ++i)
            put_half(&wqb[i * kBsz + 208], 0.002f + 0.001f * (float) (gq() % 5));
        Dev<uint8_t> dwqb(wqb);
        std::vector<int32_t> pos(TM);
        for (int t = 0; t < TM; ++t) pos[t] = 17 + t * 131;
        Dev<int32_t> dpos(pos);
        const RopeTable rope = rope_table_compressed();
        QPathWeights qhw{nullptr, 0, nullptr, dwqb.p, kType, 1e-6f};
        Dev<float> dq64((size_t) TM * kAttnHeads * kAttnHeadDim), dq32((size_t) TM * kHalfHeads * kAttnHeadDim),
            dq32_1((size_t) TM * kHalfHeads * kAttnHeadDim), dq32_raw((size_t) TM * kHalfHeads * kAttnHeadDim);
        q_heads(qhw, TM, dpos.p, rope, q8.p, dq64.p, st, kAttnHeads);
        q_heads(qhw, TM, dpos.p, rope, q8.p, dq32.p, st, kHalfHeads);
        K::native_mmvq(kType, dwqb.p, q8.p, dq32_raw.p, kAttnQRank, kHalfHeads * kAttnHeadDim, TM, st);
        for (int t = 0; t < TM; ++t)
            q_heads(qhw, 1, dpos.p + t, rope, q8.p + t * qb, dq32_1.p + (size_t) t * kHalfHeads * kAttnHeadDim, st,
                    kHalfHeads);
        dstest::check(cudaStreamSynchronize(st), "q_heads");
        const auto h64 = dq64.down(), h32 = dq32.down(), h32_1 = dq32_1.down(), h32_raw = dq32_raw.down();
        bool slice_same = true;
        for (int t = 0; t < TM && slice_same; ++t) {
            const float* p64 = h64.data() + (size_t) t * kAttnHeads * kAttnHeadDim;
            const float* p32 = h32.data() + (size_t) t * kHalfHeads * kAttnHeadDim;
            slice_same = std::memcmp(p64, p32, (size_t) kHalfHeads * kAttnHeadDim * sizeof(float)) == 0;
        }
        const bool q32_indep = h32 == h32_1;
        double max_abs = 0.0, max_rel = 0.0;
        for (int t = 0; t < TM; ++t) {
            for (int h = 0; h < kHalfHeads; ++h) {
                const size_t base = ((size_t) t * kHalfHeads + h) * kAttnHeadDim;
                for (int d = 0; d < kAttnNopeDim; ++d) {
                    const double err = std::fabs((double) h32[base + d] - h32_raw[base + d]);
                    max_abs = std::max(max_abs, err);
                    max_rel = std::max(max_rel, err / std::max(1.0, std::fabs((double) h32_raw[base + d])));
                }
                for (int i = 0; i < kAttnRopeDim / 2; ++i) {
                    const double ang = (double) ((float) pos[t] * rope.step[i]);
                    const double cs = std::cos(ang) * rope.mscale, sn = std::sin(ang) * rope.mscale;
                    const double x0 = h32_raw[base + kAttnNopeDim + 2 * i];
                    const double x1 = h32_raw[base + kAttnNopeDim + 2 * i + 1];
                    const double r0 = x0 * cs - x1 * sn, r1 = x0 * sn + x1 * cs;
                    const double e0 = std::fabs((double) h32[base + kAttnNopeDim + 2 * i] - r0);
                    const double e1 = std::fabs((double) h32[base + kAttnNopeDim + 2 * i + 1] - r1);
                    const double scale = std::max(1.0, std::hypot(x0, x1));
                    max_abs = std::max(max_abs, std::max(e0, e1));
                    max_rel = std::max(max_rel, std::max(e0, e1) / scale);
                }
            }
        }
        bool threw = true;
        for (int bad : {0, -1, kAttnHeads + 1}) {
            try {
                q_heads(qhw, 1, dpos.p, rope, q8.p, dq32.p, st, bad);
                threw = false;
            } catch (const std::invalid_argument&) {}
        }
        std::printf("q_heads n_heads=32 T=%d: slice vs 64 %s; indep %s; CPU RoPE max_abs %.3g max_rel %.3g; invalid throws %s\n",
                    TM, slice_same ? "bitwise" : "DIFFER", q32_indep ? "yes" : "NO", max_abs, max_rel, threw ? "yes" : "NO");
        v.expect(slice_same, "q_heads n_heads=32 matches first 32 heads of n_heads=64 bitwise");
        v.expect(q32_indep, "q_heads n_heads=32 independent of call width");
        v.expect(max_rel < 1e-5, "q_heads n_heads=32 CPU RoPE");
        v.expect(threw, "q_heads rejects invalid n_heads");
    }
    std::printf(v.failures ? "FAILED (%d)\n" : "PASS\n", v.failures);
    return v.failures ? 1 : 0;
}
