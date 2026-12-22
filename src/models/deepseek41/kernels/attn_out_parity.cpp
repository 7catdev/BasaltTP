// Grouped output parity: attn_out's wo_a stage as one launch against one native single-column MMVQ launch per
// (token, group) (bitwise, with an output hash) and against a double-precision CPU reference on dequantised weights.
// Also the token's independence of the call's width. Prints a microbench line.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"
#include "test_util.hpp"

#include <cuda_fp16.h>

#include <stdexcept>

using namespace basalt::models::deepseek41;
using dstest::Dev;
namespace K = basalt::kernels;

namespace {

const char* type_name(int type) { return type == 46 ? "mxfp8" : type == 14 ? "q6_k" : type == 13 ? "q5_k" : "q8_0"; }

double e4m3_val(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

double ue8m0_val(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }

void put_half(uint8_t* p, float v) {
    const __half h = __float2half(v);
    std::memcpy(p, &h, 2);
}

uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    return h;
}

cudaStream_t g_stream;

int run(int type, int T, bool bench, dstest::Verdict& v, int n_groups = kAttnGroups) {
    const int kRows = n_groups * kAttnOutRank;
    const int attn_in = n_groups * kAttnGroupIn;
    const size_t bsz = type == 46 ? 132 : type == 14 ? 210 : type == 13 ? 176 : 34;
    const int elems = type == 46 ? 128 : type == 8 ? 32 : 256, kBlocks = kAttnGroupIn / elems;
    std::vector<uint8_t> w((size_t) kRows * kBlocks * bsz);
    std::mt19937 g(1234 + type);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kRows * kBlocks; ++i) {
        uint8_t* b = &w[i * bsz];
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (116 + g() % 8);
            for (int k = 0; k < 128; ++k)
                if ((b[4 + k] & 0x7F) == 0x7F) b[4 + k] = 0x38;
        } else if (type == 14) put_half(b + 208, 0.003f + 0.001f * (float) (g() % 7));
        else if (type == 13) { put_half(b, 0.004f); put_half(b + 2, 0.002f); }
        else put_half(b, 0.0002f + 0.0001f * (float) (g() % 7));
    }
    const std::vector<float> attn = dstest::randn((size_t) T * attn_in, 77 + T);
    Dev<uint8_t> dw(w.size());
    dw.up(w);
    Dev<float> da(attn);
    const size_t xq_bytes = attn_out_scratch_bytes(T, n_groups);
    Dev<uint8_t> xq(xq_bytes);
    Dev<float> oa_new((size_t) T * kRows), oa_ref((size_t) T * kRows);
    K::native_quantize_q8_1(da.p, xq.p, attn_in, T, g_stream);
    if (!wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, g_stream, n_groups)) { std::printf("FAIL: type unsupported\n"); return 1; }
    const size_t col_q8 = K::native_q8_1_bytes(kAttnGroupIn, 1);
    const size_t group_w = K::native_mmvq_weight_bytes(type, kAttnGroupIn, kAttnOutRank);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < n_groups; ++gi)
            K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) (t * n_groups + gi) * col_q8,
                           oa_ref.p + (size_t) t * kRows + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "sync");
    const auto got = oa_new.down(), ref = oa_ref.down();
    const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
    std::printf("type %d g=%d T=%d: bitwise vs native mmvq %s, hash %016llx\n", type, n_groups, T, same ? "yes" : "NO",
                (unsigned long long) fnv(got));
    v.expect(same, "grouped wo_a equals native mmvq bitwise");
    // CPU reference on a row subset, unquantised activations
    double se = 0, sr = 0;
    std::vector<float> wrow(256);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < n_groups; ++gi)
            for (int r = 0; r < kAttnOutRank; r += 61) {
                double acc = 0;
                for (int kb = 0; kb < kBlocks; ++kb) {
                    const uint8_t* b = &w[((size_t) (gi * kAttnOutRank + r) * kBlocks + kb) * bsz];
                    if (type == 46) {
                        for (int e = 0; e < 128; ++e) wrow[e] = (float) (e4m3_val(b[4 + e]) * ue8m0_val(b[e / 32]));
                    } else if (type == 14) basalt::dequantize_q6_K(b, wrow.data());
                    else if (type == 13) basalt::dequantize_q5_K(b, wrow.data());
                    else basalt::dequantize_q8_0(b, wrow.data());
                    for (int e = 0; e < elems; ++e) acc += (double) wrow[e] * attn[(size_t) (t * n_groups + gi) * kAttnGroupIn + kb * elems + e];
                }
                const double o = got[(size_t) t * kRows + (size_t) gi * kAttnOutRank + r];
                se += (o - acc) * (o - acc);
                sr += acc * acc;
            }
    const double rel = std::sqrt(se / sr);
    std::printf("  CPU reference rel RMS %.4f (q8_1 activation)\n", rel);
    v.expect(rel < 0.03, "CPU reference");
    if (bench && T > 1) {
        const double us_t = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s, n_groups); });
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=%d", type_name(type), T);
        dstest::bench_line(name, us_t, (double) w.size());
    }
    if (bench && T == 1) {
        const double us_new = dstest::bench_stream_us([&](void* s) { wo_a_grouped(type, dw.p, xq.p, oa_new.p, T, s, n_groups); });
        const double us_old = dstest::bench_stream_us([&](void* s) {
            for (int gi = 0; gi < n_groups; ++gi)
                K::native_mmvq(type, (const char*) dw.p + (size_t) gi * group_w, (const char*) xq.p + (size_t) gi * col_q8,
                               oa_ref.p + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank, 1, s);
        });
        const double bytes = (double) w.size();
        char name[64];
        std::snprintf(name, sizeof name, "wo_a grouped %s T=1", type_name(type));
        dstest::bench_line(name, us_new, bytes);
        std::snprintf(name, sizeof name, "wo_a %dx native %s T=1", n_groups, type_name(type));
        dstest::bench_line(name, us_old, bytes);
    }
    return 0;
}

void run_attn_out_e2e(int type, int T, int n_groups, dstest::Verdict& v) {
    const int attn_in = n_groups * kAttnGroupIn;
    const int out_width = n_groups * kAttnOutRank;
    const size_t bsz_a = type == 46 ? 132 : 210;
    const int elems_a = type == 46 ? 128 : 256, kBlocksA = kAttnGroupIn / elems_a;
    std::vector<uint8_t> wa((size_t) out_width * kBlocksA * bsz_a);
    std::mt19937 g(555 + type + n_groups * 17);
    for (auto& b : wa) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) out_width * kBlocksA; ++i) {
        uint8_t* b = &wa[i * bsz_a];
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (116 + g() % 8);
            for (int k = 0; k < 128; ++k)
                if ((b[4 + k] & 0x7F) == 0x7F) b[4 + k] = 0x38;
        } else put_half(b + 208, 0.003f + 0.001f * (float) (g() % 7));
    }
    constexpr int kBType = 14;
    constexpr size_t kBszB = 210;
    const int kBlocksB = out_width / 256;
    std::vector<uint8_t> wb((size_t) kAttnEmbd * kBlocksB * kBszB);
    for (auto& b : wb) b = (uint8_t) g();
    for (size_t i = 0; i < (size_t) kAttnEmbd * kBlocksB; ++i)
        put_half(&wb[i * kBszB + 208], 0.002f + 0.001f * (float) (g() % 5));
    const std::vector<float> attn = dstest::randn((size_t) T * attn_in, 901 + T + n_groups);
    Dev<uint8_t> dwa(wa), dwb(wb);
    Dev<float> da(attn), oa(attn_out_scratch_floats(T, n_groups)), oa_ref(attn_out_scratch_floats(T, n_groups)),
        out((size_t) T * kAttnEmbd), out_ref((size_t) T * kAttnEmbd);
    Dev<uint8_t> xq(attn_out_scratch_bytes(T, n_groups)), xq_ref(attn_out_scratch_bytes(T, n_groups));
    AttnOutWeights w{dwa.p, type, dwb.p, kBType};
    attn_out(da.p, w, T, xq.p, oa.p, out.p, g_stream, n_groups);
    K::native_quantize_q8_1(da.p, xq_ref.p, attn_in, T, g_stream);
    const size_t col_q8 = K::native_q8_1_bytes(kAttnGroupIn, 1);
    const size_t group_w = K::native_mmvq_weight_bytes(type, kAttnGroupIn, kAttnOutRank);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < n_groups; ++gi)
            K::native_mmvq(type, (const char*) dwa.p + (size_t) gi * group_w,
                           (const char*) xq_ref.p + (size_t) (t * n_groups + gi) * col_q8,
                           oa_ref.p + (size_t) t * out_width + (size_t) gi * kAttnOutRank, kAttnGroupIn, kAttnOutRank,
                           1, g_stream);
    K::native_quantize_q8_1(oa_ref.p, xq_ref.p, out_width, T, g_stream);
    K::native_mmvq(kBType, dwb.p, xq_ref.p, out_ref.p, out_width, kAttnEmbd, T, g_stream);
    dstest::check(cudaStreamSynchronize(g_stream), "attn_out e2e");
    const auto g_oa = oa.down(), r_oa = oa_ref.down(), g_out = out.down(), r_out = out_ref.down();
    const bool ok = g_oa == r_oa && g_out == r_out;
    std::printf("attn_out e2e type %d g=%d T=%d: bitwise %s\n", type, n_groups, T, ok ? "yes" : "NO");
    v.expect(ok, "attn_out e2e bitwise parity");
}

}  // namespace

int main() {
    dstest::check(cudaStreamCreate(&g_stream), "stream");
    dstest::Verdict v;
    for (int type : {14, 13, 8, 46})
        for (int T : {1, 2, 3, 4, 6, 8}) run(type, T, true, v);
    run(46, 16, true, v);
    // TP=2 4-group slice
    for (int type : {14, 13, 8, 46})
        for (int T : {1, 2, 3, 4, 6, 8}) run(type, T, false, v, kAttnGroups / 2);
    run(46, 16, false, v, kAttnGroups / 2);
    // End-to-end attn_out: TP=2 grouped (including multi-tile T=10 for GGUF) and fallback (n_groups=2)
    run_attn_out_e2e(14, 10, kAttnGroups / 2, v);
    run_attn_out_e2e(46, 4, kAttnGroups / 2, v);
    run_attn_out_e2e(14, 3, 2, v);
    // Unsupported / invalid n_groups handling
    bool bad_ok = true;
    for (int type : {14, 46})
        for (int bad : {0, 2, kAttnGroups + 1})
            bad_ok &= !wo_a_grouped(type, nullptr, nullptr, nullptr, 1, g_stream, bad);
    for (int bad : {0, -1, kAttnGroups + 1}) {
        try { (void) attn_out_scratch_bytes(1, bad); bad_ok = false; } catch (const std::invalid_argument&) {}
        try { (void) attn_out_scratch_floats(1, bad); bad_ok = false; } catch (const std::invalid_argument&) {}
        try { AttnOutWeights w{}; attn_out(nullptr, w, 1, nullptr, nullptr, nullptr, g_stream, bad); bad_ok = false; }
        catch (const std::invalid_argument&) {}
    }
    v.expect(bad_ok, "rejects unsupported/invalid n_groups");
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
