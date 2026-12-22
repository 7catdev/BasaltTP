// src/models/deepseek41/tp_config_test.cpp - gpu-mode tensor's split rules and budgets (tp_config.hpp): which matrix types halve
// on whole blocks, how --expert-cache's slots divide between the cards, and when the experts fit the RAM; and the choices of
// tp2_host_plan.hpp: prompt chunks, loans, the engram_kv split and the tail skip by layer (host only).
#include "basalt/models/deepseek41/tp_config.hpp"
#include "models/deepseek41/tp2_host_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>

using namespace basalt::models::deepseek41;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

namespace {

constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kBF16 = 30, kMXFP4 = 39, kMXFP8 = 46;
constexpr int kLayers = 40, kExperts = 384;
constexpr uint64_t kGiB = 1ull << 30;

int64_t sum(const std::vector<int64_t>& v) { return std::accumulate(v.begin(), v.end(), (int64_t) 0); }

void split_types() {
    CHECK(ds41_quant_split_align(kF32) == 1);
    CHECK(ds41_quant_split_align(kF16) == 1);
    CHECK(ds41_quant_split_align(kBF16) == 1);
    CHECK(ds41_quant_split_align(kQ8_0) == 32);
    CHECK(ds41_quant_split_align(kMXFP8) == 128);
    CHECK(ds41_quant_split_align(kQ4_K) == 256);
    CHECK(ds41_quant_split_align(kQ5_K) == 256);
    CHECK(ds41_quant_split_align(kQ6_K) == 256);
    CHECK(ds41_quant_split_align(kMXFP4) == 0);   // no rule: never split
    CHECK(ds41_quant_split_align(-1) == 0);

    // the shared experts' 2304 -> 1152: 4.5 super-blocks of 256
    const int nf = kTpDefaultShexpFf;
    for (const int t : {kMXFP8, kBF16, kQ8_0}) CHECK(ds41_shexp_can_split(t, t, t, nf));
    for (const int t : {kQ4_K, kQ5_K, kQ6_K, kMXFP4}) CHECK(!ds41_shexp_can_split(t, t, t, nf));
    CHECK(ds41_shexp_can_split(kMXFP8, kBF16, kQ8_0, nf));
    CHECK(!ds41_shexp_can_split(kQ6_K, kMXFP8, kMXFP8, nf));   // one matrix that cannot is enough
    CHECK(!ds41_shexp_can_split(kMXFP8, kQ6_K, kMXFP8, nf));
    CHECK(!ds41_shexp_can_split(kMXFP8, kMXFP8, kQ6_K, nf));
    CHECK(ds41_shexp_can_split(kQ6_K, kQ6_K, kQ6_K, 2048));
    CHECK(!ds41_shexp_can_split(kBF16, kBF16, kBF16, 2305));
    CHECK(!ds41_shexp_can_split(kBF16, kBF16, kBF16, 0));

    for (const int t : {kMXFP8, kBF16, kQ8_0, kQ4_K, kQ5_K, kQ6_K}) {
        CHECK(ds41_wo_b_can_split(t, kAttnGroups * kAttnOutRank));
        CHECK(ds41_qb_can_split(t, kAttnHeads, kAttnHeadDim));
    }
    CHECK(!ds41_wo_b_can_split(kMXFP4, 8192));
    CHECK(!ds41_wo_b_can_split(kQ6_K, 8192 + 256));
    CHECK(!ds41_wo_b_can_split(kBF16, 8191));
    CHECK(!ds41_wo_b_can_split(kBF16, 0));
    CHECK(!ds41_qb_can_split(kMXFP4, 64, 512));
    CHECK(!ds41_qb_can_split(kMXFP8, 63, 512));
    CHECK(!ds41_qb_can_split(kQ6_K, 2, 128));
    CHECK(!ds41_qb_can_split(kMXFP8, 64, 0));
}

/// The rules every accepted split keeps: the count asked, each card within its room, and no layer more than one slot
/// from another, on a card or over both.
void check_split(const DsTpSlotSplit& sp, const int64_t avail[2], int count) {
    int64_t lo = INT64_MAX, hi = 0;
    for (int r = 0; r < 2; ++r) {
        CHECK(sp.counts[r].size() == (size_t) kLayers);
        if (sp.counts[r].size() != (size_t) kLayers) return;
        CHECK(sum(sp.counts[r]) <= avail[r]);
        const auto [a, b] = std::minmax_element(sp.counts[r].begin(), sp.counts[r].end());
        CHECK(*a >= 0 && *b - *a <= 1);
    }
    for (size_t l = 0; l < (size_t) kLayers; ++l) {
        const int64_t n = sp.counts[0][l] + sp.counts[1][l];
        lo = std::min(lo, n);
        hi = std::max(hi, n);
    }
    CHECK(hi - lo <= 1 && hi <= kExperts);
    CHECK(sum(sp.counts[0]) + sum(sp.counts[1]) == count);
}

void exact_slots() {
    const auto split = [](DsTpSlotSplit& sp, int64_t a0, int64_t a1, int count, int diag, std::string& err) {
        const int64_t avail[2] = {a0, a1};
        const bool ok = ds41_tp_exact_slots(sp, avail, kLayers, kExperts, count, diag, 8 * kGiB, 512, err);
        if (ok) check_split(sp, avail, count);
        return ok;
    };
    for (const int count : {1, 2, 79, 80, 81, 1000, 1001, 1999, 2000}) {
        DsTpSlotSplit sp;
        std::string err;
        CHECK(split(sp, 1000, 1000, count, -1, err));
        CHECK(err.empty());
        CHECK(sum(sp.counts[0]) == (count + 1) / 2);   // the odd slot is the first card's
    }
    {   // a card short of its half leaves the rest to the other
        DsTpSlotSplit a, b;
        std::string err;
        CHECK(split(a, 100, 1000, 901, -1, err) && sum(a.counts[0]) == 100 && sum(a.counts[1]) == 801);
        CHECK(split(b, 1000, 100, 901, -1, err) && sum(b.counts[0]) == 801 && sum(b.counts[1]) == 100);
    }
    {   // every expert, with room to spare, and not one more
        DsTpSlotSplit sp, over;
        std::string err;
        CHECK(split(sp, 20000, 20000, kLayers * kExperts, -1, err));
        CHECK(!split(over, 20000, 20000, kLayers * kExperts + 1, -1, err));
        CHECK(err.find("only 15360 fit") != std::string::npos);
    }
    {   // past the room: refused with the count that fits, never trimmed
        DsTpSlotSplit sp;
        std::string err;
        CHECK(!split(sp, 1000, 1000, 2001, -1, err));
        CHECK(err.find("--expert-cache 2001") != std::string::npos && err.find("only 2000 fit") != std::string::npos);
        CHECK(sp.counts[0].empty() && sp.counts[1].empty());
    }
    for (const int diag : {0, 8}) {   // one or the other flag
        DsTpSlotSplit sp;
        std::string err;
        CHECK(!split(sp, 1000, 1000, 100, diag, err));
        CHECK(err.find("--diag-tier-vram") != std::string::npos);
    }
}

void ram_fits() {
    std::string err;
    CHECK(ds41_tp_ram_fits(100 * kGiB, 0, 160 * kGiB, 0, 8 * kGiB, err));
    CHECK(err.empty());
    CHECK(ds41_tp_ram_fits(100 * kGiB, 100 * kGiB, 160 * kGiB, 0, 8 * kGiB, err));   // the budget itself is allowed
    CHECK(!ds41_tp_ram_fits(100 * kGiB, 100 * kGiB - 1, 160 * kGiB, 0, 8 * kGiB, err));
    CHECK(err.find("--resident-budget-gib") != std::string::npos);
    err.clear();
    CHECK(!ds41_tp_ram_fits(100 * kGiB, 0, 100 * kGiB, 0, 8 * kGiB, err));   // nothing left for the reserve
    CHECK(err.find("RAM reserve") != std::string::npos);
    // what the start has planned and not yet taken counts
    CHECK(!ds41_tp_ram_fits(100 * kGiB, 0, 160 * kGiB, 60 * kGiB, 8 * kGiB, err));
    CHECK(!ds41_tp_ram_fits(1, 0, 10 * kGiB, 10 * kGiB, 0, err));
    CHECK(!ds41_tp_ram_fits(1, 0, 10 * kGiB, 20 * kGiB, 0, err));
    // the largest store that fits is what ram_tier_room leaves, to the byte
    const uint64_t room = basalt::core::ram_tier_room(160 * kGiB, basalt::core::plan_reserve(8 * kGiB), true);
    CHECK(ds41_tp_ram_fits(room, 0, 160 * kGiB, 0, 8 * kGiB, err));
    CHECK(!ds41_tp_ram_fits(room + 1, 0, 160 * kGiB, 0, 8 * kGiB, err));
}

void ram_deficit() {
    using basalt::core::pin_tracking_bytes;
    // what is over the room, to the byte, and nothing when every expert fits
    const uint64_t room = ds41_tp_ram_room(0, 110 * kGiB, 2 * kGiB, 2 * kGiB);
    CHECK(room == basalt::core::ram_tier_room(108 * kGiB - pin_tracking_bytes(2 * kGiB), 4 * kGiB, true));
    CHECK(ds41_tp_ram_deficit(room, 0, 110 * kGiB, 2 * kGiB, 2 * kGiB) == 0);
    CHECK(ds41_tp_ram_deficit(room + 7, 0, 110 * kGiB, 2 * kGiB, 2 * kGiB) == 7);
    // the budget is a second limit: the smaller one counts
    CHECK(ds41_tp_ram_deficit(100 * kGiB, 87 * kGiB, 160 * kGiB, 0, 2 * kGiB) == 13 * kGiB);
    CHECK(ds41_tp_ram_deficit(100 * kGiB, 100 * kGiB, 160 * kGiB, 0, 2 * kGiB) == 0);
    CHECK(ds41_tp_ram_room(200 * kGiB, 110 * kGiB, 2 * kGiB, 2 * kGiB) == room);
    // what is pending counts byte for byte, with its tracking
    CHECK(ds41_tp_ram_room(0, 110 * kGiB + kGiB + pin_tracking_bytes(3 * kGiB) - pin_tracking_bytes(2 * kGiB), 3 * kGiB, 2 * kGiB) == room);
    CHECK(ds41_tp_ram_deficit(5, 0, 10 * kGiB, 20 * kGiB, 0) == 5);   // no room at all
    for (uint64_t avail = 90; avail <= 130; avail += 5)               // both answers agree
        for (const uint64_t budget : {uint64_t(0), 80 * kGiB, 120 * kGiB}) {
            std::string err;
            const uint64_t want = 100 * kGiB;
            CHECK(ds41_tp_ram_fits(want, budget, avail * kGiB, kGiB, 2 * kGiB, err) ==
                  (ds41_tp_ram_deficit(want, budget, avail * kGiB, kGiB, 2 * kGiB) == 0));
        }
}

void prompt_chunks() {
    using tp2_batch::fast_chunk_sizes;
    using V = std::vector<int>;
    CHECK(fast_chunk_sizes(63).empty() && fast_chunk_sizes(64) == V{64} && fast_chunk_sizes(100) == V{100});
    CHECK((fast_chunk_sizes(1000) == V{1000, 500, 250, 125}));
    CHECK((fast_chunk_sizes(5000) == V{5000, 2512, 1680, 1264, 1250, 625, 312, 156, 78}));   // 5 passes take 1000: too small
    CHECK(fast_chunk_sizes(8192).front() == 8192 && fast_chunk_sizes(8193).front() == 4112);   // 2 even passes, not 8192 + 1
    for (int n = 64; n < 40000; n += 37) {
        const V v = fast_chunk_sizes(n);
        CHECK(!v.empty() && v.front() <= tp2_batch::kFastMaxChunk && v.back() >= tp2_batch::kFastMinTokens && v.back() < 128);
        CHECK((n + v.front() - 1) / v.front() == (n + tp2_batch::kFastMaxChunk - 1) / tp2_batch::kFastMaxChunk);   // the fewest passes
        for (size_t i = 1; i < v.size(); ++i) CHECK(v[i] < v[i - 1]);
    }
    const auto min_of = [](const char* s) { return setenv("BASALT_TP2_FAST_LEND_MIN", s, 1), tp2_batch::fast_lend_min_tokens(); };
    CHECK(tp2_batch::fast_lend_min_tokens() == 1024 && min_of("512") == 512 && min_of("1") == 16 && min_of("x") == 1024);
    unsetenv("BASALT_TP2_FAST_LEND_MIN");
}

void loan_sizes() {
    constexpr uint64_t M = 1ull << 20;
    using V = std::vector<uint64_t>;
    const auto with = [](const char* s) { return setenv("BASALT_TP2_FAST_LEND_MIB", s, 1), tp2_loan_sizes(); };
    CHECK((tp2_loan_sizes() == V{2048 * M, 1024 * M, 512 * M}));
    CHECK((with("9999") == V{2560 * M, 2048 * M, 1024 * M, 512 * M}) && (with("1536") == V{1536 * M, 1024 * M, 512 * M}));
    CHECK(with("1") == V{512 * M} && tp2_lend_bytes() == 512 * M);
    unsetenv("BASALT_TP2_FAST_LEND_MIB");
}

void engram_split() {
    constexpr uint64_t E = 5120, C = 6144, R = 5 * E, B = R * (C / 32 * 33);
    CHECK(tp2_engram_kv_splits(kMXFP8, {C, R}, B, E));
    CHECK(!tp2_engram_kv_splits(kQ8_0, {C, R}, B, E) && !tp2_engram_kv_splits(kBF16, {C, R}, C * R * 2, E));   // no strided product
    CHECK(!tp2_engram_kv_splits(kMXFP8, {C, R}, B + 1, E) && !tp2_engram_kv_splits(kMXFP8, {C, R, 1}, B, E));
    CHECK(!tp2_engram_kv_splits(kMXFP8, {C, R - 128}, (R - 128) * (C / 32 * 33), E) && !tp2_engram_kv_splits(kMXFP8, {R, C}, B, E));
    CHECK(!tp2_engram_kv_splits(kMXFP8, {C, 5 * 128}, 5 * 128 * (C / 32 * 33), 128));   // its halves are not whole MMQ blocks
    setenv("BASALT_TP2_ENGRAM_SPLIT", "0", 1);
    CHECK(!tp2_engram_kv_splits(kMXFP8, {C, R}, B, E));
    setenv("BASALT_TP2_ENGRAM_SPLIT", "1", 1);
    CHECK(tp2_engram_kv_splits(kMXFP8, {C, R}, B, E));
    unsetenv("BASALT_TP2_ENGRAM_SPLIT");
}

void tail_layers() {
    std::vector<int> v;
    CHECK(parse_tail_layers("0-2:4,4:2,5-5:0", 7, v) && (v == std::vector<int>{4, 4, 4, -1, 2, 0, -1}));
    CHECK(parse_tail_layers("0-19:4,20-39:2", 40, v) && v[0] == 4 && v[19] == 4 && v[20] == 2 && v[39] == 2);
    for (const char* bad : {"", "3", "3:", ":4", "2-1:4", "0-7:4", "7:1", "0:4,", "0:4;1:2", "-1:2", "0:-1", "0 :4", "0:17", "a:1",
                            "99999999999999999999:1"})
        CHECK(!parse_tail_layers(bad, 7, v) && v.empty());
}

}  // namespace

int main() {
    split_types();
    exact_slots();
    ram_fits();
    ram_deficit();
    prompt_chunks();
    loan_sizes();
    engram_split();
    tail_layers();
    std::printf("%s\n", g_fail ? "tp_config_test: FAILED" : "tp_config_test: ok");
    return g_fail ? 1 : 0;
}
