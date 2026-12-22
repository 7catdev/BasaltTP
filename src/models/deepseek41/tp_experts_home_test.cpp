// src/models/deepseek41/tp_experts_home_test.cpp - the TP=2 expert store with RAM too small for every expert, on the CPU
// alone (tp_experts_fake.hpp): which experts live on a card alone, the start that loads them there, and the promotions,
// lends and reclaims around them.
#include "models/deepseek41/tp_experts_fake.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---- the choice at the model's geometry

constexpr uint64_t kGiB = 1ull << 30;

struct Shape { const char* name; std::vector<uint64_t> sizes; };

void check_choice(const std::vector<uint64_t>& len, const SeedPlan& seeds, const SoleInput& in, const SolePlan& p) {
    constexpr size_t L = 40, E = 384;
    uint64_t left[L] = {}, sole[L] = {}, held[L] = {}, bytes = 0;
    int64_t n = 0;
    for (const Place& x : seeds.places) held[(size_t) x.idx / E] += len[(size_t) x.idx];
    const uint64_t line[2] = {loan_line(in.arena[0], in.seg[0], p.loan), loan_line(in.arena[1], in.seg[1], p.loan)};
    for (size_t i = 0; i < L * E; ++i) {
        const int32_t at = p.place.empty() ? -1 : p.place[i];
        if (at < 0) {
            left[i / E] += len[i];
            continue;
        }
        const Place& x = seeds.places[(size_t) at];
        CHECK((size_t) x.idx == i && x.off + len[i] <= line[x.rank]);   // a loan never reaches it
        sole[i / E] += len[i], bytes += len[i], ++n;
    }
    uint64_t ram = 0;
    for (size_t l = 0; l < L; ++l) {
        ram += core::ram_padded(left[l]);
        CHECK(sole[l] * kSoleOf <= held[l] * kSolePart);
    }
    CHECK(ram == p.ram && n == p.n && bytes == p.bytes);
    CHECK(p.short_of == (ram > in.room ? ram - in.room : 0));
}

void test_choice() {
    const Shape shapes[] = {{"5 sizes", {7417344, 7970304, 8523264, 9076224, 9629184}},
                            {"10 sizes", {5529600, 5898240, 6082560, 6451200, 6635520, 7004160, 7188480, 7557120, 7741440, 8294400}}};
    for (const Shape& s : shapes) {
        constexpr int L = 40, E = 384;
        std::vector<uint64_t> len;
        std::vector<int32_t> rank;
        uint64_t whole = 0;
        for (int l = 0; l < L; ++l) {
            uint64_t layer = 0;
            for (int e = 0; e < E; ++e) {
                const uint64_t u = mix((uint64_t) (l * E + e)) % 100;   // most experts of the small sizes, as in the packs
                len.push_back(s.sizes[(size_t) (u * u * s.sizes.size() / 10000)]);
                rank.push_back((e * 7 + l) % E);
                layer += len.back();
            }
            whole += core::ram_padded(layer);
        }
        SeedInput si;
        si.n_layers = L, si.n_expert = E, si.len = &len, si.rank = &rank;
        si.arena[0] = 8 * kGiB, si.arena[1] = 303 * kSegBytes;   // 9.47 GiB
        for (auto& c : si.counts) c.assign((size_t) L, E);
        const SeedPlan seeds = plan_seed(si);
        SoleInput in;
        in.n_layers = L, in.n_expert = E, in.bytes = &len, in.len = &len, in.places = &seeds.places, in.loans = ds::DsTpExpertConfig{}.loans;
        for (int r = 0; r < 2; ++r) in.arena[r] = seed_arena_bytes(si, seeds, r, kSegBytes), in.seg[r] = kSegBytes;
        CHECK(in.arena[0] == si.arena[0] && in.arena[1] == si.arena[1]);
        in.room = whole;
        const SolePlan none = choose_sole(in);
        CHECK(none.place.empty() && none.n == 0 && none.ram == whole && none.short_of == 0);
        in.room = whole - 1;   // one byte short takes one expert off the RAM: the hottest of all
        const SolePlan one = choose_sole(in);
        CHECK(one.n == 1 && one.place[(size_t) seeds.places[0].idx] == 0);
        uint64_t loan = in.loans.front();
        for (const uint64_t d : {1, 5, 8, 12, 13, 14, 15, 16, 20}) {
            in.room = whole - d * kGiB;
            const SolePlan p = choose_sole(in);
            check_choice(len, seeds, in, p);
            CHECK(p.loan <= loan);   // the larger the deficit, the smaller the loan
            loan = p.loan;
            if (d <= 12) CHECK(p.short_of == 0 && p.loan == 2 * kGiB && p.bytes < d * kGiB + 16 * kMiB);
            if (d == 20) CHECK(p.short_of > 3 * kGiB && p.loan == kGiB / 2);
            std::printf("%s, %2llu GiB short: %lld sole copies, %s, loan line %s, still short %s\n", s.name, (unsigned long long) d,
                        (long long) p.n, gib_text(p.bytes).c_str(), gib_text(p.loan).c_str(), gib_text(p.short_of).c_str());
        }
    }
    CHECK(loan_line(100 * kSegBytes, kSegBytes, 100 * kSegBytes) == 0 && loan_line(0, 0, 0) == 0);
    CHECK(loan_line(100 * kSegBytes, kSegBytes, 1) == arena_limit(99 * kSegBytes));   // whole segments, as lend() rounds
}

// ---- the store

uint64_t rig_ram(const Rig& t) {
    uint64_t n = 0;
    for (const ds::ExpertLayer& el : t.cfg.layers) n += core::ram_padded(el.total_bytes(NE));
    return n;
}
/// The rig `mib` short of RAM, with cards that can lend 64 or else 32 MiB.
void short_of(Rig& t, uint64_t mib) {
    t.cfg.resident_budget = rig_ram(t) - mib * kMiB;
    t.cfg.loans = {64 * kMiB, 32 * kMiB};
}
/// Every byte is the pack's: in each RAM copy and on each card. No two RAM copies share bytes.
void check_bytes(Rig& t) {
    t.check();
    std::vector<uint8_t> b;
    std::vector<std::pair<const uint8_t*, uint64_t>> at;
    int64_t sole = 0;
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NE; ++e) {
            const uint8_t* h = t.s->host_blob(l, e);
            const int o = t.s->owner(l, e);
            make_blob(t.cfg.layers[(size_t) l], l, e, b);
            if (h) at.push_back({h, b.size()});
            else ++sole;
            if (h) CHECK(std::memcmp(h, b.data(), b.size()) == 0);
            if (o != kDsOwnerCpu) CHECK(std::memcmp(t.s->resident_dev(o, l, e), b.data(), b.size()) == 0);
        }
    CHECK(sole == t.s->sole_count());
    std::sort(at.begin(), at.end());
    for (size_t i = 1; i < at.size(); ++i) CHECK(at[i - 1].first + at[i - 1].second <= at[i].first);
}
/// A window of picks that drifts over a layer's experts, its promotions, and their end.
void window(Rig& t, Rng& rnd, int w, int step = 1) {
    for (int l = 0; l < NL; ++l) {
        int32_t ids[2 * K];
        for (int32_t& id : ids) {
            const int u = rnd.below(1000);
            id = (NE - 1 - (u * u / 1000) * 40 / 1000 + (w / 60) * 25 * step) % NE;
        }
        t.s->record_picks(l, ids, 2 * K);
    }
    t.promote();
}

void test_start() {
    for (const uint64_t mib : {1, 40, 150, 250}) {
        Rig t;
        short_of(t, mib);
        CHECK(t.start());
        CHECK(t.s->sole_count() > 0 && g.ram_bytes <= t.cfg.resident_budget);
        CHECK(g.ram_bytes + 4 * kMiB > t.cfg.resident_budget);   // and no more experts than needed gave up their RAM
        check_bytes(t);
        for (int r = 0; r < 2; ++r) CHECK(t.s->lendable_bytes(r) >= 64 * kMiB && t.s->lendable_bytes(r) % (32 * kMiB) == 0);
        t.s->log_summary("basalt deepseek41");
        std::printf("%llu MiB short: %lld sole copies\n", (unsigned long long) mib, (long long) t.s->sole_count());
    }
    {   // the smaller loan where the larger does not leave enough
        Rig t;
        short_of(t, 280);
        CHECK(t.start());
        CHECK(t.s->lendable_bytes(0) >= 32 * kMiB && t.s->lendable_bytes(1) >= 32 * kMiB);
        CHECK(t.s->lendable_bytes(0) < 64 * kMiB || t.s->lendable_bytes(1) < 64 * kMiB);
        check_bytes(t);
    }
    {   // more than the cards can hold alone: refused, with the size of it, nothing queued and no RAM taken
        Rig t;
        short_of(t, 380);
        core::LoadPlan plan;
        CHECK(!t.open(plan) && plan.items().empty() && g.ram_spans == 0);
        CHECK(t.err.find("--resident-budget-gib") != std::string::npos && t.err.find("GiB are short") != std::string::npos);
        std::printf("%s\n", t.err.c_str());
    }
    {   // a refused arena ends the start before any RAM is taken
        Rig t;
        short_of(t, 100);
        g.maps_left = 1;
        core::LoadPlan plan;
        CHECK(!t.open(plan) && plan.items().empty() && g.ram_spans == 0);
    }
}

void test_static() {
    Rig t;
    short_of(t, 150);
    CHECK(t.start());
    std::vector<int> sole;
    for (int x = 0; x < NL * NE; ++x)
        if (!t.s->host_blob(x / NE, x % NE)) sole.push_back(x);
    const auto was = t.placement();
    Rng rnd{5};
    int64_t moved = 0;
    for (int w = 0; w < 600; ++w) {
        const uint64_t epoch = t.s->owner_epoch();
        window(t, rnd, w);
        moved += t.s->owner_epoch() != epoch;
        for (const int x : sole) CHECK(t.s->owner(x / NE, x % NE) == was[(size_t) x].first && !t.s->host_blob(x / NE, x % NE));
    }
    t.settle();
    CHECK(moved > 100);
    check_bytes(t);
}

void test_lend() {
    Rig t;
    short_of(t, 150);
    CHECK(t.start());
    const auto was = t.placement();
    for (int r = 0; r < 2; ++r) {
        const uint64_t most = t.s->lendable_bytes(r), mapped = (uint64_t) t.s->total_bytes(r);
        CHECK(most >= 64 * kMiB && most < mapped);
        // past the last sole copy: refused, nothing changed
        for (const uint64_t n : {most + 1, mapped}) {
            t.err.clear();
            CHECK(!t.s->lend(r, n, t.st[r], t.worker, t.err) && t.err.find("no RAM copy") != std::string::npos);
            CHECK(t.placement() == was && t.s->lent_bytes(r) == 0 && t.s->lendable_bytes(r) == most);
        }
        CHECK(t.s->lend(r, most, t.st[r], t.worker, t.err) && t.s->lent_bytes(r) == most && t.s->lendable_bytes(r) == 0);
        check_bytes(t);
        CHECK(!t.s->lend(r, 1, t.st[r], t.worker, t.err) && t.s->lend(r, 0, t.st[r], t.worker, t.err));
        CHECK(t.s->reclaim(r, t.st[r], t.worker, t.err) && t.s->lent_bytes(r) == 0 && t.placement() == was);
    }
    check_bytes(t);
}

}  // namespace

int main() {
    setenv("BASALT_TP2_REHOME", "0", 1);
    const std::pair<const char*, void (*)()> tests[] = {
        {"choice", test_choice}, {"start", test_start}, {"static", test_static}, {"lend", test_lend}};
    for (const auto& [name, fn] : tests) {
        const int was = g_bad;
        fn();
        std::printf("%-8s %s\n", name, g_bad == was ? "ok" : "FAIL");
        std::fflush(stdout);
    }
    std::printf("%s\n", g_bad ? "FAILED" : "all passed");
    return g_bad ? 1 : 0;
}
