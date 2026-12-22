// src/models/deepseek41/tp_experts_home_test.cpp - the TP=2 expert store with RAM too small for every expert, on the CPU
// alone (tp_experts_fake.hpp): which experts live on a card alone, the start that loads them there, the promotions, lends and
// reclaims around them, and re-homing: the RAM copies that move from hot experts to cold ones.
#include "models/deepseek41/tp_experts_fake.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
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

// ---- re-homing

void test_pool() {
    HomePool p;
    const uint64_t sizes[] = {552, 589, 608, 645, 663, 700, 718, 755, 774, 829};
    std::vector<uint8_t> mem(1000 * 1000);
    std::multimap<uint64_t, uint8_t*> free;   // what the pool should hold
    std::vector<Home> out;
    Rng rnd{3};
    for (int i = 0; i < 1000; ++i) out.push_back({mem.data() + i * 1000, sizes[rnd.below(10)]});
    std::vector<std::pair<Home, uint32_t>> parked;
    Home h;
    CHECK(!p.take(1, h));
    for (int it = 0; it < 20000; ++it) {
        const int what = rnd.below(8);
        if (what < 3 && !out.empty()) {
            const size_t i = (size_t) rnd.below((int) out.size());
            std::swap(out[i], out.back());
            if (what == 0) p.put(out.back()), free.emplace(out.back().cap, out.back().ptr);
            else p.park(out.back()), parked.push_back({out.back(), 15});
            out.pop_back();
        } else if (what == 3) {   // each event has to report once, in any order, over any number of passes
            const uint32_t done = (uint32_t) rnd.below(16);
            p.next_pass(done);
            std::erase_if(parked, [&](auto& x) {
                if ((x.second &= ~done) != 0) return false;
                return free.emplace(x.first.cap, x.first.ptr), true;
            });
        } else {
            const uint64_t want = (uint64_t) (500 + rnd.below(400));
            const auto best = free.lower_bound(want);
            const bool got = p.take(want, h);
            CHECK(got == (best != free.end()));
            if (!got) continue;
            CHECK(h.cap == best->first);   // its own size, else the next larger one, whole
            auto at = free.lower_bound(h.cap);
            while (at != free.end() && at->second != h.ptr) ++at;
            CHECK(at != free.end() && at->first == h.cap);
            if (at != free.end()) free.erase(at);
            out.push_back(h);
        }
        CHECK(p.free() == free.size() && p.parked() == parked.size());
    }
}

void test_donors() {
    const int64_t one = kScoreOne;
    std::vector<RehomeCand> cold = {{0, 0, 2 * one, 5, 700}, {1, 1, 0, 9, 800}, {2, 0, 0, 3, 600}, {3, 0, 0, 3, 900}};
    rehome_order(cold, 3, false);
    CHECK(cold.size() == 3 && cold[0].idx == 2 && cold[1].idx == 3 && cold[2].idx == 1);   // by score, use, index
    std::vector<RehomeCand> hot = {{10, 0, 4 * one, 1, 650}, {11, 1, 9 * one, 1, 700}, {12, 1, 5 * one, 1, 950}, {13, 0, 5 * one, 2, 950}};
    rehome_order(hot, 9, true);
    CHECK(hot[0].idx == 11 && hot[1].idx == 13 && hot[2].idx == 12 && hot[3].idx == 10);
    const auto yes = [](int32_t) { return true; };
    CHECK((pick_donors(cold, hot, 0, 9, yes) == std::vector<int32_t>{11, 13, 12}));   // each holds the one it is for
    CHECK((pick_donors(cold, hot, 1, 1, yes) == std::vector<int32_t>{13}));
    CHECK((pick_donors(cold, hot, 0, 9, [](int32_t i) { return i != 13; }) == std::vector<int32_t>{11, 12}));
    for (RehomeCand& c : cold) c.score = 6 * one;
    CHECK(pick_donors(cold, hot, 0, 9, yes).empty());   // nobody leads by the margin
    CHECK((pick_donors(cold, hot, 0, 9, yes, 3) == std::vector<int32_t>{11}));   // 9 leads 6 by 3
    CHECK(parse_rehome_env().hot == 64 && parse_rehome_env().margin == 4);
    setenv("BASALT_TP2_REHOME_HOT", "256", 1), setenv("BASALT_TP2_REHOME_MARGIN", "0", 1);
    CHECK(parse_rehome_env().hot == 256 && parse_rehome_env().margin == 1);
    unsetenv("BASALT_TP2_REHOME_HOT"), unsetenv("BASALT_TP2_REHOME_MARGIN");
}

// The bus fetch takes first what would earn a place on a card: more lookups than the coldest expert that can leave.
void test_fetch_bar() {
    const uint8_t owner[4] = {ds::kDsOwnerR0, ds::kDsOwnerR1, ds::kDsOwnerCpu, ds::kDsOwnerCpu};
    const uint64_t bytes[4] = {256, 256, 256, 512}, stamp[4] = {}, bank[2] = {1 << 20, 1 << 20};
    const uint16_t looks[4] = {0, 5, 3, 6};
    const uint32_t weight[4] = {kScoreOne, kScoreOne, kScoreOne, kScoreOne};
    const int32_t ids[2] = {2, 3};
    std::vector<uint8_t> mem(2 << 20);
    uint8_t* const slot[2] = {mem.data(), mem.data() + (1 << 20)};
    const auto first = [&](bool sole0) {   // the one expert fetched when the budget is one of two
        std::vector<FetchCand> c;
        std::vector<int32_t> pos(4, -1);
        uint32_t tick = 0;
        ds::DsTpExpertStore::FetchPlan out;
        out.clear(4);
        const int n = select_fetch_plan(0, 4, 1, ids, 2, owner, bytes, looks, weight, 2, stamp, 0, false, 1.0f, 1.0f, tick, slot, bank,
                                        c, pos, out, [&](size_t x) { return x != 0 || !sole0; });
        CHECK(n == 1);
        return out.items[0].empty() ? out.items[1].at(0).expert : out.items[0].at(0).expert;
    };
    CHECK(first(false) == 2);   // both beat expert 0, the smaller goes first
    CHECK(first(true) == 3);    // expert 0 cannot leave: only 3 beats expert 1
}

std::vector<uint8_t> sole_map(const Rig& t) {
    std::vector<uint8_t> m;
    for (int x = 0; x < NL * NE; ++x) m.push_back(!t.s->host_blob(x / NE, x % NE));
    return m;
}
int count_ops(char kind) {
    return (int) std::count_if(g.ops.begin(), g.ops.end(), [&](const Op& o) { return o.kind == kind; });
}
void rehoming(const char* on) { setenv("BASALT_TP2_REHOME", on, 1); }

/// A long drifting run: how often its picks are on the cards, with re-homing and without it.
double drift(bool on, bool bus) {
    rehoming(on ? "1" : "0");
    Rig t(2, 1, bus, 16);
    short_of(t, 200);
    CHECK(t.start());
    const uint64_t ram = g.ram_bytes;
    const int64_t alone = t.s->sole_count();
    const auto start = sole_map(t);
    Rng rnd{17};
    int64_t hits = 0, n = 0;
    int per_pass = 0;
    for (int w = 0; w < 900; ++w) {
        for (int l = 0; l < NL; ++l) {
            int32_t ids[2 * K];
            for (int32_t& id : ids) {
                const int u = rnd.below(1000);
                id = (NE - 1 - (u * u / 1000) * 40 / 1000 + (w / 150) * 25) % NE;
                hits += t.s->owner(l, id) != kDsOwnerCpu, ++n;
            }
            t.s->record_picks(l, ids, 2 * K);
        }
        g.ops.clear();
        t.promote();
        per_pass = std::max(per_pass, count_ops('d'));
        CHECK(t.s->sole_count() >= alone && t.s->sole_count() <= alone + (int64_t) (kHomesOut + 2 * kRescuesPerCard));
        for (int r = 0; r < 2; ++r) CHECK(t.s->lendable_bytes(r) >= 64 * kMiB);
        if (w % 150 == 75) t.settle(), check_bytes(t);
        if (w % 300 == 200)   // a prompt's loan and its return
            for (int r = 0; r < 2; ++r)
                CHECK(t.s->lend(r, 64 * kMiB, t.st[r], t.worker, t.err) && t.s->reclaim(r, t.st[r], t.worker, t.err));
    }
    t.settle();
    check_bytes(t);
    CHECK(g.ram_bytes == ram);   // the same homes, in other hands
    CHECK((sole_map(t) != start) == on && (per_pass > 0) == on && per_pass <= (int) (2 * kRescuesPerCard));
    t.s->note_layer_stats(hits, 0, n - hits);
    t.s->log_tier_final();
    return (double) hits / (double) n;
}

void test_drift() {
    const double off = drift(false, false), on = drift(true, false), bus = drift(true, true);
    std::printf("a drifting stream: %.1f%% on the cards without re-homing, %.1f%% with it, %.1f%% beside the bus\n", 100 * off, 100 * on, 100 * bus);
    CHECK(on > off && bus > off);
}

/// Runs windows until a pass gives up a home; the number of passes, -1 if none does.
int until_donated(Rig& t, Rng& rnd) {
    const int64_t was = t.s->sole_count();
    for (int w = 0; w < 200; ++w) {
        g.ops.clear();
        window(t, rnd, 0);
        if (t.s->sole_count() > was) return w;
    }
    return -1;
}

// A home that was given up is not written while any of the four fetch events may cover a read of it.
void test_parked() {
    rehoming("1");
    for (int late = 0; late < 4; ++late) {
        Rig t(2, 1, /*bus=*/true, 16);
        short_of(t, 200);
        CHECK(t.start());
        // fetches on both cards from both banks, so each event covers one
        cudaEvent_t ev[4] = {};
        for (int l = 2; l < 4; ++l) {
            int32_t ids[2 * K];
            for (int i = 0; i < 2 * K; ++i) ids[i] = t.find(l, kDsOwnerCpu, i % 8);
            ds::DsTpExpertStore::FetchPlan fp;
            CHECK(t.s->plan_fetch(l, ids, 2, fp) == 2 && fp.count(0) == 1 && fp.count(1) == 1);
            t.worker.run_pair([&] { const core::OnDevice d(0); CHECK(t.s->issue_fetch(0, fp, fp.bank_slot, t.err)); },
                              [&] { CHECK(t.s->issue_fetch(1, fp, fp.bank_slot, t.err)); });
            for (const Op& o : g.ops)
                if (o.kind == 'r') ev[2 * (stream_dev(o.st)) + fp.bank_slot] = o.ev;
        }
        for (const cudaEvent_t e : ev) CHECK(e != nullptr);
        g.pending = {ev[late]};
        Rng rnd{23};
        const int64_t alone = t.s->sole_count();
        CHECK(until_donated(t, rnd) >= 0 && count_ops('d') == 0);   // never in the pass that gave it up
        for (int w = 0; w < 40; ++w) {
            window(t, rnd, 0);
            CHECK(count_ops('d') == 0 && t.s->sole_count() <= alone + (int64_t) kHomesOut);
        }
        g.pending.clear();
        g.broken = {ev[late]};   // an error is no completion
        window(t, rnd, 0);
        CHECK(count_ops('d') == 0);
        g.broken.clear();
        window(t, rnd, 0);
        CHECK(count_ops('d') > 0);
        t.settle();
        check_bytes(t);
    }
}

// A rescue under way when something else wants the copy stream, and the copies that fail.
void test_rescue_ends() {
    rehoming("1");
    Rig t;
    short_of(t, 200);
    CHECK(t.start());
    const int64_t first = t.s->sole_count();
    Rng rnd{29};
    const auto to_rescue = [&] {   // leaves a rescue in the running batch
        for (int w = 0; w < 400; ++w) {
            g.ops.clear();
            g.events_ready = true;
            window(t, rnd, w, 2);
            if (count_ops('d') > 0) return true;
        }
        return false;
    };
    for (int how = 0; how < 4; ++how) {
        CHECK(to_rescue());
        g.events_ready = false;
        const auto alone = sole_map(t);
        const int64_t n = t.s->sole_count();
        const int outs = count_ops('d');
        window(t, rnd, 0);   // still running: nobody has the new home yet
        CHECK(std::count(alone.begin(), alone.end(), 1) == n);
        if (how == 0) t.settle();
        else if (how < 3) CHECK(t.s->lend(how - 1, 32 * kMiB, t.st[how - 1], t.worker, t.err) && t.s->reclaim(how - 1, t.st[how - 1], t.worker, t.err));
        else {   // the batch ends in an error: its promotions and rescues are both undone
            for (const Op& o : g.ops)
                if (o.kind == 'r') g.broken.push_back(o.ev);
            window(t, rnd, 0);
            g.broken.clear();
            const auto now = sole_map(t);
            for (size_t x = 0; x < now.size(); ++x) CHECK(!alone[x] || now[x]);
        }
        g.events_ready = true;
        t.settle();
        const auto now = sole_map(t);
        int landed = 0;
        for (size_t x = 0; x < now.size(); ++x) landed += alone[x] && !now[x];
        CHECK(how == 1 || how == 2 ? landed > 0 : how == 3 || landed >= outs);
        check_bytes(t);
    }
    // a refused copy to RAM: the promotions of the batch stand, the expert stays alone, the home is used later
    int refused = 0;
    for (int w = 0; w < 400 && refused < 3; ++w) {
        const auto alone = sole_map(t);
        g.ops.clear();
        g.outs_left = 0;
        window(t, rnd, w, 2);
        const bool hit = g.outs_left < 0;
        g.outs_left = -1;
        if (!hit) continue;
        ++refused;
        const auto now = sole_map(t);
        for (size_t x = 0; x < now.size(); ++x) CHECK(!alone[x] || now[x] || count_ops('d') > 0);
        t.settle();
        check_bytes(t);
    }
    CHECK(refused == 3 && to_rescue());
    t.settle();
    // one that never works ends re-homing, not the promotions
    for (int w = 0; w < 600; ++w) {
        g.outs_left = 0;
        window(t, rnd, w, 2);
    }
    g.outs_left = -1;
    g.ops.clear();
    int64_t up = 0;
    for (int w = 0; w < 200; ++w) window(t, rnd, w, 2), up += count_ops('c');
    CHECK(count_ops('d') == 0 && up > 0);
    CHECK(t.s->sole_count() <= first + (int64_t) kHomesOut);   // no failed copy lost its home
    t.settle();
    check_bytes(t);
}

// Nothing to weigh by after a new conversation's reset, and nothing at all with a frozen store or RAM for every expert.
void test_quiet() {
    rehoming("1");
    {
        Rig t;
        short_of(t, 200);
        CHECK(t.start());
        Rng rnd{31};
        CHECK(until_donated(t, rnd) >= 0);
        t.settle();
        t.s->reset_usage();
        const auto was = sole_map(t);
        g.ops.clear();
        for (int i = 0; i < 5; ++i) CHECK(t.promote() == 0);
        CHECK(count_ops('d') == 0 && count_ops('c') == 0 && sole_map(t) == was);
    }
    for (const bool frozen : {true, false}) {
        Rig t;
        if (frozen) short_of(t, 200);
        t.cfg.diag_tier_frozen = frozen;
        CHECK(t.start());
        const auto was = sole_map(t);
        Rng rnd{37};
        g.ops.clear();
        for (int w = 0; w < 200; ++w) window(t, rnd, w);
        CHECK(count_ops('d') == 0 && sole_map(t) == was);
    }
}

}  // namespace

int main() {
    rehoming("0");
    const std::pair<const char*, void (*)()> tests[] = {
        {"choice", test_choice}, {"start", test_start}, {"static", test_static}, {"lend", test_lend},
        {"pool", test_pool},     {"donors", test_donors}, {"drift", test_drift},   {"parked", test_parked},
        {"bar", test_fetch_bar},
        {"rescues", test_rescue_ends}, {"quiet", test_quiet}};
    for (const auto& [name, fn] : tests) {
        const int was = g_bad;
        fn();
        std::printf("%-8s %s\n", name, g_bad == was ? "ok" : "FAIL");
        std::fflush(stdout);
    }
    std::printf("%s\n", g_bad ? "FAILED" : "all passed");
    return g_bad ? 1 : 0;
}
