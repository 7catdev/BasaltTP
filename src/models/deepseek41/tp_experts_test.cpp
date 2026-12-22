// src/models/deepseek41/tp_experts_test.cpp - the TP=2 expert store on the CPU alone: the span allocator, the seeding, and
// the whole store (seeds, lookups, promotions, lends, the CPU rows) over a runtime made of host memory.
//
// The store is included, and tp_experts_fake.hpp defines the CUDA runtime and the `core` calls it makes, so the program
// links only kernels_cpu and platform.
#include "models/deepseek41/session_tp2_opt.hpp"
#include "models/deepseek41/tp_experts_fake.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>

namespace {

// ---- the span allocator, against a map of its 256-byte units

void test_spans() {
    SpanAlloc a;
    a.reset(4096);
    CHECK(a.alloc(1024, 4096) == 0 && a.alloc(1024, 4096) == 1024 && a.alloc(1024, 4096) == 2048);
    // [2048, 3072) and the free [3072, 4096) make 2048 bytes, but only 1536 of them lie below a limit of 3584
    CHECK(a.merged_span(2048, 1024, 4096) == 2048);
    CHECK(a.merged_span(2048, 1024, 3584) == 1536);
    CHECK(a.merged_span(2048, 1024, 2048) == 0);
    a.free(2048, 1024);
    CHECK(a.alloc(2048, 3584) == kNone && a.alloc(1536, 3584) == 2048);

    constexpr int U = 200;
    Rng rnd{1};
    std::vector<int> own((size_t) U, 0);   // 0 free, else a span's id
    std::map<int, std::pair<int, int>> live;
    a.reset(U * 256);
    int id = 0;
    for (int it = 0; it < 20000; ++it) {
        const uint64_t limit = (uint64_t) (U - rnd.below(60)) * 256;
        if (rnd.below(2) || live.empty()) {
            const int n = 1 + rnd.below(24);
            int widest = 0, run = 0;
            for (int u = 0; u < (int) (limit / 256); ++u) run = own[(size_t) u] ? 0 : run + 1, widest = std::max(widest, run);
            uint64_t off;
            if (rnd.below(3) == 0) {   // an exact place
                const int at = rnd.below(U);
                bool free = (uint64_t) (at + n) * 256 <= limit;
                for (int u = at; free && u < at + n; ++u) free = own[(size_t) u] == 0;
                off = a.take((uint64_t) at * 256, (uint64_t) n * 256, limit) ? (uint64_t) at * 256 : kNone;
                CHECK((off != kNone) == free);
            } else {
                off = a.alloc((uint64_t) n * 256, limit);
                CHECK((off != kNone) == (widest >= n));
            }
            if (off == kNone) continue;
            CHECK(off + (uint64_t) n * 256 <= limit);
            live[++id] = {(int) (off / 256), n};
            for (int u = 0; u < n; ++u) {
                CHECK(own[off / 256 + (size_t) u] == 0);
                own[off / 256 + (size_t) u] = id;
            }
        } else {
            auto v = live.begin();
            std::advance(v, rnd.below((int) live.size()));
            const auto [at, n] = v->second;
            const uint64_t room = a.merged_span((uint64_t) at * 256, (uint64_t) n * 256, limit);
            a.free((uint64_t) at * 256, (uint64_t) n * 256);
            for (int u = at; u < at + n; ++u) own[(size_t) u] = 0;
            live.erase(v);
            if (room > 0) {   // what merged_span promised is there, below the limit
                const uint64_t off = a.alloc(room, limit);
                CHECK(off != kNone);
                if (off != kNone) a.free(off, room);
            }
        }
        uint64_t n_free = 0;
        for (int o : own) n_free += o == 0 ? 256 : 0;
        CHECK(a.free_bytes() == n_free);
        for (size_t i = 1; i < a.spans().size(); ++i) CHECK(a.spans()[i - 1].off + a.spans()[i - 1].len < a.spans()[i].off);
    }
}

// ---- the seeding at the model's geometry

void test_seed() {
    constexpr int L = 40, E = 384;
    std::vector<uint64_t> len((size_t) L * E);
    for (size_t i = 0; i < len.size(); ++i) len[i] = align256((uint64_t) (5 + mix(i) % 5) * 1200007ull + 4321);
    std::vector<int32_t> rank;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) rank.push_back((e * 7 + l) % E);
    SeedInput in;
    in.n_layers = L, in.n_expert = E, in.len = &len, in.rank = &rank;
    in.arena[0] = 11776 * kMiB, in.arena[1] = 12800 * kMiB;
    for (auto& c : in.counts) c.assign((size_t) L, E);
    const SeedPlan p = plan_seed(in);

    std::vector<uint8_t> seen(len.size(), 0);
    std::vector<std::pair<uint64_t, uint64_t>> at[2];
    uint64_t used[2] = {0, 0}, early[2] = {0, 0}, layer_bytes[L] = {}, layer_used[2][L] = {};
    int hottest[2] = {0, 0};
    for (size_t i = 0; i < len.size(); ++i) layer_bytes[i / E] += len[i];
    for (const Place& x : p.places) {
        const size_t idx = (size_t) x.idx, l = idx / E;
        CHECK(!seen[idx]);   // on one card at most
        seen[idx] = 1;
        CHECK(x.off % 256 == 0);
        at[x.rank].push_back({x.off, x.off + len[idx]});
        used[x.rank] += len[idx];
        layer_used[x.rank][l] += len[idx];
        if (l < 8) early[x.rank] += len[idx];
        if ((int) (idx % E) == rank[l * E]) ++hottest[x.rank];
    }
    for (int r = 0; r < 2; ++r) {
        std::sort(at[r].begin(), at[r].end());
        for (size_t i = 1; i < at[r].size(); ++i) CHECK(at[r][i - 1].second <= at[r][i].first);
        CHECK(!at[r].empty() && at[r].back().second <= arena_limit(in.arena[r]));
        CHECK(used[r] + 64 * kMiB > in.arena[r]);   // the second pass leaves only the slack of a few experts
        CHECK(hottest[r] == L / 2);
        for (int l = 0; l < L; ++l) CHECK(layer_used[r][l] <= p.budget[r][l]);
    }
    CHECK(early[0] / (double) used[0] > 0.19 && early[0] / (double) used[0] < 0.23);
    CHECK(early[1] / (double) used[1] > 0.19 && early[1] / (double) used[1] < 0.23);
    double part[L] = {};
    for (int l = 0; l < L; ++l) part[l] = (double) (layer_used[0][l] + layer_used[1][l]) / layer_bytes[l];
    CHECK(part[0] > part[25] + 0.05 && part[19] > part[9] + 0.05);   // kLayerSlotWeights: 1.259 vs 0.868, 1.248 vs 0.878
    std::printf("seed 40 x 384: %lld + %lld experts, L0=%.1f%% L19=%.1f%% L25=%.1f%%\n", (long long) p.n[0],
                (long long) p.n[1], 100 * part[0], 100 * part[19], 100 * part[25]);
}

// ---- the store

void test_open() {
    {
        Rig t;
        CHECK(t.start());
        t.check();
        std::vector<uint8_t> b;
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e) {
                make_blob(t.cfg.layers[(size_t) l], l, e, b);
                CHECK(std::memcmp(b.data(), t.s->host_blob(l, e), b.size()) == 0 && t.s->host_pinned(l, e));
            }
        CHECK(t.s->total_bytes(0) == 256 * (int64_t) kMiB && t.s->total_bytes(1) == 128 * (int64_t) kMiB);
        CHECK(t.s->total_slots(0) == t.s->resident_count(0) && t.total() > 0 && t.total() < NL * NE);
        for (int l = 0; l < NL; ++l) CHECK(t.s->owner(l, 0) == l % 2);   // the hottest by index, the cards in turn
        CHECK(t.s->owner(NL, 0) == kDsOwnerCpu && t.s->owner(0, NE) == kDsOwnerCpu && !t.s->host_blob(-1, 0));
        t.s->log_summary("basalt deepseek41");
    }
    {   // a profile's order
        Rig t;
        const std::filesystem::path f = std::filesystem::temp_directory_path() / "ds41_tp_experts_test.profile";
        std::ofstream(f) << "x";
        t.cfg.expert_profile = f.string();
        CHECK(t.start());
        t.check(false);
        for (int l = 0; l < NL; ++l) CHECK(t.s->owner(l, NE - 1) == l % 2 && t.s->owner(l, 0) == kDsOwnerCpu);
        std::filesystem::remove(f);
    }
    {   // an exact count
        Rig t;
        t.cfg.expert_cache = 101;
        CHECK(t.start());
        CHECK(t.total() == 101 && t.s->resident_count(0) == 51 && t.s->total_slots(1) == 50);
        t.check(false);
    }
    {   // one that does not fit is refused
        Rig t;
        t.cfg.expert_cache = NL * NE;
        core::LoadPlan plan;
        CHECK(!t.open(plan) && t.err.find("--expert-cache") != std::string::npos);
    }
    {   // a fixed count a layer
        Rig t;
        t.cfg.diag_tier_vram = 9;
        CHECK(t.start());
        for (int l = 0; l < NL; ++l) CHECK(t.find(l, 0, 4) >= 0 && t.find(l, 0, 5) < 0 && t.find(l, 1, 3) >= 0 && t.find(l, 1, 4) < 0);
    }
    {   // everything on the CPU
        Rig t;
        t.cfg.diag_tier_vram = 0;
        CHECK(t.start());
        CHECK(t.total() == 0 && t.s->total_bytes(0) == 0 && g.ranges.empty());
        t.check();
    }
    {   // everything on the cards
        Rig t(4, 4);
        CHECK(t.start());
        CHECK(t.total() == NL * NE);
        t.check(false);
    }
    {   // RAM that does not hold every expert
        Rig t;
        const uint64_t was = basalt::platform::ram_reserve();
        basalt::platform::set_ram_reserve(1ull << 50);
        core::LoadPlan plan;
        CHECK(!t.open(plan) && plan.items().empty() && t.err.find("RAM") != std::string::npos);
        basalt::platform::set_ram_reserve(was);
    }
    for (const bool no_pack : {true, false}) {   // without the pack there are no SwiGLU limits; a card without room for its arena
        Rig t;
        if (no_pack) t.cfg.path = "other";
        else g.maps_left = 1;
        core::LoadPlan plan;
        CHECK(!t.open(plan));
    }
}

void test_promote() {
    Rig t;
    CHECK(t.start());
    const int l = 2, hot = t.find(l, kDsOwnerCpu, 5);
    const int64_t before = t.total();
    int32_t row[K] = {hot, t.find(l, 0), t.find(l, 1), -1, -1, -1};
    CHECK(t.promote() == 0);
    // T = 1 (<= 3): bypasses kAdmitMargin; async copy runs behind use_ev with NO main-stream wait on done_ev
    t.s->record_picks(l, row, K);
    const auto was = t.placement();
    g.ops.clear();
    g.events_ready = false;
    CHECK(t.promote() == 1);
    CHECK(t.s->owner(l, hot) == kDsOwnerCpu);   // stays CPU-owned while H2D copy is in-flight
    CHECK(t.s->owner(l, row[1]) == 0 && t.s->owner(l, row[2]) == 1);
    CHECK(g.ops.size() == 4);
    if (g.ops.size() == 4) {
        const std::vector<Op>& o = g.ops;
        CHECK(o[0].kind == 'r' && o[1].kind == 'w' && o[1].ev == o[0].ev && o[1].st != o[0].st);
        CHECK(o[2].kind == 'c' && o[2].st == o[1].st && o[3].kind == 'r' && o[3].st == o[1].st);
    }
    // still in-flight: does not publish or issue a second copy
    CHECK(t.promote() == 0 && t.s->owner(l, hot) == kDsOwnerCpu);
    // completes: next promote() publishes owner_ and off_
    g.events_ready = true;
    const uint64_t epoch = t.s->owner_epoch();
    CHECK(t.promote() == 0 && t.s->owner_epoch() != epoch);
    std::vector<int32_t> held((size_t) (NL * NE), 7);
    t.s->held_table(held.data());
    for (int x = 0; x < NL * NE; ++x) CHECK(held[(size_t) x] == (t.s->owner(x / NE, x % NE) == kDsOwnerCpu ? -1 : 0));
    const int r = t.s->owner(l, hot);
    CHECK(r == 0 || r == 1);
    CHECK(t.total() >= before);
    int gone = 0;
    for (int x = 0; x < NL * NE; ++x)
        gone += was[(size_t) x].first != kDsOwnerCpu && t.s->owner(x / NE, x % NE) == kDsOwnerCpu;
    CHECK(gone <= 1);
    t.check();

    // T = 4 (>= 4): enforces kAdmitMargin = 2 against cold resident
    const int l2 = 1, hot2 = t.find(l2, kDsOwnerCpu, 5);
    int32_t row4[4 * K];
    std::fill(row4, row4 + 4 * K, -1);
    row4[0] = hot2;
    t.s->record_picks(l2, row4, 4 * K);
    CHECK(t.promote() == 0 && t.s->owner(l2, hot2) == kDsOwnerCpu);
    // reset_usage() clears stale look counts without evicting residents
    const int64_t keep_tot = t.total();
    t.s->reset_usage();
    CHECK(t.total() == keep_tot);
    t.s->record_picks(l2, row4, 4 * K);
    CHECK(t.promote() == 0 && t.s->owner(l2, hot2) == kDsOwnerCpu);
    t.s->record_picks(l2, row4, 4 * K);
    CHECK(t.promote() == 1);
    t.settle();
    CHECK(t.s->owner(l2, hot2) != kDsOwnerCpu);
    t.check();

    // drifting stream: settled stream converges to hot set
    Rng rnd{7};
    int64_t hits[2] = {0, 0}, n[2] = {0, 0}, moved = 0;
    for (int w = 0; w < 600; ++w) {
        for (int x = 0; x < NL; ++x) {
            int32_t ids[2 * K];
            for (int32_t& id : ids) {
                const int u = rnd.below(1000);
                id = (NE - 1 - (u * u / 1000) * 40 / 1000 + (w / 300) * 20) % NE;
                hits[w >= 200 && w < 300] += t.s->owner(x, id) != kDsOwnerCpu;
                ++n[w >= 200 && w < 300];
            }
            t.s->record_picks(x, ids, 2 * K);
        }
        moved += t.promote();
        if (w % 50 == 0) t.settle(), t.check();
    }
    t.settle();
    t.check();
    CHECK(moved > 0 && (double) hits[1] / n[1] > 0.8);
    std::printf("promotions: %lld, %.0f%% of the settled stream on the cards\n", (long long) moved,
                100.0 * hits[1] / n[1]);

    // a refused copy reverts that card's inflight entries while the other card publishes
    const auto promote_all = [&](int layer) {
        for (int i = 0; i < 16; ++i)
            for (int e = 0; e < NE; e += K) {
                int32_t ids[K];
                for (int j = 0; j < K; ++j) ids[j] = e + j < NE && t.s->owner(layer, e + j) == kDsOwnerCpu ? e + j : -1;
                t.s->record_picks(layer, ids, K);
            }
    };
    promote_all(3);
    g.copies_left = 1;
    const auto prev = t.placement();
    const int done = t.promote();
    t.settle();
    int arrived = 0;
    for (int x = 0; x < NL * NE; ++x)
        arrived += prev[(size_t) x].first == kDsOwnerCpu && t.s->owner(x / NE, x % NE) != kDsOwnerCpu;
    CHECK(done == arrived);
    g.copies_left = -1;
    t.check();
}

void test_frozen() {
    Rig t;
    t.cfg.diag_tier_frozen = true;
    CHECK(t.start() && t.s->is_frozen());
    const auto was = t.placement();
    for (int i = 0; i < 20; ++i)
        for (int l = 0; l < NL; ++l) {
            const int32_t ids[K] = {t.find(l, kDsOwnerCpu), t.find(l, kDsOwnerCpu, 1), 0, 1, 2, 3};
            t.s->record_picks(l, ids, K);
            CHECK(t.promote() == 0);
        }
    // a lend and its reclaim put every expert back where it was (kSegBytes = 32 MiB)
    for (int r = 0; r < 2; ++r) {
        CHECK(t.s->lend(r, 1, t.st[r], t.worker, t.err));
        CHECK(t.s->lent_bytes(r) == 32 * kMiB);
        t.check(false);
    }
    CHECK(t.s->lend(1, t.s->total_bytes(1), t.st[1], t.worker, t.err));
    CHECK(t.s->resident_count(1) == 0 && t.s->total_slots(1) == 0 && t.s->resident_count(0) > 0);
    for (int r = 0; r < 2; ++r) CHECK(t.s->reclaim(r, t.st[r], t.worker, t.err) && t.s->lent_bytes(r) == 0);
    t.check();
    CHECK(t.placement() == was);
}

void test_lend() {
    Rig t;
    CHECK(t.start());
    const auto was = t.placement();
    const uint64_t free0 = g.free[0];
    CHECK(t.s->lend(0, 0, t.st[0], t.worker, t.err) && t.s->reclaim(0, t.st[0], t.worker, t.err));
    CHECK(!t.s->lend(0, 257 * kMiB, t.st[0], t.worker, t.err) && t.placement() == was && t.s->lent_bytes(0) == 0);
    CHECK(!t.s->lend(2, 1, t.st[0], t.worker, t.err));

    // the first release is refused: nothing changed
    g.unmaps_left = 0;
    CHECK(!t.s->lend(0, 200 * kMiB, t.st[0], t.worker, t.err));
    CHECK(t.placement() == was && t.s->lent_bytes(0) == 0);
    t.check();
    // the second one is: only the top 32 MiB segment released before the refusal
    g.unmaps_left = 1;
    CHECK(!t.s->lend(0, 200 * kMiB, t.st[0], t.worker, t.err));
    g.unmaps_left = -1;
    CHECK(t.s->lent_bytes(0) == 32 * kMiB && t.s->resident_count(0) > 0 && g.free[0] == free0 + 32 * kMiB);
    t.check();

    // promotions while a card is short: they stay below its limit and cost no expert
    for (int i = 0; i < 40; ++i) {
        for (int l = 0; l < NL; ++l) {
            int32_t ids[K];
            for (int j = 0; j < K; ++j) ids[j] = NE - 1 - (i / 4 * K + j) % 60;
            t.s->record_picks(l, ids, K);
        }
        t.promote();
        t.settle();
        t.check(false);
    }
    t.check();

    CHECK(t.s->lend(0, 224 * kMiB, t.st[0], t.worker, t.err) && t.s->resident_count(0) == 0 && t.s->total_bytes(0) == 0);
    t.check();
    // part of the memory is taken by someone else: a part comes back now, the rest later
    g.free[0] -= 100 * kMiB;
    CHECK(t.s->reclaim(0, t.st[0], t.worker, t.err) && t.s->lent_bytes(0) > 0 && t.s->lent_bytes(0) < 256 * kMiB);
    t.check();
    g.free[0] += 100 * kMiB;
    // a refused copy leaves the experts to the CPU, and the next reclaim brings them
    g.copies_left = 3;
    const int64_t half = t.s->resident_count(0);
    CHECK(!t.s->reclaim(0, t.st[0], t.worker, t.err) && t.s->resident_count(0) == half);
    g.copies_left = -1;
    t.check();
    CHECK(t.s->reclaim(0, t.st[0], t.worker, t.err) && t.s->lent_bytes(0) == 0 && t.s->resident_count(0) > half);
    CHECK(g.free[0] == free0);
    t.check();
}

// ---- the CPU rows, against each pair computed alone

void test_cpu() {
    Rig t;
    CHECK(t.start());
    constexpr int T = 37;
    std::vector<float> x((size_t) T * W), rows((size_t) T * K * W), want((size_t) W);
    Rng rnd{11};
    for (float& v : x) v = (float) (rnd.below(2001) - 1000) * 0.01f;
    bool clamp_seen = false;
    for (int l = 0; l < NL; ++l) {
        const ds::ExpertLayer& el = t.cfg.layers[(size_t) l];
        int32_t ids[T * K];
        for (int32_t& id : ids) id = rnd.below(9) == 0 ? -1 : rnd.below(NE);
        for (int i = 0; i < T; ++i) ids[i * K] = t.find(l, kDsOwnerCpu, i % 2);   // more rows of an expert than a job takes
        std::fill(rows.begin(), rows.end(), -7.f);
        CHECK(t.s->run_cpu_misses(l, x.data(), ids, T, rows.data(), t.err));
        int ran = 0, bad = 0;
        for (int p = 0; p < T * K; ++p) {
            const float* got = rows.data() + (size_t) p * W;
            const int e = ids[p];
            if (e < 0 || t.s->owner(l, e) != kDsOwnerCpu) {   // another's pair: not touched
                for (int i = 0; i < W; ++i) bad += got[i] != -7.f;
                continue;
            }
            for (const float limit : {kClamp, 0.f}) {
                cpu::NativeFmt f;
                CHECK(cpu::native_fmt(el.gu_type_of(e), el.d_type_of(e), W, FF, f, t.err, limit));
                alignas(64) static uint8_t act[1 << 14], h[cpu::kNativeHBytes];
                alignas(64) static float ff[cpu::kNativeMaxFF];
                const void *a = act, *hq = h;
                float *fp = ff, *out = want.data();
                cpu::native_quant_act(f, x.data() + (size_t) (p / K) * W, act);
                cpu::native_gu_rows(f, t.s->host_blob(l, e), &a, 1, &fp, 0, FF);
                cpu::native_quant_h(f, ff, h);
                cpu::native_down_rows(f, t.s->host_blob(l, e), &hq, 1, &out, 0, W);
                const bool same = std::memcmp(want.data(), got, W * sizeof(float)) == 0;
                if (limit > 0) bad += !same;
                else clamp_seen = clamp_seen || !same;
            }
            ++ran;
        }
        CHECK(bad == 0 && ran > T);
        if (l == 0 || bad) std::printf("cpu rows, layer %d: %d pairs, %d wrong\n", l, ran, bad);
    }
    CHECK(clamp_seen);   // the pack's limit reaches the rows
    int32_t none[K] = {-1, t.find(1, 0), t.find(1, 1), -1, t.find(1, 0, 1), -1};
    std::fill(rows.begin(), rows.end(), -7.f);
    CHECK(t.s->run_cpu_misses(1, x.data(), none, 1, rows.data(), t.err) && t.s->run_cpu_misses(1, x.data(), none, 0, rows.data(), t.err));
    CHECK(std::count(rows.begin(), rows.end(), -7.f) == (ptrdiff_t) rows.size());
    none[0] = NE;
    CHECK(!t.s->run_cpu_misses(1, x.data(), none, 1, rows.data(), t.err) && !t.s->run_cpu_misses(NL, x.data(), none, 1, rows.data(), t.err));
}

void test_bus() {
    {   // bus enabled: 2 banks x 48 MiB/card accounted before open_arenas, global cap 0.35, dual-card balancing
        Rig t(2, 1, /*bus=*/true, 48);
        CHECK(t.start());
        CHECK(t.s->bus_enabled() && g.dev_allocs.size() == 4);
        CHECK(t.s->total_bytes(0) == 256 * (int64_t) kMiB && t.s->total_bytes(1) == 128 * (int64_t) kMiB);
        const int l = 2;
        int32_t c[6];
        for (int i = 0; i < 6; ++i) c[i] = t.find(l, kDsOwnerCpu, i);
        // 6 unique CPU misses (with duplicates on c[0], c[1]) -> cap 0.35 yields 2 fetched, balanced 1 per card
        int32_t ids[2 * K] = {c[0], c[1], c[2], c[3], c[4], c[5], c[0], c[1], t.find(l, 0), t.find(l, 1), -1, -1};
        ds::DsTpExpertStore::FetchPlan fp;
        const int n_f = t.s->plan_fetch(l, ids, 2, fp);
        CHECK(n_f == 2 && fp.count(0) == 1 && fp.count(1) == 1);
        CHECK(fp.fetched_any(c[0]) && fp.fetched_any(c[1]) && !fp.fetched_any(c[2]));
        CHECK(!(fp.on_rank(0, c[0]) && fp.on_rank(1, c[0])));
        ds::DsTpExpertStore::LayerLookup lk[2], lkf[2];
        t.s->snapshot_layer(0, l, lk[0]); t.s->snapshot_layer(1, l, lk[1]);
        int32_t saved[2 * K], ids_cpu[2 * K];
        struct DummyTally { bool is_open() const { return false; } void note(int, int) {} } tally;
        int64_t h0 = 0, h1 = 0, bus = 0, cpu = 0; bool has_cpu = false;
        classify_layer_picks(2 * K, NE, ids, INT32_MIN, saved, ids_cpu, lk, fp, tally, l, h0, h1, bus, cpu, has_cpu);
        CHECK(h0 == 1 && h1 == 1 && bus == 2 && cpu == 4 && has_cpu);
        CHECK(ids_cpu[0] == -1 && ids_cpu[1] == -1 && ids_cpu[6] == -1 && ids_cpu[7] == -1 && ids_cpu[2] == c[2]);
        const float *ex0 = (const float*) 0x10000, *ex1 = (const float*) 0x20000, *cpup = (const float*) 0x30000, *z = (const float*) 0x40000;
        const float *p0[2 * K] = {}, *p1[2 * K] = {};
        fill_tp2_row_ptrs(0, saved, 2 * K, W, lk[0], fp, ex0, cpup, z, p0);
        fill_tp2_row_ptrs(1, saved, 2 * K, W, lk[1], fp, ex1, cpup, z, p1);
        for (int i = 0; i < 2 * K; ++i) {
            const bool active = saved[i] >= 0;
            CHECK(((p0[i] != z) + (p1[i] != z)) == (active ? 1 : 0));   // zero double-counting, zero dropped
        }
        g.ops.clear();
        const auto fetch = [&](int r) {
            const core::OnDevice on(r);
            build_fetch_lookup(fp, r, NE, lkf[r]);
            CHECK(t.s->issue_fetch(r, fp, fp.bank_slot, t.err) && t.s->await_fetch(r, fp.bank_slot, t.st[r], t.err) &&
                  t.s->release_fetch(r, fp.bank_slot, t.st[r], t.err));
            const auto& it = fp.items[r][0];
            CHECK(std::memcmp(lkf[r].dev_ptr[(size_t) it.expert], t.s->host_blob(l, it.expert), (size_t) it.bytes) == 0);
        };
        t.worker.run_pair([&] { fetch(0); }, [&] { fetch(1); });
        g.events_ready = false;
        CHECK(t.s->query_fetch_busy(0, fp.bank_slot) == 1);
        t.s->update_bus_share(true);
        g.events_ready = true;
        CHECK(t.s->query_fetch_busy(0, fp.bank_slot) == 0);
        t.s->update_bus_share(false);
        t.s->note_layer_stats(h0 + h1, bus, cpu);
        t.s->log_tier_final();
        t.settle();
    }
    for (const bool frozen : {false, true}) {   // BASALT_TP2_BUS_CAP=0.0 and frozen mode each disable the bus
        Rig t(2, 1, /*bus=*/true, 48);
        if (!frozen) setenv("BASALT_TP2_BUS_CAP", "0.0", 1);
        t.cfg.diag_tier_frozen = frozen;
        CHECK(t.start() && !t.s->bus_enabled() && g.dev_allocs.empty());
    }
}

// One small expert with 2 lookups and one of about twice its bytes with 3: by lookups the small one gives way, by bytes the big.
void test_by_bytes() {
    setenv("BASALT_TP2_HALF_LIFE", "9999", 1);   // clamped to 4096: no lookup below decays
    for (const bool on : {false, true}) {
        setenv("BASALT_TP2_BY_BYTES", on ? "1" : "0", 1);
        Rig t;
        CHECK(t.start());
        const auto look = [&](int e, int n) { for (const int32_t id[K] = {e, -1, -1, -1, -1, -1}; n-- > 0;) t.s->record_picks(2, id, K); };
        const auto kind = [&](int k, bool cpu) { int e = k; while (e < NE && (t.s->owner(2, e) == kDsOwnerCpu) != cpu) e += 16; return e; };
        for (int e = 0; e < NE; ++e) look(e, 1);
        while (t.promote() > 0) t.settle();   // no free room is left
        t.s->reset_usage();
        const int small = kind(0, false), big = kind(15, false), cand = kind(0, true);   // kind 0: 1.5 bits, 15: 3 bits
        for (int e = 0; e < NE; ++e) if (t.s->owner(2, e) != kDsOwnerCpu) look(e, e == small ? 2 : e == big ? 3 : 7);
        look(cand, 1);
        CHECK(std::max({small, big, cand}) < NE && t.promote() == 0);   // every resident was just used
        look(cand, 7);
        CHECK(t.promote() == 1 && t.s->owner(2, on ? big : small) == kDsOwnerCpu && t.s->owner(2, on ? small : big) != kDsOwnerCpu);
        t.settle(), t.check();
    }
    unsetenv("BASALT_TP2_BY_BYTES"), unsetenv("BASALT_TP2_HALF_LIFE");
    CHECK(module_reserve_bytes(7) == 7 && parse_admit_env().half_life == 256 && parse_admit_env().margin == 2);
    const auto reserve = [](const char* mib) { return setenv("BASALT_TP2_MOD_RESERVE_MIB", mib, 1), module_reserve_bytes(7) / kMiB; };
    CHECK(reserve("10") == 64 && reserve("384") == 384 && reserve("9999") == 2048);
    unsetenv("BASALT_TP2_MOD_RESERVE_MIB");
}

// The drops of a decode window: experts 8 and 9 are on no card, 2 rows of 3 picks.
void test_skips() {
    const std::vector<uint8_t> cpu = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1};
    float w[6] = {.5f, .3f, .2f, .2f, .3f, .5f};   // by weight, row 1 is ranked the other way round
    const std::vector<int32_t> in = {1, 8, 9, 9, 2, 8};
    ds::Tp2RouteSkips o;
    o.h_w = w, o.tail = 1;
    std::vector<int32_t> ids = in;
    o.apply(0, 2, 3, 10, ids.data(), cpu);
    CHECK(ids == in);   // not a decode window
    o.live = true;
    o.apply(0, 2, 3, 10, ids.data(), cpu);
    CHECK((ids == std::vector<int32_t>{1, 8, -1, -1, 2, 8}));   // 8 leads row 1 by weight, so row 0 keeps it too
    CHECK(o.counts[0] == 6 && o.counts[1] == 4 && o.counts[2] == 2);

    ds::Tp2RouteSkips c;
    c.conf = 0.9f, c.conf_rank = 1, c.picks.assign(ds::kWindowRowPtrs, -1);
    ds::DsparkDraft d{};
    d.n = 2, d.pos = 40, d.anchor = 5, d.token[0] = 6, d.token[1] = 7, d.conf[0] = 0.95f, d.conf[1] = 0.99f;
    const int32_t toks[3] = {5, 6, 3};
    c.begin(true, toks, 3, 41, d);
    CHECK(c.live && !c.row_skip[0]);                      // another position's drafts
    c.begin(false, toks, 3, 40, d);
    CHECK(!c.live && !c.row_skip[0]);                     // a prompt
    c.begin(true, toks, 3, 40, d);
    CHECK(c.row_skip[0] && !c.row_skip[1] && !c.row_skip[2]);   // row 1 checks token 3, not the draft; row 2 checks none
    const std::vector<int32_t> in3 = {3, 8, 9, 1, 2, 8, 1, 2, 3};
    ids = in3;
    c.apply(0, 3, 3, 10, ids.data(), cpu);
    CHECK(ids == in3 && c.conf_checked == 0);             // no weights, no drop
    float w3[9] = {.2f, .3f, .5f, .5f, .3f, .2f, .5f, .3f, .2f};
    c.h_w = w3;
    c.apply(0, 3, 3, 10, ids.data(), cpu);
    CHECK(ids == in3 && c.conf_checked == 2 && c.conf_dropped == 0);   // 9 is in the last slot but leads row 0 by weight
    c.conf_checked = 0, std::swap(w3[0], w3[2]);
    c.apply(0, 3, 3, 10, ids.data(), cpu);
    CHECK((ids == std::vector<int32_t>{3, 8, -1, 1, 2, 8, 1, 2, 3}));   // row 1 needs 8
    CHECK(c.conf_checked == 2 && c.conf_dropped == 1 && std::equal(in3.begin(), in3.end(), c.counted(0, ids.data())));

    // the doorbell sees the misses alone and drops the same
    std::vector<int32_t> bell = {-1, 8, 9, -1, -1, 8, -1, -1, -1};
    uint8_t gone[9];
    c.apply_doorbell(0, 3, 3, 10, bell.data(), w3, gone);
    CHECK((bell == std::vector<int32_t>{-1, 8, -1, -1, -1, 8, -1, -1, -1}) && gone[2] == 1 && std::count(gone, gone + 9, 1) == 1);
}

// AcceptMoE, the tail skip by layer, and what they take from the environment.
void test_accept() {
    const std::vector<uint8_t> cpu = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1};
    const int32_t toks[4] = {5, 6, 7, 3};
    ds::DsparkDraft d{};
    d.n = 3, d.pos = 40, d.anchor = 5, d.token[0] = 6, d.token[1] = 7, d.token[2] = 8, d.conf[0] = 0.5f, d.conf[1] = 0.4f, d.conf[2] = 0.1f;
    ds::Tp2RouteSkips a;
    CHECK(!a.any() && !a.needs_weights());
    a.accept = 0.15f, a.picks.assign(ds::kWindowRowPtrs, -1);
    CHECK(a.any() && a.needs_weights() && !a.copies_weights(false));
    a.begin(true, toks, 4, 41, d);
    CHECK(a.copies_weights(false) && std::all_of(a.reach, a.reach + 4, [](float r) { return r == 1.0f; }));   // drafts of another kind
    a.begin(true, toks, 4, 40, d);
    CHECK(a.reach[0] == 1.0f && a.reach[1] == 0.5f && std::abs(a.reach[2] - 0.2f) < 1e-6f && a.reach[3] == a.reach[2]);   // 3 is not a draft
    CHECK(!a.row_skip[0]);
    // weights at twice their share: only the share counts
    float w[12] = {1.2f, .4f, .4f, 1.2f, .5f, .3f, 1.f, .6f, .4f, .4f, 1.f, .6f};
    a.h_w = w;
    const std::vector<int32_t> in = {1, 2, 8, 1, 2, 9, 3, 9, 8, 1, 8, 2};
    std::vector<int32_t> ids = in;
    a.apply(0, 4, 3, 10, ids.data(), cpu);
    // 9: .15 * .5 and .3 * .2 are below; 8: .2 in the anchor row is not
    CHECK((ids == std::vector<int32_t>{1, 2, 8, 1, 2, -1, 3, -1, 8, 1, 8, 2}) && a.accept_checked == 2 && a.accept_dropped == 1);
    CHECK(std::equal(in.begin(), in.end(), a.counted(0, ids.data())));
    a.accept = 1.0f, ids = in;
    a.apply(0, 4, 3, 10, ids.data(), cpu);
    CHECK(ids[1] == 2 && ids[5] == -1 && ids[2] == 8 && ids[10] == 8);   // 8 leads row 3; what a card holds stays

    ds::Tp2RouteSkips l;
    l.tail = 2, l.tail_at = {1, 0, -1}, l.h_w = w, l.live = true;
    const auto left = [&](int il) { std::vector<int32_t> v = {1, 8, 9}; l.apply(il, 1, 3, 10, v.data(), cpu); return v; };
    CHECK((left(0) == std::vector<int32_t>{1, -1, -1}) && (left(1) == std::vector<int32_t>{1, 8, 9}));
    CHECK((left(2) == std::vector<int32_t>{1, 8, -1}));   // the layer it does not name: the uniform rank

    const auto env = [](const char* conf, const char* acc, const char* tail) {
        setenv("BASALT_CONF_SKIP", conf, 1), setenv("BASALT_ACCEPT_MOE", acc, 1), setenv("BASALT_TAIL_SKIP_LAYERS", tail, 1);
    };
    basalt::model::RouteFlags f{};
    const auto parsed = [&](bool frozen) { ds::Tp2RouteSkips s; s.parse(f, frozen, 40); return s; };
    env("", "", "");
    CHECK(!parsed(false).any() && parsed(false).picks.empty());
    env("", "1.5", "");
    CHECK(parsed(false).accept == 1.0f && parsed(false).needs_weights() && !parsed(false).picks.empty() && !parsed(true).any());
    env("0.9", "-1", "");
    CHECK(parsed(false).conf == 0.9f && parsed(false).accept == 0.0f && parsed(false).needs_weights());
    env("", "nan", "0-19:4,20-39:2");
    CHECK(parsed(false).accept == 0.0f && parsed(false).tail_of(19) == 4 && parsed(false).tail_of(20) == 2 && !parsed(true).any());
    env("", "", "0-40:4");
    CHECK(!parsed(false).any());
    unsetenv("BASALT_CONF_SKIP"), unsetenv("BASALT_ACCEPT_MOE"), unsetenv("BASALT_TAIL_SKIP_LAYERS");
}

}  // namespace

int main() {
    const std::pair<const char*, void (*)()> tests[] = {{"spans", test_spans},     {"seed", test_seed},     {"open", test_open},
                                                        {"promote", test_promote}, {"frozen", test_frozen}, {"lend", test_lend},
                                                        {"bus", test_bus},         {"cpu rows", test_cpu},
                                                        {"skips", test_skips},     {"accept", test_accept},
                                                        {"by bytes", test_by_bytes}};
    for (const auto& [name, fn] : tests) {
        const int was = g_bad;
        fn();
        std::printf("%-8s %s\n", name, g_bad == was ? "ok" : "FAIL");
        std::fflush(stdout);
    }
    std::printf("%s\n", g_bad ? "FAILED" : "all passed");
    return g_bad ? 1 : 0;
}
