// src/models/deepseek41/tp_experts_home.hpp - which experts of the TP=2 store have a RAM copy (a home) when the RAM does not
// hold them all: the choice of the ones that live on a card alone (sole copies), made at the start by the store
// (tp_experts_impl.hpp) and by the dry run (memory_plan.cpp), and the choices that keep the hot ones alone as use moves on:
// a hot expert on a card gives up its home (a donor, no copy), and a cold sole copy is copied into one (a rescue).
//
// One rule carries it: an expert the CPU owns always has a home. So a sole copy never leaves its card, and it lies below the
// loan line, the part of an arena that prompts do not borrow.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "models/deepseek41/tp_experts_bus.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41::ds_tp_detail {

/// Sole copies take at most 17/20 of a layer's bytes on the cards: the rest can still give way to other experts.
constexpr uint64_t kSolePart = 17, kSoleOf = 20;

/// An expert's place in RAM; without `ptr` the expert has none and lives on its card alone.
struct Home { uint8_t* ptr = nullptr; uint64_t cap = 0; };

/// The hotness order of a saved profile, [layer * n_expert + rank] -> expert; empty without a profile.
inline bool load_expert_rank(const std::string& path, int n_layers, int n_expert, std::vector<int32_t>& rank, std::string& err) {
    if (path.empty()) return true;
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) return refuse(err, "cannot read the expert profile " + path);
    std::vector<std::pair<int32_t, int32_t>> pairs;
    int64_t slots = 0;
    return core::read_expert_profile(core::FileRange{path, 0, bytes}, n_layers, n_expert, pairs, slots, err) &&
           core::build_expert_rank(pairs, n_layers, 0, n_layers, n_expert, rank, err);
}

/// The bytes card `r`'s arena is opened with for a seeding: all its room when promotions can fill it, else what the seeds take.
inline uint64_t seed_arena_bytes(const SeedInput& in, const SeedPlan& plan, int r, uint64_t seg) {
    if (plan.n[r] == 0) return 0;
    if (in.by_bytes && plan.places.size() < in.len->size()) return in.arena[r];
    return (plan.high[r] + kReadPast + seg - 1) / seg * seg;
}

/// The last byte a sole copy may end at in an arena of `full` bytes that lends up to `loan` of them, as lend() rounds it.
constexpr uint64_t loan_line(uint64_t full, uint64_t seg, uint64_t loan) {
    return full > loan && seg > 0 ? arena_limit((full - loan) / seg * seg) : 0;
}

struct SoleInput {
    int n_layers = 0, n_expert = 0;
    const std::vector<uint64_t>* bytes = nullptr;   ///< [idx] an expert's bytes in RAM
    const std::vector<uint64_t>* len = nullptr;     ///< [idx] and in an arena
    const std::vector<Place>* places = nullptr;     ///< the seeds, the hottest first
    uint64_t arena[2] = {0, 0}, seg[2] = {0, 0};
    uint64_t room = 0;                              ///< the most bytes the RAM tier may take
    std::vector<uint64_t> loans;                    ///< what a card should be able to lend, the preferred size first
};
struct SolePlan {
    std::vector<int32_t> place;   ///< [idx] a sole copy's index in the seeds, else -1; empty: every expert has a home
    int64_t n = 0;
    uint64_t bytes = 0;           ///< the sole copies' blob bytes
    uint64_t ram = 0;             ///< the RAM tier without them, each layer padded as it is allocated
    uint64_t loan = 0;            ///< what each card can still lend
    uint64_t short_of = 0;        ///< RAM bytes missing even so: not 0 refuses the start
};

/// Takes the RAM copy of the hottest seeds below the loan line until the tier fits `room`: they are the last ones promotions
/// would replace. A loan too large for that gives way to the next smaller one.
inline SolePlan choose_sole(const SoleInput& in) {
    const size_t NL = (size_t) in.n_layers, NE = (size_t) in.n_expert;
    std::vector<uint64_t> all(NL, 0), held(NL, 0);
    for (size_t i = 0; i < NL * NE; ++i) all[i / NE] += (*in.bytes)[i];
    for (const Place& p : *in.places) held[(size_t) p.idx / NE] += (*in.len)[(size_t) p.idx];
    SolePlan out;
    for (const uint64_t b : all) out.ram += core::ram_padded(b);
    if (out.ram <= in.room) return out;
    const uint64_t whole = out.ram;
    for (const uint64_t loan : in.loans) {
        out = {};
        out.ram = whole, out.loan = loan;
        out.place.assign(NL * NE, -1);
        const uint64_t line[2] = {loan_line(in.arena[0], in.seg[0], loan), loan_line(in.arena[1], in.seg[1], loan)};
        std::vector<uint64_t> left = all, sole(NL, 0);
        for (size_t i = 0; i < in.places->size() && out.ram > in.room; ++i) {
            const Place& p = (*in.places)[i];
            const size_t idx = (size_t) p.idx, l = idx / NE;
            const uint64_t len = (*in.len)[idx], n = (*in.bytes)[idx];
            if (p.off + len > line[p.rank] || (sole[l] + len) * kSoleOf > held[l] * kSolePart) continue;
            out.ram -= core::ram_padded(left[l]) - core::ram_padded(left[l] - n);
            left[l] -= n, sole[l] += len;
            out.place[idx] = (int32_t) i;
            ++out.n, out.bytes += n;
        }
        if (out.ram <= in.room) return out;
    }
    out.short_of = out.ram > in.room ? out.ram - in.room : 0;
    return out;
}

constexpr size_t kRescuesPerCard = 8;    // the most rescues of a card a pass
constexpr size_t kHomesOut = 16;         // the most homes that wait for a rescue, free or parked
constexpr int kRehomeHot = 64;           // the hottest experts a pass looks for donors among
constexpr int kRehomeMargin = 4;         // the lookups a donor leads the sole copy by that gets its home
constexpr int kRescueFailures = 8;       // failed batches after which the store stops re-homing

/// How re-homing picks its donors (read once in DsTpExpertStore::open()).
struct RehomeCfg {
    int hot = kRehomeHot;         ///< BASALT_TP2_REHOME_HOT, 16..1024
    int margin = kRehomeMargin;   ///< BASALT_TP2_REHOME_MARGIN, 1..256
};

inline RehomeCfg parse_rehome_env() {
    return {env_int("BASALT_TP2_REHOME_HOT", 16, 1024, kRehomeHot), env_int("BASALT_TP2_REHOME_MARGIN", 1, 256, kRehomeMargin)};
}

/// The homes no expert has. Sizes stay as the start made them: a home is never split or joined, so nothing fragments, and it
/// takes any expert up to its size. One that was just given up is parked first: a card may still read it.
class HomePool {
public:
    static constexpr uint32_t kAllFetches = 15;   ///< a bit for each card's two bus banks

    void put(Home h) { free_[h.cap].push_back(h.ptr), ++n_free_; }
    void park(Home h) { parked_.push_back({h, kAllFetches}); }
    /// A later pass: `done` has the bits of the fetch events that report complete now. All reads of a parked home were queued
    /// before it was parked, so each event has to report complete once after that; then the home is free.
    void next_pass(uint32_t done) {
        size_t keep = 0;
        for (Parked& p : parked_) {
            p.wait &= ~done;
            if (p.wait == 0) put(p.home);
            else parked_[keep++] = p;
        }
        parked_.resize(keep);
    }
    /// The smallest free home of at least `bytes`.
    bool take(uint64_t bytes, Home& out) {
        const auto it = free_.lower_bound(bytes);
        if (it == free_.end()) return false;
        out = {it->second.back(), it->first};
        it->second.pop_back(), --n_free_;
        if (it->second.empty()) free_.erase(it);
        return true;
    }
    size_t free() const { return n_free_; }
    size_t parked() const { return parked_.size(); }

private:
    struct Parked { Home home; uint32_t wait = 0; };
    std::map<uint64_t, std::vector<uint8_t*>> free_;   // by size
    size_t n_free_ = 0;
    std::vector<Parked> parked_;
};

/// An expert on a card as re-homing weighs it: `room` is a donor's home size or a sole copy's bytes.
struct RehomeCand { int32_t idx = 0; int rank = 0; int64_t score = 0; uint64_t stamp = 0, room = 0; };
struct Rescue { int32_t idx = 0; Home to; };

/// The first `n` of `c` in order: the coldest first, or the hottest.
inline void rehome_order(std::vector<RehomeCand>& c, size_t n, bool hottest) {
    n = std::min(n, c.size());
    std::partial_sort(c.begin(), c.begin() + (ptrdiff_t) n, c.end(), [&](const RehomeCand& a, const RehomeCand& b) {
        const RehomeCand &x = hottest ? b : a, &y = hottest ? a : b;
        return x.score != y.score ? x.score < y.score : x.stamp != y.stamp ? x.stamp < y.stamp : a.idx < b.idx;
    });
    c.resize(n);
}
/// Gives the coldest sole copies the free homes that hold them, and takes those out of `cold`. A busy card gets none.
inline void pick_rescues(std::vector<RehomeCand>& cold, HomePool& pool, const bool busy[2], std::vector<Rescue> out[2]) {
    size_t keep = 0;
    for (const RehomeCand& c : cold) {
        Rescue x{c.idx, {}};
        if (!busy[c.rank] && out[c.rank].size() < kRescuesPerCard && pool.take(c.room, x.to)) out[c.rank].push_back(x);
        else cold[keep++] = c;
    }
    cold.resize(keep);
}
/// The donors whose homes the coldest sole copies need, past the first `served` of them that homes wait for already, `most` at
/// most: the hottest that holds the sole copy and leads it by `margin` lookups. `may(donor)`: its layer can spare one more.
template <class May>
inline std::vector<int32_t> pick_donors(const std::vector<RehomeCand>& cold, const std::vector<RehomeCand>& hot, size_t served,
                                        size_t most, May&& may, int margin = kRehomeMargin) {
    std::vector<int32_t> out;
    std::vector<uint8_t> used(hot.size(), 0);
    for (size_t i = served; i < cold.size() && out.size() < most; ++i)
        for (size_t k = 0; k < hot.size() && hot[k].score >= cold[i].score + (int64_t) margin * kScoreOne; ++k) {
            if (used[k] || hot[k].room < cold[i].room) continue;
            used[k] = 1;
            if (!may(hot[k].idx)) continue;
            out.push_back(hot[k].idx);
            break;
        }
    return out;
}

inline std::string gib_text(uint64_t bytes) {
    char s[32];
    std::snprintf(s, sizeof s, "%.2f GiB", (double) bytes / 1073741824.0);
    return s;
}
/// Why a start is refused whose sole copies do not make up for the RAM; `why`: ds41_tp_ram_fits's reason.
inline std::string sole_refusal(const std::string& why, const SolePlan& s, uint64_t whole, uint64_t room) {
    return why + ": RAM takes " + gib_text(room) + " of the " + gib_text(whole) + " of experts, and the cards can hold only " +
           gib_text(s.bytes) + " of the rest without a RAM copy (" + gib_text(s.loan) + " a card stays free for prompts to borrow); " +
           gib_text(s.short_of) + " are short";
}
/// The placement in one line, for the start and the dry run.
inline std::string sole_text(const SolePlan& s, uint64_t whole, uint64_t room) {
    return "RAM is " + gib_text(whole > room ? whole - room : 0) + " short of all " + gib_text(whole) + " of experts: " +
           std::to_string(s.n) + " sole copies (" + gib_text(s.bytes) + ") live on the cards alone, RAM tier " + gib_text(s.ram) +
           ", loan line " + gib_text(s.loan) + " a card";
}

}  // namespace basalt::models::deepseek41::ds_tp_detail
