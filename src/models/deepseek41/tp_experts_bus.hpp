// src/models/deepseek41/tp_experts_bus.hpp - Internal arena, seeding, bus-fetch config, and pick-classification helpers
// shared by tp_experts.cpp and session_tp2.cpp (keeps source files under the 1000-line repository cap).
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::ds_tp_detail {

constexpr const char* kTag = "basalt deepseek41";
constexpr uint64_t kSegBytes = 32ull << 20;   // what a card's arena lends and takes back at a time
constexpr uint64_t kReadPast = core::ExpertCache::kReadPast;   // mapped bytes the kernels may read after a blob
constexpr uint64_t kNone = std::numeric_limits<uint64_t>::max();
// The admission policy of the one-card tier (model.cpp).
constexpr int kClaimsPerRow = 128;
constexpr int kPromoteCap = 1024;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

// Exact 40-layer routing-demand weights from model.cpp:54-62 (damped 0.5 + 0.5 * ratio, mean-normalized to 1.000).
constexpr float kLayerSlotWeights[40] = {
    1.259f, 1.213f, 1.133f, 1.030f, 1.083f, 1.019f, 0.905f, 0.902f,
    0.927f, 0.878f, 0.889f, 0.946f, 0.992f, 1.065f, 0.921f, 1.098f,
    0.911f, 0.966f, 0.964f, 1.248f, 0.962f, 0.986f, 0.958f, 1.186f,
    0.885f, 0.868f, 0.892f, 1.036f, 0.874f, 0.899f, 0.962f, 0.949f,
    0.956f, 0.980f, 1.012f, 0.989f, 1.017f, 1.070f, 1.076f, 1.096f,
};

constexpr uint64_t align256(uint64_t n) { return (n + 255) / 256 * 256; }

/// The card the expert at hotness rank `rr` of layer `l` prefers: 0 1 1 0 along the ranks, the other way round in odd
/// layers, so neither card gets every layer's hottest expert nor a layer's hotter half.
constexpr int snake(int l, int rr) { return (((rr + 1) >> 1) ^ l) & 1; }

/// Env-configurable dual-card PCIe DMA-on-miss parameters (read once in DsTpExpertStore::open()).
struct BusCfg {
    bool enabled = true;
    float cap = 0.35f;   // single global cap across both Gen5 x8 links sharing dual-channel DDR5
    int mib = 48;        // per-bank MiB per card (2 banks * 48 MiB = 96 MiB/card)
};

inline BusCfg parse_bus_env() {
    BusCfg c;
    if (const char* s = std::getenv("BASALT_TP2_BUS")) {
        if (s[0] != '\0') {
            if (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0)
                c.enabled = false;
            else if (std::atoi(s) == 0 && s[0] == '0')
                c.enabled = false;
        }
    }
    if (const char* s = std::getenv("BASALT_TP2_BUS_CAP")) {
        if (s[0] != '\0') {
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            if (end != s && std::isfinite(v)) c.cap = std::clamp(v, 0.0f, 0.95f);
        }
    }
    if (const char* s = std::getenv("BASALT_TP2_BUS_MIB")) {
        if (s[0] != '\0') {
            char* end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end != s) c.mib = (int) std::clamp<long>(v, 0, 1024);
        }
    }
    if (c.cap <= 0.0f || c.mib <= 0) c.enabled = false;
    return c;
}

/// The integer of env `name` clamped to [lo, hi]; `unset` when it is not set or not a number.
inline int env_int(const char* name, int lo, int hi, int unset) {
    const char* s = std::getenv(name);
    if (!s) return unset;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return end == s ? unset : (int) std::clamp<long>(v, lo, hi);
}

/// What each card keeps free for the kernels loaded at their first launch: BASALT_TP2_MOD_RESERVE_MIB, else `unset` bytes
/// (tier_reserve().modules). The start (model_tp2.cpp) and the dry run (memory_plan.cpp) both ask here.
inline uint64_t module_reserve_bytes(uint64_t unset) {
    const int mib = env_int("BASALT_TP2_MOD_RESERVE_MIB", 64, 2048, -1);
    return mib < 0 ? unset : (uint64_t) mib << 20;
}

/// The promotion policy (read once in DsTpExpertStore::open()).
struct AdmitCfg {
    bool by_bytes = false;             ///< BASALT_TP2_BY_BYTES: rank experts by lookups per byte, not by lookups
    int half_life = kVictimHalfLife;   ///< BASALT_TP2_HALF_LIFE: the rows of a layer after which its lookups halve
    int margin = kAdmitMargin;         ///< BASALT_TP2_ADMIT_MARGIN: the lookups a candidate must lead by (T > 3 only)
};

inline AdmitCfg parse_admit_env() {
    AdmitCfg c;
    c.by_bytes = env_int("BASALT_TP2_BY_BYTES", 0, 1, 0) == 1;
    c.half_life = env_int("BASALT_TP2_HALF_LIFE", 32, 4096, kVictimHalfLife);
    c.margin = env_int("BASALT_TP2_ADMIT_MARGIN", 0, 16, kAdmitMargin);
    return c;
}

/// An expert's score is its lookups times its weight, and the margin counts in kScoreOne. By lookups every weight is
/// kScoreOne, so scores order as the lookups do; by bytes it is kScoreOne * (mean size / own size).
constexpr uint32_t kScoreOne = 1024;

inline std::vector<uint32_t> score_weights(const std::vector<uint64_t>& len, bool by_bytes) {
    std::vector<uint32_t> w(len.size(), kScoreOne);
    if (!by_bytes || len.empty()) return w;
    long double sum = 0;
    for (const uint64_t n : len) sum += (long double) n;
    const long double mean = sum / (long double) len.size();
    for (size_t i = 0; i < len.size(); ++i)
        w[i] = (uint32_t) std::clamp(mean * kScoreOne / (long double) std::max<uint64_t>(len[i], 1), 1.0L, 1048576.0L);
    return w;
}
constexpr int64_t score_of(uint16_t looks, uint32_t weight) { return (int64_t) looks * (int64_t) weight; }

/// The free spans of [0, mapped), sorted by offset, neighbours merged.
class SpanAlloc {
public:
    struct Span { uint64_t off = 0, len = 0; };

    void reset(uint64_t mapped) {
        free_.clear();
        if (mapped) free_.push_back({0, mapped});
    }
    /// The tightest free span that holds `len` bytes below `limit`, the lowest one on a tie; kNone when there is none.
    uint64_t alloc(uint64_t len, uint64_t limit) {
        size_t best = free_.size();
        uint64_t best_room = kNone;
        for (size_t i = 0; len > 0 && i < free_.size() && free_[i].off < limit; ++i) {
            const uint64_t room = std::min(free_[i].len, limit - free_[i].off);
            if (room >= len && room < best_room) best = i, best_room = room;
        }
        if (best == free_.size()) return kNone;
        const uint64_t off = free_[best].off;
        free_[best].off += len;
        free_[best].len -= len;
        if (free_[best].len == 0) free_.erase(free_.begin() + (ptrdiff_t) best);
        return off;
    }
    /// Claims exactly [off, off + len) when all of it is free and below `limit`.
    bool take(uint64_t off, uint64_t len, uint64_t limit) {
        if (len == 0 || off >= limit || len > limit - off) return false;
        for (size_t i = 0; i < free_.size() && free_[i].off <= off; ++i) {
            const Span s = free_[i];
            if (off + len > s.off + s.len) continue;
            free_.erase(free_.begin() + (ptrdiff_t) i);
            if (s.off + s.len > off + len)
                free_.insert(free_.begin() + (ptrdiff_t) i, {off + len, s.off + s.len - off - len});
            if (off > s.off) free_.insert(free_.begin() + (ptrdiff_t) i, {s.off, off - s.off});
            return true;
        }
        return false;
    }
    void free(uint64_t off, uint64_t len) {
        if (len == 0) return;
        auto it = std::lower_bound(free_.begin(), free_.end(), off,
                                   [](const Span& s, uint64_t o) { return s.off < o; });
        if (it != free_.end() && off + len == it->off) {
            len += it->len;
            it = free_.erase(it);
        }
        if (it != free_.begin() && (it - 1)->off + (it - 1)->len == off) (it - 1)->len += len;
        else free_.insert(it, {off, len});
    }
    /// The bytes one allocation below `limit` could take once [off, off + len) is freed. The free bytes past the limit do
    /// not count: a victim picked for them would leave its card and the expert it gave way to would still not fit.
    uint64_t merged_span(uint64_t off, uint64_t len, uint64_t limit) const {
        uint64_t lo = off, hi = off + len;
        for (const Span& s : free_) {
            if (s.off + s.len == lo) lo = s.off;
            else if (s.off == hi) hi = s.off + s.len;
        }
        hi = std::min(hi, limit);
        return hi > lo ? hi - lo : 0;
    }
    /// Drops the free bytes at and past `mapped`.
    void trim(uint64_t mapped) {
        while (!free_.empty() && free_.back().off >= mapped) free_.pop_back();
        if (!free_.empty()) free_.back().len = std::min(free_.back().len, mapped - free_.back().off);
    }
    uint64_t free_bytes() const {
        uint64_t n = 0;
        for (const Span& s : free_) n += s.len;
        return n;
    }
    const std::vector<Span>& spans() const { return free_; }

private:
    std::vector<Span> free_;
};

/// The last byte an expert may end at in an arena with `mapped` bytes behind it.
constexpr uint64_t arena_limit(uint64_t mapped) { return mapped > kReadPast ? mapped - kReadPast : 0; }

/// One card's arena: a reserved address range backed by equal segments, the tail ones given back and taken again. Every
/// call that maps or unmaps runs with the card current.
class Arena {
public:
    SpanAlloc spans;

    bool open(uint64_t bytes, uint64_t seg, std::string& err) {
        seg_ = seg;
        base_ = core::vmm::reserve(bytes);
        if (!base_) return err = "cannot reserve the address range of the expert arena", false;
        full_ = bytes;
        segs_.assign((size_t) (bytes / seg), 0);
        bool oom = false;
        if (!map_to(bytes, oom, err)) return false;
        if (mapped_ == full_) return true;
        err = "out of memory after " + std::to_string(mapped_ >> 20) + " of " + std::to_string(full_ >> 20) +
              " MiB of experts";
        return false;
    }
    void close() {
        if (!base_) return;
        (void) cudaDeviceSynchronize();
        for (size_t i = 0; i < segs_.size(); ++i)
            if (segs_[i]) core::vmm::unmap(base_ + i * seg_, seg_, segs_[i]);
        core::vmm::release_range(base_, full_);
        base_ = nullptr;
        full_ = mapped_ = 0;
        segs_.clear();
        spans.reset(0);
    }
    /// Backs segments up to `want` bytes. A card out of memory ends it early (`oom`, still true); another refusal is false.
    bool map_to(uint64_t want, bool& oom, std::string& err) {
        const uint64_t from = mapped_;
        bool ok = true;
        while (mapped_ + seg_ <= std::min(want, full_)) {
            const size_t i = (size_t) (mapped_ / seg_);
            segs_[i] = core::vmm::map(base_ + mapped_, seg_, &oom);
            if (segs_[i] == 0) {
                ok = oom;
                if (!ok) err = "the driver refused an expert-arena segment";
                break;
            }
            mapped_ += seg_;
        }
        spans.free(from, mapped_ - from);
        return ok;
    }
    /// Gives back the segments from `keep` bytes on, the last one first. What a refusal leaves mapped stays usable.
    bool unmap_to(uint64_t keep, std::string& err) {
        if (const cudaError_t ce = cudaDeviceSynchronize(); ce != cudaSuccess) {
            (void) cudaGetLastError();
            return err = std::string("the device failed before the lend: ") + cudaGetErrorString(ce), false;
        }
        bool ok = true;
        while (ok && mapped_ > keep) {
            const size_t i = (size_t) (mapped_ / seg_) - 1;
            ok = core::vmm::unmap(base_ + i * seg_, seg_, segs_[i]);
            if (!ok) err = "the driver refused to release an expert-arena segment";
            else segs_[i] = 0, mapped_ = i * seg_;
        }
        spans.trim(mapped_);
        return ok;
    }
    uint8_t* ptr(uint64_t off) const { return base_ + off; }
    uint64_t seg() const { return seg_; }
    uint64_t full() const { return full_; }
    uint64_t mapped() const { return mapped_; }
    uint64_t limit() const { return arena_limit(mapped_); }

private:
    uint8_t* base_ = nullptr;
    uint64_t seg_ = 0, full_ = 0, mapped_ = 0;
    std::vector<unsigned long long> segs_;
};

inline bool refuse(std::string& err, const std::string& why) {
    err = "deepseek41 tensor-mode experts: " + why;
    return false;
}
inline bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    if (err.empty()) err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
inline bool exl3_family(int type) {
    return kernels::cpu::exl3_supported(type) || kernels::cpu::stq_pair_supported(type);
}

struct Place { int32_t idx = 0; int rank = 0; uint64_t off = 0; };   // idx: layer * n_expert + expert
struct InflightEntry { int32_t idx = 0; uint64_t off = 0, len = 0; };
struct FetchCand { int32_t expert = 0; int rows = 0; bool earns = false; uint64_t bytes = 0; };

/// What the seeding reads: the pack's sizes, the hotness order and each card's bounds.
struct SeedInput {
    int n_layers = 0, n_expert = 0;
    const std::vector<uint64_t>* len = nullptr;    ///< [idx] the bytes an expert takes in an arena
    const std::vector<int32_t>* rank = nullptr;    ///< [layer * n_expert + rank] -> expert; empty: by index
    uint64_t arena[2] = {0, 0};                    ///< the arenas' bytes
    std::vector<int64_t> counts[2];                ///< [layer] the most experts of a layer on a card
    bool by_bytes = true;                          ///< share an arena's bytes over the layers first
};
struct SeedPlan {
    std::vector<Place> places;
    std::vector<uint64_t> budget[2];   ///< [layer] the bytes promotions keep the layer within
    int64_t n[2] = {0, 0};
    uint64_t high[2] = {0, 0};         ///< the end of the last expert
};

/// Places the hottest experts, one hotness rank of every layer before the next rank, on the card snake() names or else on
/// the other. By bytes, a layer first stays within its weighted share of each arena (`kLayerSlotWeights` for 40 layers,
/// uniform otherwise), and a second pass fills what the shares left over.
inline SeedPlan plan_seed(const SeedInput& in) {
    SeedPlan p;
    const size_t NL = (size_t) in.n_layers, NE = (size_t) in.n_expert;
    std::vector<uint64_t> layer(NL, 0), used[2];
    for (size_t i = 0; i < NL * NE; ++i) layer[i / NE] += (*in.len)[i];
    std::vector<long double> wlayer(NL, 0);
    long double wtotal = 0;
    for (size_t l = 0; l < NL; ++l) {
        const long double w = (NL == 40) ? (long double) kLayerSlotWeights[l] : 1.0L;
        wlayer[l] = (long double) layer[l] * w;
        wtotal += wlayer[l];
    }
    SpanAlloc sp[2];
    std::vector<int64_t> cnt[2];
    for (int r = 0; r < 2; ++r) {
        sp[r].reset(in.arena[r]);
        cnt[r].assign(NL, 0), used[r].assign(NL, 0), p.budget[r].assign(NL, kNone);
        for (size_t l = 0; in.by_bytes && l < NL; ++l)
            p.budget[r][l] = wtotal > 0
                                 ? std::min(layer[l],
                                            (uint64_t) ((long double) arena_limit(in.arena[r]) * wlayer[l] / wtotal))
                                 : 0;
    }
    std::vector<uint8_t> placed(NL * NE, 0);
    for (int pass = 0; pass < (in.by_bytes ? 2 : 1); ++pass)
        for (size_t rr = 0; rr < NE; ++rr)
            for (size_t l = 0; l < NL; ++l) {
                const size_t idx = l * NE + (in.rank->empty() ? rr : (size_t) (*in.rank)[l * NE + rr]);
                const uint64_t len = (*in.len)[idx];
                const int first = snake((int) l, (int) rr);
                for (int k = 0; k < 2 && !placed[idx]; ++k) {
                    const int r = k == 0 ? first : 1 - first;
                    if (cnt[r][l] >= in.counts[r][l]) continue;
                    if (in.by_bytes && pass == 0 && used[r][l] + len > p.budget[r][l]) continue;
                    const uint64_t off = sp[r].alloc(len, arena_limit(in.arena[r]));
                    if (off == kNone) continue;
                    placed[idx] = 1;
                    ++cnt[r][l], ++p.n[r];
                    used[r][l] += len;
                    p.high[r] = std::max(p.high[r], off + len);
                    p.places.push_back({(int32_t) idx, r, off});
                }
            }
    for (int r = 0; r < 2; ++r)
        for (size_t l = 0; l < NL; ++l) p.budget[r][l] = std::max(p.budget[r][l], used[r][l]);
    return p;
}

/// Builds a LayerLookup view marking ONLY card `rank`'s scratch-fetched experts as local (zero heap allocs after warmup).
inline void build_fetch_lookup(const DsTpExpertStore::FetchPlan& fp, int rank, int n_expert,
                               DsTpExpertStore::LayerLookup& out) {
    out.layer = fp.layer;
    out.rank = rank;
    if ((int) out.dev_ptr.size() != n_expert) {
        out.dev_ptr.assign((size_t) n_expert, nullptr);
        out.is_local.assign((size_t) n_expert, 0);
        out.is_cpu.assign((size_t) n_expert, 0);
    } else {
        std::fill(out.dev_ptr.begin(), out.dev_ptr.end(), nullptr);
        std::fill(out.is_local.begin(), out.is_local.end(), (uint8_t) 0);
        std::fill(out.is_cpu.begin(), out.is_cpu.end(), (uint8_t) 0);
    }
    for (const DsTpExpertStore::FetchItem& it : fp.items[rank]) {
        if (it.expert < 0 || it.expert >= n_expert) continue;
        out.dev_ptr[(size_t) it.expert] = it.dst;
        out.is_local[(size_t) it.expert] = 1;
    }
}

/// Copies `h_ids` into `saved`, builds `ids_cpu` (replacing bus-fetched experts with -1), resets `h_ids` to `pending`,
/// and tallies UNIQUE routed experts per layer/window into `h0`, `h1`, `bus`, and `cpu`.
template <class Tally>
inline void classify_layer_picks(int n_ids, int n_expert, int32_t* h_ids, int32_t id_pending, int32_t* saved,
                                 int32_t* ids_cpu, const DsTpExpertStore::LayerLookup lk[2],
                                 const DsTpExpertStore::FetchPlan& fp, Tally& map_tally, int il, int64_t& h0,
                                 int64_t& h1, int64_t& bus, int64_t& cpu, bool& has_cpu) {
    uint64_t bits[8] = {};
    h0 = h1 = bus = cpu = 0;
    has_cpu = false;
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = h_ids[i];
        saved[i] = e;
        h_ids[i] = id_pending;
        if (e < 0 || e >= n_expert) {
            ids_cpu[i] = e;
            continue;
        }
        const bool fetched = fp.fetched_any(e);
        if (fetched) {
            ids_cpu[i] = -1;
        } else {
            ids_cpu[i] = e;
            if (lk[0].is_cpu[(size_t) e]) has_cpu = true;
        }
        bool first = true;
        if (e < 512) {
            const uint64_t mask = 1ull << (e & 63);
            if (bits[e >> 6] & mask) first = false;
            else bits[e >> 6] |= mask;
        } else {
            for (int j = 0; j < i; ++j) {
                if (saved[j] == e) { first = false; break; }
            }
        }
        if (!first) continue;
        if (map_tally.is_open()) map_tally.note(il, e);
        if (lk[0].is_local[(size_t) e]) ++h0;
        else if (lk[1].is_local[(size_t) e]) ++h1;
        else if (fetched) ++bus;
        else if (lk[0].is_cpu[(size_t) e]) ++cpu;
    }
}

/// Assigns each active pick to EXACTLY ONE rank (local hit -> its rank; fetched -> its rank; remaining CPU -> rank 0).
inline void fill_tp2_row_ptrs(int r, const int32_t* ids, int n_ids, int n_embd,
                              const DsTpExpertStore::LayerLookup& lk, const DsTpExpertStore::FetchPlan& fp,
                              const float* ex_rows, const float* d_cpu_rows, const float* zero_row,
                              const float** out_p) {
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0) out_p[i] = zero_row;
        else if (lk.is_local[(size_t) e] || fp.on_rank(r, e)) out_p[i] = ex_rows + (size_t) i * (size_t) n_embd;
        else if (r == 0 && !fp.fetched_any(e) && lk.is_cpu[(size_t) e])
            out_p[i] = d_cpu_rows + (size_t) i * (size_t) n_embd;
        else out_p[i] = zero_row;
    }
}

/// Queues H2D copies of `(dst, src, bytes)` lists onto `st` (batched when possible, per-copy fallback).
inline bool queue_raw_copies_impl(cudaStream_t st, const std::vector<void*>& dst, const std::vector<const void*>& src,
                                  const std::vector<size_t>& n, std::string& err) {
    if (dst.empty()) return true;
    if (core::memcpy_batch_async(dst, src, n, st)) return true;
    for (size_t i = 0; i < dst.size(); ++i)
        if (!cuda_ok(cudaMemcpyAsync(dst[i], src[i], n[i], cudaMemcpyHostToDevice, st), "expert copy", err))
            return false;
    return true;
}

/// Selects and deals CPU-owned pinned misses across both cards' scratch banks under the global `bus_share` budget.
inline int select_fetch_plan(int layer, int NE, int T, const int32_t* ids, int n_ids, const uint8_t* owner,
                             const uint64_t* blob_bytes_arr, const uint16_t* looks, const uint32_t* weight,
                             int admit_margin, const uint64_t* stamp, uint64_t pass0, bool has_free_room, float bus_share,
                             float bus_cap, uint32_t& probe_tick,
                             uint8_t* const bank_slot_ptr[2], const uint64_t bank_bytes[2],
                             std::vector<FetchCand>& cands, std::vector<int32_t>& pos_map,
                             DsTpExpertStore::FetchPlan& out) {
    const size_t base = (size_t) layer * (size_t) NE;
    cands.clear();
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= NE || owner[base + (size_t) e] != kDsOwnerCpu) continue;
        int32_t& pos = pos_map[(size_t) e];
        if (pos < 0) {
            pos = (int32_t) cands.size();
            cands.push_back({e, 1, false, blob_bytes_arr[base + (size_t) e]});
        } else {
            ++cands[(size_t) pos].rows;
        }
    }
    const int np = (int) cands.size();
    for (const FetchCand& c : cands) pos_map[(size_t) c.expert] = -1;
    if (np == 0) return 0;
    const float eff = std::min(bus_share, bus_cap);
    int budget = bus_cap < core::policy::kBusShareMin ? (int) ((float) np * eff)
                                                      : core::policy::adaptive_bus_count(np, 0, eff);
    if (np >= 2 && budget >= np && (probe_tick++ & 31u) == 0) budget = np - 1;
    if (budget <= 0) return 0;
    const int64_t margin = (T <= 3) ? 0 : (int64_t) admit_margin * kScoreOne;
    constexpr int64_t kNoVictim = std::numeric_limits<int64_t>::max();
    int64_t min_score = kNoVictim;
    if (!has_free_room) {
        for (size_t x = base; x < base + (size_t) NE; ++x)
            if (owner[x] != kDsOwnerCpu && stamp[x] <= pass0) min_score = std::min(min_score, score_of(looks[x], weight[x]));
    }
    for (FetchCand& c : cands) {
        const size_t idx = base + (size_t) c.expert;
        c.earns = has_free_room ||
                  (min_score != kNoVictim && score_of(looks[idx], weight[idx]) >= min_score + margin);
    }
    std::stable_sort(cands.begin(), cands.end(), [](const FetchCand& a, const FetchCand& b) {
        if (a.rows != b.rows) return a.rows > b.rows;
        if (a.earns != b.earns) return a.earns;
        return a.bytes < b.bytes;
    });
    uint64_t off[2] = {0, 0};
    const uint64_t usable[2] = {bank_bytes[0] > kReadPast ? bank_bytes[0] - kReadPast : 0,
                                bank_bytes[1] > kReadPast ? bank_bytes[1] - kReadPast : 0};
    int chosen = 0;
    for (const FetchCand& c : cands) {
        if (chosen >= budget) break;
        const uint64_t aligned = align256(c.bytes);
        const bool fit0 = off[0] + aligned <= usable[0], fit1 = off[1] + aligned <= usable[1];
        if (!fit0 && !fit1) continue;
        const int r = (fit0 && fit1) ? (off[0] == off[1] ? (layer & 1) : (off[1] < off[0] ? 1 : 0)) : (fit0 ? 0 : 1);
        out.items[r].push_back({(int32_t) (base + (size_t) c.expert), c.expert, bank_slot_ptr[r] + off[r], c.bytes, aligned});
        out.fetched_on[r][(size_t) c.expert] = 1;
        off[r] += aligned;
        ++chosen;
    }
    return chosen;
}

/// Issues bus fetch, dispatches local hits + scratch-fetched experts, and fills `rp_p` for one rank in Phase B.
template <class DispatchFn>
inline bool run_phase_b_routed(DsTpExpertStore* ex, int r, int bank_slot, int n_expert, int n_ids, int n_embd,
                               const int32_t* ids, const DsTpExpertStore::LayerLookup& lk,
                               DsTpExpertStore::LayerLookup& lk_fetch, const DsTpExpertStore::FetchPlan& fp,
                               const float* ex_rows, const float* d_cpu_rows, const float* zero_row,
                               const float** rp_p, cudaStream_t st, DispatchFn&& dispatch, std::string& err) {
    if (!ex->issue_fetch(r, fp, bank_slot, err) || !dispatch(lk, false, err)) return false;
    if (fp.count(r) > 0) {
        build_fetch_lookup(fp, r, n_expert, lk_fetch);
        if (!ex->await_fetch(r, bank_slot, st, err) || !dispatch(lk_fetch, true, err) ||
            !ex->release_fetch(r, bank_slot, st, err))
            return false;
    }
    fill_tp2_row_ptrs(r, ids, n_ids, n_embd, lk, fp, ex_rows, d_cpu_rows, zero_row, rp_p);
    return true;
}

}  // namespace basalt::models::deepseek41::ds_tp_detail
