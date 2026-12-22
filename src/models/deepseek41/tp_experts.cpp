// src/models/deepseek41/tp_experts.cpp - the TP=2 routed-expert store of DeepSeek-V4.1: the RAM tier that holds every
// expert, a byte arena on each card with the hot ones, the one owner table over both, and the CPU path of the misses.
//
// An expert is on at most one card. Its RAM copy stays for the store's life, so taking it off a card is a table change
// and never a copy. CUDA calls for the second card run on the TpWorker's thread, the first card's on the caller's.
#include "models/deepseek41/tp_experts.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/tp_config.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace cpu = kernels::cpu;

namespace ds_tp_detail {

constexpr const char* kTag = "basalt deepseek41";
constexpr uint64_t kSegBytes = 128ull << 20;   // what a card's arena lends and takes back at a time
constexpr uint64_t kReadPast = core::ExpertCache::kReadPast;   // mapped bytes the kernels may read after a blob
constexpr uint64_t kNone = std::numeric_limits<uint64_t>::max();
// The admission policy of the one-card tier (model.cpp).
constexpr int kClaimsPerRow = 128;
constexpr int kPromoteCap = 1024;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

constexpr uint64_t align256(uint64_t n) { return (n + 255) / 256 * 256; }

/// The card the expert at hotness rank `rr` of layer `l` prefers: 0 1 1 0 along the ranks, the other way round in odd
/// layers, so neither card gets every layer's hottest expert nor a layer's hotter half.
constexpr int snake(int l, int rr) { return (((rr + 1) >> 1) ^ l) & 1; }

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
            if (s.off + s.len > off + len) free_.insert(free_.begin() + (ptrdiff_t) i, {off + len, s.off + s.len - off - len});
            if (off > s.off) free_.insert(free_.begin() + (ptrdiff_t) i, {s.off, off - s.off});
            return true;
        }
        return false;
    }
    void free(uint64_t off, uint64_t len) {
        if (len == 0) return;
        auto it = std::lower_bound(free_.begin(), free_.end(), off, [](const Span& s, uint64_t o) { return s.off < o; });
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
        err = "out of memory after " + std::to_string(mapped_ >> 20) + " of " + std::to_string(full_ >> 20) + " MiB of experts";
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
inline bool exl3_family(int type) { return cpu::exl3_supported(type) || cpu::stq_pair_supported(type); }

struct Place { int32_t idx = 0; int rank = 0; uint64_t off = 0; };   // idx: layer * n_expert + expert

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
/// the other. By bytes, a layer first stays within its share of each arena (in proportion to the layer's size, so every
/// layer has the same part of its experts on the cards), and a second pass fills what the shares left over.
inline SeedPlan plan_seed(const SeedInput& in) {
    SeedPlan p;
    const size_t NL = (size_t) in.n_layers, NE = (size_t) in.n_expert;
    std::vector<uint64_t> layer(NL, 0), used[2];
    uint64_t total = 0;
    for (size_t i = 0; i < NL * NE; ++i) layer[i / NE] += (*in.len)[i], total += (*in.len)[i];
    SpanAlloc sp[2];
    std::vector<int64_t> cnt[2];
    for (int r = 0; r < 2; ++r) {
        sp[r].reset(in.arena[r]);
        cnt[r].assign(NL, 0), used[r].assign(NL, 0), p.budget[r].assign(NL, kNone);
        for (size_t l = 0; in.by_bytes && l < NL; ++l)
            p.budget[r][l] = std::min(layer[l], (uint64_t) ((long double) arena_limit(in.arena[r]) * layer[l] / total));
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

}  // namespace ds_tp_detail

using namespace ds_tp_detail;

struct DsTpExpertStore::Impl {
    DsTpExpertConfig cfg;
    int NL = 0, NE = 0;
    int dev[2] = {0, 1};
    bool attached = false;
    std::vector<int32_t> rank;
    // the RAM tier: one span a layer, laid out as the pack has it
    std::vector<core::RamAllocation> ram;
    std::vector<core::RamPin> pins;
    std::vector<uint8_t> pinned;           // [l]
    uint64_t ram_total = 0;
    // the placement
    Arena arena[2];
    SeedPlan plan;                         // its places are spent by attach, its budgets stay
    std::vector<int64_t> cap[2];           // [l] the most experts of the layer on the card
    std::vector<int64_t> count[2];         // [l] how many are there
    std::vector<uint64_t> used[2];         // [l] and their arena bytes
    std::vector<uint8_t> owner_;           // [idx] DsExpertOwner
    std::vector<uint64_t> off_, len_;      // [idx] the offset on the owner's card, the 256-aligned size
    int64_t resident[2] = {0, 0};
    std::vector<Place> lent[2];            // what a lend took off the card, for the reclaim
    // the policy
    std::vector<uint16_t> looks;
    std::vector<uint64_t> stamp;
    std::vector<uint8_t> queued;           // [idx] already in `cands`
    std::vector<int32_t> cands;
    std::vector<uint64_t> tokens, fresh;   // [l] rows seen, and those since the last promotions
    uint64_t tick = 0, pass0 = 0;          // stamps after pass0: used since the last promotions
    std::vector<int32_t> uniq;
    // streams and events, each on its card
    cudaStream_t copy_st[2] = {};
    cudaEvent_t use_ev[2] = {}, done_ev[2] = {};
    // the CPU path
    std::unique_ptr<cpu::ExpertPool> pool;
    std::vector<cpu::NativeFmt> fmt;       // [idx]
    size_t act_stride = 0;
    uint8_t* acts = nullptr;
    int act_rows = 0;
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> miss, job_of;     // the pairs left to compute; [e] the job that still takes rows of expert e
    std::vector<uint8_t> quant;            // [row] its activation is ready for the batch

    // The worker may be gone by now and has nothing of the store's running (every job was joined), so the second card's
    // objects are freed from this thread.
    ~Impl() {
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(dev[r]);
            if (copy_st[r]) cudaStreamSynchronize(copy_st[r]), cudaStreamDestroy(copy_st[r]);
            for (cudaEvent_t e : {use_ev[r], done_ev[r]})
                if (e) cudaEventDestroy(e);
            arena[r].close();
        }
        pool.reset();
        platform::free_aligned(acts);
        for (size_t l = 0; l < pins.size() && l < ram.size(); ++l) core::unpin_ram(ram[l].data(), pins[l]);
    }

    size_t at(int l, int e) const { return (size_t) l * (size_t) NE + (size_t) e; }
    bool inside(int l, int e) const { return l >= 0 && l < NL && e >= 0 && e < NE && !owner_.empty(); }
    const uint8_t* host(size_t idx) const {
        const ExpertLayer& el = cfg.layers[idx / (size_t) NE];
        return ram[idx / (size_t) NE].data() + (el.blob_offset((int) (idx % (size_t) NE)) - el.offset);
    }
    uint64_t blob(size_t idx) const { return cfg.layers[idx / (size_t) NE].blob_size((int) (idx % (size_t) NE)); }

    template <class F>
    void on_rank(int r, core::TpWorker& worker, F&& f) {
        if (r == 0) {
            const core::OnDevice on(dev[0]);
            f();
        } else {
            worker.run(std::function<void()>(std::ref(f)));
        }
    }
    template <class F>
    void on_both(core::TpWorker& worker, F&& f) {
        worker.run_pair([&] { const core::OnDevice on(dev[0]); f(0); }, [&] { f(1); });
    }

    /// Names card `r` the owner of an expert whose span at `off` is claimed and holds (or is about to get) its bytes.
    void assign(size_t idx, int r, uint64_t off) {
        const size_t l = idx / (size_t) NE;
        owner_[idx] = (uint8_t) r;
        off_[idx] = off;
        ++count[r][l], ++resident[r];
        used[r][l] += len_[idx];
    }
    void evict(size_t idx) {
        const int r = owner_[idx];
        if (r == kDsOwnerCpu) return;
        const size_t l = idx / (size_t) NE;
        owner_[idx] = kDsOwnerCpu;
        --count[r][l], --resident[r];
        used[r][l] -= len_[idx];
        arena[r].spans.free(off_[idx], len_[idx]);
    }
    /// Whether layer `l` may hold `len` more bytes on card `r` once `gone` bytes of `n_gone` of its experts left.
    bool within(int r, size_t l, uint64_t len, uint64_t gone = 0, int n_gone = 0) const {
        return count[r][l] - n_gone < cap[r][l] && used[r][l] - gone + len <= plan.budget[r][l];
    }

    /// Queues the RAM copies of `places` onto card `r`'s copy stream (the card current, on its thread).
    bool queue_copies(int r, const std::vector<Place>& places, std::string& err) {
        std::vector<void*> dst;
        std::vector<const void*> src;
        std::vector<size_t> n;
        const auto one = [&](void* d, const void* s, size_t bytes) {
            return cuda_ok(cudaMemcpyAsync(d, s, bytes, cudaMemcpyHostToDevice, copy_st[r]), "expert copy", err);
        };
        for (const Place& p : places) {
            const size_t idx = (size_t) p.idx;
            if (pinned[idx / (size_t) NE])
                dst.push_back(arena[r].ptr(p.off)), src.push_back(host(idx)), n.push_back((size_t) blob(idx));
            else if (!one(arena[r].ptr(p.off), host(idx), (size_t) blob(idx)))
                return false;
        }
        if (core::memcpy_batch_async(dst, src, n, copy_st[r])) return true;
        for (size_t i = 0; i < dst.size(); ++i)
            if (!one(dst[i], src[i], n[i])) return false;
        return true;
    }
    /// queue_copies and the wait for them: every byte is on the card when it returns true. The stream is idle either way.
    bool fill(int r, const std::vector<Place>& places, std::string& err) {
        const bool queued_all = queue_copies(r, places, err);
        return cuda_ok(cudaStreamSynchronize(copy_st[r]), "expert copies", err) && queued_all;
    }

    // ---- open -------------------------------------------------------------------------------------------------------

    bool load_rank(std::string& err) {
        if (cfg.expert_profile.empty()) return true;
        uint64_t bytes = 0;
        if (!platform::file_size(cfg.expert_profile, bytes))
            return refuse(err, "cannot read the expert profile " + cfg.expert_profile);
        std::vector<std::pair<int32_t, int32_t>> pairs;
        int64_t slots = 0;
        return core::read_expert_profile(core::FileRange{cfg.expert_profile, 0, bytes}, NL, NE, pairs, slots, err) &&
               core::build_expert_rank(pairs, NL, 0, NL, NE, rank, err);
    }

    /// Every expert's CPU format. Uses cfg.clamp_exp when given; else reads the pack's meta section at cfg.path.
    bool load_formats(std::string& err) {
        std::vector<float> clamp;
        if (!cfg.clamp_exp.empty()) {
            if ((int) cfg.clamp_exp.size() != NL)
                return refuse(err, "clamp_exp size does not match n_layers");
            clamp = cfg.clamp_exp;
        } else {
            Pack pack;
            if (!open_pack(cfg.path, pack, err)) return refuse(err, "the SwiGLU limits: " + err);
            if (pack.geo.n_layers != NL || pack.geo.n_expert != NE || (int) pack.geo.clamp_exp.size() != NL)
                return refuse(err, cfg.path + " is not the pack of these experts");
            clamp = std::move(pack.geo.clamp_exp);
        }
        fmt.resize(len_.size());
        act_stride = cpu::native_act_stride();
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e) {
                const ExpertLayer& el = cfg.layers[(size_t) l];
                cpu::NativeFmt& f = fmt[at(l, e)];
                if (!cpu::native_fmt(el.gu_type_of(e), el.d_type_of(e), cfg.n_embd, cfg.n_ff_exp, f, err,
                                     clamp[(size_t) l]))
                    return false;
                if (f.bytes > el.blob_size(e))
                    return refuse(err, "layer " + std::to_string(l) + " expert " + std::to_string(e) + " has " +
                                           std::to_string(el.blob_size(e)) + " bytes, its types need " + std::to_string(f.bytes));
                act_stride = std::max(act_stride, f.act_bytes);
            }
        act_stride = (act_stride + 63) / 64 * 64;
        return true;
    }

    bool open_ram(core::LoadPlan& reads, std::string& err) {
        std::vector<uint64_t> span((size_t) NL, 0);
        for (int l = 0; l < NL; ++l) {
            const ExpertLayer& el = cfg.layers[(size_t) l];
            for (int e = 0; e < NE; ++e)
                span[(size_t) l] = std::max(span[(size_t) l], el.blob_offset(e) - el.offset + el.blob_size(e));
            if (el.offset > cfg.experts_range.bytes || span[(size_t) l] > cfg.experts_range.bytes - el.offset)
                return refuse(err, "layer " + std::to_string(l) + " runs past the experts section");
            ram_total += core::ram_padded(span[(size_t) l]);
        }
        std::string why;
        if (!ds41_tp_ram_fits(ram_total, cfg.resident_budget, platform::pinnable_memory(), reads.planned_ram_bytes, platform::ram_reserve(), why))
            return refuse(err, why + " (" + std::to_string(ram_total >> 20) + " MiB of experts)");
        const bool huge = !core::pin_reaches_cma(ram_total);
        const int file = cfg.fd >= 0 ? reads.file_fd(cfg.fd) : reads.file(cfg.experts_range.path);
        ram.resize((size_t) NL);
        uint64_t committed = 0;
        for (size_t l = 0; l < (size_t) NL; ++l) {
            if (!ram[l].allocate(span[l], true, huge, /*all_devices=*/true))
                return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(ram_total >> 20) + " MiB)");
            if (ram[l].allocation_pinned()) committed += ram[l].capacity();
            core::LoadItem it;
            it.file = file;
            it.off = cfg.experts_range.offset + cfg.layers[l].offset;
            it.bytes = span[l];
            it.host = ram[l].data();
            reads.add(it);
        }
        reads.planned_ram_bytes += ram_total - std::min(ram_total, committed);   // the OS already counts what is committed
        return true;
    }

    /// Reads each card's room, plans the hot experts into it and maps the arenas.
    bool open_arenas(core::TpWorker& worker, std::string& err) {
        SeedInput in;
        in.n_layers = NL, in.n_expert = NE, in.len = &len_, in.rank = &rank;
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        const uint64_t side = floor_bytes() + core::pin_mapping_bytes(ram_total);
        uint64_t seg[2] = {0, 0}, room[2] = {0, 0};
        for (int r = 0; r < 2; ++r) {
            bool ok = false;
            on_rank(r, worker, [&] {
                size_t f = 0, t = 0;
                const uint64_t g = core::vmm::supported() ? core::vmm::granularity() : 0;
                if (g == 0 || core::gpu_mem_info(&f, &t) != cudaSuccess) return (void) cudaGetLastError();
                seg[r] = (kSegBytes + g - 1) / g * g;
                room[r] = f > need[r] + side ? f - need[r] - side : 0;
                ok = true;
            });
            if (!ok) return refuse(err, "GPU " + std::to_string(dev[r]) + " gives no free memory or no virtual memory management");
            in.arena[r] = room[r] / seg[r] * seg[r];
            in.counts[r].assign((size_t) NL, NE);
        }
        if (cfg.expert_cache > 0) {
            in.by_bytes = false;
            const SeedPlan most = plan_seed(in);
            DsTpSlotSplit sp;
            if (!ds41_tp_exact_slots(sp, most.n, NL, NE, cfg.expert_cache, cfg.diag_tier_vram, room[0] + room[1],
                                     cfg.vram_reserve_mib, err))
                return false;
            for (int r = 0; r < 2; ++r) in.counts[r] = sp.counts[r];
            plan = plan_seed(in);
            if (const int64_t n = plan.n[0] + plan.n[1]; n < cfg.expert_cache)   // the even split is a little larger
                return err = core::exact_slots_refusal(cfg.expert_cache, n, "", room[0] + room[1], cfg.vram_reserve_mib), false;
        } else if (cfg.diag_tier_vram >= 0) {
            in.by_bytes = false;
            const int64_t per = std::min(cfg.diag_tier_vram, NE);
            in.counts[0].assign((size_t) NL, (per + 1) / 2);
            in.counts[1].assign((size_t) NL, per / 2);
            plan = plan_seed(in);
            if (plan.n[0] + plan.n[1] < per * NL)
                log::warn(kTag, "tensor-mode experts: the cards hold %lld of the %lld experts asked",
                          (long long) (plan.n[0] + plan.n[1]), (long long) (per * NL));
        } else {
            plan = plan_seed(in);
        }
        const bool grows = in.by_bytes && plan.places.size() < len_.size();   // experts left over: promotions use every byte
        for (int r = 0; r < 2; ++r) {
            cap[r] = in.counts[r];
            const uint64_t bytes = plan.n[r] == 0 ? 0 : grows ? in.arena[r] : (plan.high[r] + kReadPast + seg[r] - 1) / seg[r] * seg[r];
            if (bytes == 0) continue;
            bool ok = false;
            std::string e;
            on_rank(r, worker, [&] { ok = arena[r].open(bytes, seg[r], e); });
            if (!ok) return refuse(err, "GPU " + std::to_string(dev[r]) + ": " + e);
        }
        for (const Place& p : plan.places)
            if (!arena[p.rank].spans.take(p.off, len_[(size_t) p.idx], arena[p.rank].limit()))
                return refuse(err, "the expert plan does not match its arena");
        return true;
    }
    uint64_t floor_bytes() const { return (uint64_t) std::max(cfg.vram_reserve_mib, 0) << 20; }

    // ---- promotions -------------------------------------------------------------------------------------------------

    /// Claims a span for candidate `idx`: free room on the card its layer has more left on, else the coldest expert of the
    /// layer on either card that was not used since the last promotions, trails by the margin and leaves room enough.
    bool claim(size_t idx, const size_t room[2], Place& out) {
        const size_t l = idx / (size_t) NE;
        const uint64_t len = len_[idx];
        const auto left = [&](int r) { return plan.budget[r][l] > used[r][l] ? plan.budget[r][l] - used[r][l] : 0; };
        const int first = left(0) != left(1) ? left(1) > left(0) : snake((int) l, (int) (idx % (size_t) NE));
        for (const int r : {first, 1 - first}) {
            if (room[r] == 0 || !within(r, l, len)) continue;
            const uint64_t off = arena[r].spans.alloc(len, arena[r].limit());
            if (off != kNone) return out = {(int32_t) idx, r, off}, true;
        }
        size_t victim = kNone;
        for (size_t x = l * (size_t) NE; x < (l + 1) * (size_t) NE; ++x) {
            const int r = owner_[x];
            if (r == kDsOwnerCpu || room[r] == 0 || stamp[x] > pass0 || (int) looks[idx] < (int) looks[x] + kAdmitMargin) continue;
            if (victim != kNone && !core::policy::yields_before(looks[x], stamp[x], looks[victim], stamp[victim])) continue;
            if (!within(r, l, len, len_[x], 1) || arena[r].spans.merged_span(off_[x], len_[x], arena[r].limit()) < len) continue;
            victim = x;
        }
        if (victim == kNone) return false;
        const int r = owner_[victim];
        evict(victim);
        const uint64_t off = arena[r].spans.alloc(len, arena[r].limit());
        if (off == kNone) return false;
        return out = {(int32_t) idx, r, off}, true;
    }

    /// Card `r`'s promotions behind the work already on `st`, and `st` behind them.
    bool issue(int r, cudaStream_t st, const std::vector<Place>& places, std::string& err) {
        const bool ok = cuda_ok(cudaEventRecord(use_ev[r], st), "use event", err) &&
                        cuda_ok(cudaStreamWaitEvent(copy_st[r], use_ev[r], 0), "copy wait", err) &&
                        queue_copies(r, places, err) &&
                        cuda_ok(cudaEventRecord(done_ev[r], copy_st[r]), "copy event", err) &&
                        cuda_ok(cudaStreamWaitEvent(st, done_ev[r], 0), "promotion wait", err);
        if (!ok) (void) cudaStreamSynchronize(copy_st[r]);   // nothing writes the spans the caller takes back
        return ok;
    }

    int promote(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker) {
        std::vector<int32_t> todo;
        todo.swap(cands);
        for (const int32_t c : todo) queued[(size_t) c] = 0;
        const uint64_t rows = *std::max_element(fresh.begin(), fresh.end());
        std::fill(fresh.begin(), fresh.end(), 0);
        const size_t most = (size_t) std::min<uint64_t>((uint64_t) kClaimsPerRow * std::max<uint64_t>(rows, 1), kPromoteCap);
        std::stable_sort(todo.begin(), todo.end(),
                         [&](int32_t a, int32_t b) { return looks[(size_t) a] > looks[(size_t) b]; });
        std::vector<Place> go[2];
        for (const int32_t c : todo) {
            const size_t idx = (size_t) c;
            if (owner_[idx] != kDsOwnerCpu || !pinned[idx / (size_t) NE]) continue;
            const size_t room[2] = {most / 2 - go[0].size(), most / 2 - go[1].size()};
            if (room[0] + room[1] == 0) break;
            Place p;
            if (!claim(idx, room, p)) continue;
            assign(idx, p.rank, p.off);
            go[p.rank].push_back(p);
        }
        pass0 = tick;
        if (go[0].empty() && go[1].empty()) return 0;
        bool ok[2] = {true, true};
        std::string e[2];
        const cudaStream_t st[2] = {st0, st1};
        on_both(worker, [&](int r) { if (!go[r].empty()) ok[r] = issue(r, st[r], go[r], e[r]); });
        int n = 0;
        for (int r = 0; r < 2; ++r) {
            if (ok[r]) {
                n += (int) go[r].size();
                continue;
            }
            for (const Place& p : go[r]) evict((size_t) p.idx);   // back to RAM, which still has them
            log::error(kTag, "tensor-mode experts: GPU %d promotions: %s", dev[r], e[r].c_str());
        }
        return n;
    }

    // ---- the CPU path -----------------------------------------------------------------------------------------------

    bool run_misses(int l, const float* x, const int32_t* ids, float* out, std::string& err) {
        const int k = cfg.top_k, rows = miss.back() / k + 1;
        const size_t base = (size_t) l * (size_t) NE, width = (size_t) cfg.n_embd;
        if (rows > act_rows) {
            platform::free_aligned(acts);
            act_rows = 0;
            acts = (uint8_t*) platform::alloc_aligned(act_stride * (size_t) rows, 64);
            if (!acts) return refuse(err, "cannot allocate the CPU activations of " + std::to_string(rows) + " rows");
            act_rows = rows;
        }
        // One batch for each activation format and kernel family; the experts' own types ride on their jobs.
        while (!miss.empty()) {
            const cpu::NativeFmt& f = fmt[base + (size_t) ids[miss.front()]];
            quant.assign((size_t) rows, 0);
            jobs.clear();
            size_t later = 0;
            for (const int32_t p : miss) {
                const int e = ids[p], t = p / k;
                const cpu::NativeFmt& fe = fmt[base + (size_t) e];
                if (fe.gu_act != f.gu_act || exl3_family(fe.gu_type) != exl3_family(f.gu_type)) {
                    miss[later++] = p;
                    continue;
                }
                uint8_t* act = acts + (size_t) t * act_stride;
                if (!quant[(size_t) t]) cpu::native_quant_act(f, x + (size_t) t * width, act), quant[(size_t) t] = 1;
                int32_t& j = job_of[(size_t) e];
                if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                    j = (int32_t) jobs.size();
                    jobs.emplace_back();
                    jobs.back().blob = host(base + (size_t) e);
                    jobs.back().fmt = &fe;
                }
                cpu::ExpertJobMulti& job = jobs[(size_t) j];
                job.nact[job.nt] = act;
                job.out[job.nt++] = out + (size_t) p * width;
            }
            miss.resize(later);
            pool->run_split_multi_native(f, jobs.data(), (int) jobs.size(), /*decode=*/true);
            std::fill(job_of.begin(), job_of.end(), -1);
        }
        return true;
    }
};

DsTpExpertStore::DsTpExpertStore() : impl_(std::make_unique<Impl>()) {}
DsTpExpertStore::~DsTpExpertStore() = default;

bool DsTpExpertStore::open(const DsTpExpertConfig& cfg, core::TpWorker& worker, core::LoadPlan& reads, std::string& err) {
    Impl& p = *impl_;
    if (!p.owner_.empty()) return refuse(err, "the store is already open");
    if (cfg.n_layers <= 0 || cfg.n_expert <= 0 || cfg.top_k <= 0 || cfg.n_embd <= 0 || cfg.n_ff_exp <= 0 ||
        (int64_t) cfg.n_layers * cfg.n_expert > std::numeric_limits<int32_t>::max() || (int) cfg.layers.size() != cfg.n_layers)
        return refuse(err, "the geometry does not fit the store");
    if (cfg.dev0 == cfg.dev1 || !worker.active() || worker.device() != cfg.dev1)
        return refuse(err, "the worker does not hold the second card");
    for (const ExpertLayer& el : cfg.layers) {
        const size_t n = (size_t) cfg.n_expert;
        if (el.has_per_expert() && (el.expert_bytes.size() != n || el.expert_off.size() != n || el.expert_gu_type.size() != n ||
                                    el.expert_d_type.size() != n))
            return refuse(err, "a layer's per-expert tables do not cover its experts");
        for (int e = 0; e < cfg.n_expert; ++e)
            if (el.blob_size(e) == 0) return refuse(err, "an expert has no bytes");
    }
    p.cfg = cfg;
    p.NL = cfg.n_layers, p.NE = cfg.n_expert;
    p.dev[0] = cfg.dev0, p.dev[1] = cfg.dev1;
    const size_t n = (size_t) p.NL * (size_t) p.NE;
    p.len_.resize(n);
    for (size_t i = 0; i < n; ++i) p.len_[i] = align256(p.blob(i));
    if (!p.load_rank(err) || !p.load_formats(err) || !p.open_ram(reads, err) || !p.open_arenas(worker, err)) return false;
    const cpu::PoolAffinity aff = cfg.pool_affinity_given ? cfg.pool_affinity : cpu::PoolAffinity::All;
    p.pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(cfg.pool_workers, cfg.pool_affinity_given, aff), aff);
    p.job_of.assign((size_t) p.NE, -1);
    p.off_.assign(n, 0), p.looks.assign(n, 0), p.stamp.assign(n, 0), p.queued.assign(n, 0);
    p.tokens.assign((size_t) p.NL, 0), p.fresh.assign((size_t) p.NL, 0), p.pinned.assign((size_t) p.NL, 0);
    for (int r = 0; r < 2; ++r) p.count[r].assign((size_t) p.NL, 0), p.used[r].assign((size_t) p.NL, 0);
    p.owner_.assign(n, kDsOwnerCpu);
    return true;
}

bool DsTpExpertStore::attach(core::TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (p.owner_.empty() || p.attached) return refuse(err, "attach needs a store that open() just planned");
    p.pins = core::pin_ram_spans(p.ram, /*mapped=*/false);
    int loose = 0;
    for (size_t l = 0; l < p.ram.size(); ++l) {
        p.pinned[l] = p.ram[l].allocation_pinned() || (l < p.pins.size() && p.pins[l].registered_bytes >= p.ram[l].bytes());
        loose += !p.pinned[l];
    }
    if (loose) log::warn(kTag, "tensor-mode experts: %d of %d RAM layers not pinned (never promoted)", loose, p.NL);
    std::vector<Place> seed[2];
    for (const Place& s : p.plan.places) seed[s.rank].push_back(s);
    bool ok[2] = {true, true};
    std::string e[2];
    p.on_both(worker, [&](int r) {
        ok[r] = cuda_ok(cudaStreamCreateWithFlags(&p.copy_st[r], cudaStreamNonBlocking), "copy stream", e[r]) &&
                cuda_ok(cudaEventCreateWithFlags(&p.use_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                cuda_ok(cudaEventCreateWithFlags(&p.done_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                p.fill(r, seed[r], e[r]);
    });
    for (int r = 0; r < 2; ++r)
        if (!ok[r]) return refuse(err, "GPU " + std::to_string(p.dev[r]) + ": " + e[r]);
    for (const Place& s : p.plan.places) p.assign((size_t) s.idx, s.rank, s.off);
    p.plan.places = {};
    p.attached = true;
    return true;
}

uint8_t DsTpExpertStore::owner(int layer, int expert) const {
    return impl_->inside(layer, expert) ? impl_->owner_[impl_->at(layer, expert)] : (uint8_t) kDsOwnerCpu;
}
const uint8_t* DsTpExpertStore::resident_dev(int rank, int layer, int expert) const {
    const Impl& p = *impl_;
    if (rank < 0 || rank > 1 || !p.inside(layer, expert)) return nullptr;
    const size_t idx = p.at(layer, expert);
    return p.owner_[idx] == rank ? p.arena[rank].ptr(p.off_[idx]) : nullptr;
}
const uint8_t* DsTpExpertStore::host_blob(int layer, int expert) const {
    return impl_->inside(layer, expert) ? impl_->host(impl_->at(layer, expert)) : nullptr;
}
bool DsTpExpertStore::host_pinned(int layer, int expert) const {
    return impl_->inside(layer, expert) && impl_->pinned[(size_t) layer] != 0;
}
int64_t DsTpExpertStore::resident_count(int rank) const { return impl_->resident[rank & 1]; }
// The arena has no fixed slots: its count is the experts it was seeded with (or holds now, when promotions of smaller ones
// made it more), and while part of it is lent the ones it holds.
int64_t DsTpExpertStore::total_slots(int rank) const {
    const int r = rank & 1;
    return lent_bytes(r) > 0 ? impl_->resident[r] : std::max(impl_->plan.n[r], impl_->resident[r]);
}
int64_t DsTpExpertStore::total_bytes(int rank) const { return (int64_t) impl_->arena[rank & 1].mapped(); }
bool DsTpExpertStore::is_frozen() const { return impl_->cfg.diag_tier_frozen; }

void DsTpExpertStore::snapshot_layer(int rank, int layer, LayerLookup& out) const {
    const int n = impl_->NE;
    out.layer = layer;
    out.rank = rank;
    out.dev_ptr.resize((size_t) n), out.is_local.resize((size_t) n), out.is_cpu.resize((size_t) n);
    for (int e = 0; e < n; ++e) {
        const uint8_t o = owner(layer, e);
        out.dev_ptr[(size_t) e] = resident_dev(rank, layer, e);
        out.is_local[(size_t) e] = o == rank && o != kDsOwnerCpu;
        out.is_cpu[(size_t) e] = o == kDsOwnerCpu;
    }
}

void DsTpExpertStore::record_picks(int layer, const int32_t* ids, int n_ids) {
    Impl& p = *impl_;
    if (p.cfg.diag_tier_frozen || !p.attached || layer < 0 || layer >= p.NL || n_ids <= 0) return;
    const size_t base = p.at(layer, 0);
    const int k = p.cfg.top_k;
    const uint64_t rows = (uint64_t) ((n_ids + k - 1) / k);
    if (core::policy::crosses(p.tokens[(size_t) layer], rows, kVictimHalfLife))
        for (size_t i = base; i < base + (size_t) p.NE; ++i) p.looks[i] >>= 1;
    p.tokens[(size_t) layer] += rows;
    p.fresh[(size_t) layer] += rows;
    // an expert counts once a call however many of its rows pick it, so one window cannot turn the cards over
    const uint64_t before = p.tick;
    p.uniq.clear();
    for (int i = 0; i < n_ids; ++i) {
        if (i % k == 0) ++p.tick;
        if (ids[i] < 0 || ids[i] >= p.NE) continue;
        uint64_t& st = p.stamp[base + (size_t) ids[i]];
        if (st <= before) p.uniq.push_back(ids[i]);
        st = p.tick;
    }
    for (const int32_t e : p.uniq) {
        const size_t idx = base + (size_t) e;
        core::policy::count_look(p.looks[idx]);
        if (p.owner_[idx] == kDsOwnerCpu && !p.queued[idx]) p.queued[idx] = 1, p.cands.push_back((int32_t) idx);
    }
}

int DsTpExpertStore::promote_pending(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker) {
    Impl& p = *impl_;
    if (p.cfg.diag_tier_frozen || !p.attached) return 0;
    return p.promote(st0, st1, worker);
}

// Gives back at least `bytes` more of the card's arena (whole segments), whatever it has lent before.
bool DsTpExpertStore::lend(int rank, uint64_t bytes, cudaStream_t stream, core::TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || !p.attached) return refuse(err, "a lend needs an attached store and rank 0 or 1");
    if (bytes == 0) return true;
    Arena& a = p.arena[rank];
    const std::string gpu = "GPU " + std::to_string(p.dev[rank]);
    if (bytes > a.mapped())
        return refuse(err, gpu + " cannot lend " + std::to_string(bytes >> 20) + " MiB of its " + std::to_string(a.mapped() >> 20) + " MiB of experts");
    const uint64_t keep = (a.mapped() - bytes) / a.seg() * a.seg();
    bool ok = false;
    std::string e;
    p.on_rank(rank, worker, [&] {
        ok = cuda_ok(cudaStreamSynchronize(stream), "the work before the lend", e) &&
             cuda_ok(cudaStreamSynchronize(p.copy_st[rank]), "the copies before the lend", e);
    });
    if (!ok) return refuse(err, gpu + ": " + e);
    std::vector<Place> tail;
    for (size_t i = 0; i < p.owner_.size(); ++i)
        if (p.owner_[i] == rank && p.off_[i] + p.len_[i] > arena_limit(keep)) tail.push_back({(int32_t) i, rank, p.off_[i]});
    for (const Place& t : tail) p.evict((size_t) t.idx);
    p.on_rank(rank, worker, [&] { ok = a.unmap_to(keep, e); });
    for (const Place& t : tail) {
        // a refused release leaves the lower segments mapped and their bytes as they were
        if (!ok && a.spans.take(t.off, p.len_[(size_t) t.idx], a.limit())) p.assign((size_t) t.idx, rank, t.off);
        else p.lent[rank].push_back(t);
    }
    return ok || refuse(err, gpu + ": " + e);
}

// Takes back what the card has free above the reserve and refills it with the experts the lends took off. True with bytes
// still lent when the card lacks the memory: a later reclaim takes the rest.
bool DsTpExpertStore::reclaim(int rank, cudaStream_t stream, core::TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || !p.attached) return refuse(err, "a reclaim needs an attached store and rank 0 or 1");
    Arena& a = p.arena[rank];
    if (lent_bytes(rank) == 0 && p.lent[rank].empty()) return true;
    bool ok = false, grown = false;
    std::string e;
    p.on_rank(rank, worker, [&] {
        size_t f = 0, t = 0;
        if (!cuda_ok(cudaStreamSynchronize(stream), "the work before the reclaim", e) ||
            !cuda_ok(core::gpu_mem_info(&f, &t), "free memory", e))
            return;
        const uint64_t room = f > p.floor_bytes() ? f - p.floor_bytes() : 0;
        bool oom = false;
        ok = true;
        grown = a.map_to(a.mapped() + std::min(room, a.full() - a.mapped()), oom, e);
    });
    if (!ok) return refuse(err, "GPU " + std::to_string(p.dev[rank]) + ": " + e);
    std::vector<Place> back, wait;
    std::vector<uint8_t> seen(p.owner_.size(), 0);
    std::vector<uint64_t> more((size_t) p.NL, 0);
    std::vector<int64_t> n_more((size_t) p.NL, 0);
    for (Place t : p.lent[rank]) {
        const size_t idx = (size_t) t.idx, l = idx / (size_t) p.NE;
        if (p.owner_[idx] != kDsOwnerCpu || seen[idx]) continue;   // promoted meanwhile, or lent twice
        seen[idx] = 1;
        const uint64_t len = p.len_[idx];
        const bool fits = p.count[rank][l] + n_more[l] < p.cap[rank][l] && p.used[rank][l] + more[l] + len <= p.plan.budget[rank][l];
        if (fits && !a.spans.take(t.off, len, a.limit())) t.off = a.spans.alloc(len, a.limit());
        if (!fits || t.off == kNone) {
            wait.push_back({t.idx, rank, p.off_[idx]});
            continue;
        }
        ++n_more[l], more[l] += len;
        back.push_back(t);
    }
    p.on_rank(rank, worker, [&] { ok = p.fill(rank, back, e); });
    for (const Place& t : back) {
        if (ok) p.assign((size_t) t.idx, rank, t.off);
        else a.spans.free(t.off, p.len_[(size_t) t.idx]), wait.push_back(t);
    }
    if (ok && lent_bytes(rank) == 0) wait.clear();   // promotions took their room
    p.lent[rank].swap(wait);
    if (!ok || !grown) return refuse(err, "GPU " + std::to_string(p.dev[rank]) + ": " + e);
    if (const uint64_t out = lent_bytes(rank))
        log::warn(kTag, "tensor-mode experts: GPU %d still has %llu MiB of experts lent", p.dev[rank], (unsigned long long) (out >> 20));
    return true;
}

uint64_t DsTpExpertStore::lent_bytes(int rank) const { return impl_->arena[rank & 1].full() - impl_->arena[rank & 1].mapped(); }

// The rows of the pairs a card computes (and of negative ids) are left as they are.
bool DsTpExpertStore::run_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows, std::string& err) {
    Impl& p = *impl_;
    if (p.owner_.empty() || layer < 0 || layer >= p.NL || T < 0 || T > std::numeric_limits<int32_t>::max() / p.cfg.top_k)
        return refuse(err, "no CPU experts for layer " + std::to_string(layer) + " with " + std::to_string(T) + " rows");
    const uint8_t* own = p.owner_.data() + p.at(layer, 0);
    p.miss.clear();
    for (int32_t i = 0; i < T * p.cfg.top_k; ++i) {
        const int32_t e = h_ids[i];
        if (e < 0) continue;
        if (e >= p.NE) return refuse(err, "layer " + std::to_string(layer) + " picked expert " + std::to_string(e));
        if (own[e] == kDsOwnerCpu) p.miss.push_back(i);
    }
    return p.miss.empty() || p.run_misses(layer, h_x, h_ids, h_rows, err);
}

void DsTpExpertStore::log_summary(const char* area) const {
    const Impl& p = *impl_;
    if (p.owner_.empty()) return;
    const double gib = 1073741824.0;
    for (int r = 0; r < 2; ++r) {
        uint64_t bytes = 0;
        for (const uint64_t b : p.used[r]) bytes += b;
        log::info(area, "tensor-mode experts: GPU %d holds %lld experts, %.2f of %.2f GiB", p.dev[r], (long long) p.resident[r],
                  (double) bytes / gib, (double) p.arena[r].mapped() / gib);
    }
    log::info(area, "tensor-mode experts: %lld on the CPU (%d pool workers), RAM tier %.2f GiB%s",
              (long long) p.owner_.size() - (long long) (p.resident[0] + p.resident[1]), p.pool->workers(),
              (double) p.ram_total / gib, p.cfg.diag_tier_frozen ? ", frozen" : "");
    std::string s;
    for (size_t l = 0; l < (size_t) p.NL; ++l)
        s += " " + std::to_string(l) + ":" + std::to_string(p.count[0][l]) + "+" + std::to_string(p.count[1][l]) + "/" +
             std::to_string((p.used[0][l] + p.used[1][l]) >> 20);
    log::info(area, "tensor-mode experts by layer (GPU %d + GPU %d / MiB):%s", p.dev[0], p.dev[1], s.c_str());
}

}  // namespace basalt::models::deepseek41
