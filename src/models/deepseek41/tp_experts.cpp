// src/models/deepseek41/tp_experts.cpp - the TP=2 routed-expert store of DeepSeek-V4.1: the RAM tier that holds the
// experts, a byte arena on each card with the hot ones, the one owner table over both, async promotions, dual-card PCIe
// DMA-on-miss, and the CPU path of remaining misses.
//
// An expert is on at most one card. Its RAM copy stays while it is there, so taking it off a card is a table change and
// never a copy. Where RAM is too small for every expert, some of the cards' experts have no RAM copy and stay on their card
// (tp_experts_home.hpp): an expert the CPU owns always has one. The RAM copies move to the experts that cool down. CUDA calls for the second card run on the TpWorker's thread, the first card's on the caller's.
#include "models/deepseek41/tp_experts.hpp"

#include "models/deepseek41/tp_experts_impl.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace cpu = kernels::cpu;

using namespace ds_tp_detail;

DsTpExpertStore::DsTpExpertStore() : impl_(std::make_unique<Impl>()) {}
DsTpExpertStore::~DsTpExpertStore() = default;

bool DsTpExpertStore::open(const DsTpExpertConfig& cfg, core::TpWorker& worker, core::LoadPlan& reads, std::string& err) {
    Impl& p = *impl_;
    if (!p.owner_.empty()) return refuse(err, "the store is already open");
    if (cfg.n_layers <= 0 || cfg.n_expert <= 0 || cfg.top_k <= 0 || cfg.n_embd <= 0 || cfg.n_ff_exp <= 0 ||
        (int64_t) cfg.n_layers * cfg.n_expert > std::numeric_limits<int32_t>::max() ||
        (int) cfg.layers.size() != cfg.n_layers)
        return refuse(err, "the geometry does not fit the store");
    if (cfg.dev0 == cfg.dev1 || !worker.active() || worker.device() != cfg.dev1)
        return refuse(err, "the worker does not hold the second card");
    for (const ExpertLayer& el : cfg.layers) {
        const size_t n = (size_t) cfg.n_expert;
        if (el.has_per_expert() && (el.expert_bytes.size() != n || el.expert_off.size() != n ||
                                    el.expert_gu_type.size() != n || el.expert_d_type.size() != n))
            return refuse(err, "a layer's per-expert tables do not cover its experts");
        for (int e = 0; e < cfg.n_expert; ++e)
            if (el.blob_size(e) == 0) return refuse(err, "an expert has no bytes");
    }
    p.cfg = cfg;
    p.NL = cfg.n_layers, p.NE = cfg.n_expert;
    p.dev[0] = cfg.dev0, p.dev[1] = cfg.dev1;
    const size_t n = (size_t) p.NL * (size_t) p.NE;
    p.len_.resize(n);
    p.blob_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        p.blob_[i] = cfg.layers[i / (size_t) p.NE].blob_size((int) (i % (size_t) p.NE));
        p.len_[i] = align256(p.blob_[i]);
    }
    p.admit = parse_admit_env();
    p.rehome_cfg = parse_rehome_env();
    p.weight = score_weights(p.len_, p.admit.by_bytes);
    if (const AdmitCfg& a = p.admit; a.by_bytes || a.half_life != kVictimHalfLife || a.margin != kAdmitMargin)
        log::info(kTag, "tensor-mode experts: policy override: by_bytes %d, half-life %d rows, admit margin %d (T > 3)",
                  (int) a.by_bytes, a.half_life, a.margin);
    std::string why;
    if (!load_expert_rank(cfg.expert_profile, p.NL, p.NE, p.rank, err) || !p.load_formats(err) || !p.size_ram(reads, why, err))
        return false;
    // RAM that holds every expert is taken first; else the arenas say which experts the RAM can leave out
    const bool all = p.pack_ram <= p.ram_room;
    if ((all && !p.open_ram(reads, err)) || !p.open_bus_banks(worker, err) || !p.open_arenas(worker, err) ||
        (!all && (!p.choose_homes(reads, err) || !p.open_ram(reads, err))))
        return false;
    const cpu::PoolAffinity aff = cfg.pool_affinity_given ? cfg.pool_affinity : cpu::PoolAffinity::All;
    p.pool = std::make_unique<cpu::ExpertPool>(
        cpu::start_pool_workers(cfg.pool_workers, cfg.pool_affinity_given, aff), aff);
    p.cpu_batch.open(p.NE, cfg.top_k, cfg.n_embd, p.act_stride);
    p.fetch_pos.assign((size_t) p.NE, -1);
    p.fetch_cands.reserve((size_t) std::min(p.NE, 128));
    p.off_.assign(n, 0), p.looks.assign(n, 0), p.stamp.assign(n, 0), p.queued.assign(n, 0);
    p.inflight_flag.assign(n, 0);
    p.tokens.assign((size_t) p.NL, 0), p.fresh.assign((size_t) p.NL, 0), p.last_rows.assign((size_t) p.NL, 0);
    p.pinned.assign((size_t) p.NL, 0);
    for (int r = 0; r < 2; ++r) {
        p.count[r].assign((size_t) p.NL, 0);
        p.used[r].assign((size_t) p.NL, 0);
        p.inflight_cnt[r].assign((size_t) p.NL, 0);
        p.inflight_bytes[r].assign((size_t) p.NL, 0);
    }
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
    for (const Place& s : p.plan.places)
        if (p.home_[(size_t) s.idx].ptr) seed[s.rank].push_back(s);   // the loader put the sole copies in place
    bool ok[2] = {true, true};
    std::string e[2];
    p.on_both(worker, [&](int r) {
        ok[r] = cuda_ok(cudaStreamCreateWithFlags(&p.copy_st[r], cudaStreamNonBlocking), "copy stream", e[r]) &&
                cuda_ok(cudaEventCreateWithFlags(&p.use_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                cuda_ok(cudaEventCreateWithFlags(&p.done_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                (!p.bus_on ||
                 (cuda_ok(cudaStreamCreateWithFlags(&p.fetch_st[r], cudaStreamNonBlocking), "fetch stream", e[r]) &&
                  cuda_ok(cudaEventCreateWithFlags(&p.fetch_done[r][0], cudaEventDisableTiming), "fetch event", e[r]) &&
                  cuda_ok(cudaEventCreateWithFlags(&p.fetch_done[r][1], cudaEventDisableTiming), "fetch event", e[r]) &&
                  cuda_ok(cudaEventCreateWithFlags(&p.bank_free[r][0], cudaEventDisableTiming), "bank event", e[r]) &&
                  cuda_ok(cudaEventCreateWithFlags(&p.bank_free[r][1], cudaEventDisableTiming), "bank event", e[r]))) &&
                p.fill(r, seed[r], e[r]);
    });
    for (int r = 0; r < 2; ++r)
        if (!ok[r]) return refuse(err, "GPU " + std::to_string(p.dev[r]) + ": " + e[r]);
    for (const Place& s : p.plan.places) p.assign((size_t) s.idx, s.rank, s.off);
    p.plan.places = {}, p.sole.place = {};
    // a home may move to another layer's expert, so every layer's RAM has to be pinned
    p.rehome_on = p.sole_n > 0 && !p.cfg.diag_tier_frozen && loose == 0 && env_int("BASALT_TP2_REHOME", 0, 1, 1) == 1;
    if (p.sole_n > 0) log::info(kTag, "tensor-mode experts: re-homing of sole copies %s", p.rehome_on ? "on" : "off");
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
uint64_t DsTpExpertStore::owner_epoch() const { return impl_->epoch; }
void DsTpExpertStore::held_table(int32_t* out) const {
    for (const uint8_t o : impl_->owner_) *out++ = o == kDsOwnerCpu ? -1 : 0;
}
int64_t DsTpExpertStore::resident_count(int rank) const { return impl_->resident[rank & 1]; }
int64_t DsTpExpertStore::total_slots(int rank) const {
    const int r = rank & 1;
    return lent_bytes(r) > 0 ? impl_->resident[r] : std::max(impl_->plan.n[r], impl_->resident[r]);
}
int64_t DsTpExpertStore::total_bytes(int rank) const { return (int64_t) impl_->arena[rank & 1].mapped(); }
bool DsTpExpertStore::is_frozen() const { return impl_->cfg.diag_tier_frozen; }
bool DsTpExpertStore::bus_enabled() const { return impl_->bus_on; }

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
    p.last_rows[(size_t) layer] = (int32_t) rows;
    if (core::policy::crosses(p.tokens[(size_t) layer], rows, (uint64_t) p.admit.half_life))
        for (size_t i = base; i < base + (size_t) p.NE; ++i) p.looks[i] >>= 1;
    p.tokens[(size_t) layer] += rows;
    p.fresh[(size_t) layer] += rows;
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
        p.stat_sole_looks += p.owner_[idx] != kDsOwnerCpu && !p.home_[idx].ptr;
        if (p.owner_[idx] == kDsOwnerCpu && !p.inflight_flag[idx] && !p.queued[idx])
            p.queued[idx] = 1, p.cands.push_back((int32_t) idx);
    }
}

void DsTpExpertStore::reset_usage() {
    Impl& p = *impl_;
    if (p.owner_.empty() || p.cfg.diag_tier_frozen) return;
    std::fill(p.looks.begin(), p.looks.end(), (uint16_t) 0);
    std::fill(p.stamp.begin(), p.stamp.end(), (uint64_t) 0);
    std::fill(p.queued.begin(), p.queued.end(), (uint8_t) 0);
    std::fill(p.tokens.begin(), p.tokens.end(), (uint64_t) 0);
    std::fill(p.fresh.begin(), p.fresh.end(), (uint64_t) 0);
    std::fill(p.last_rows.begin(), p.last_rows.end(), (int32_t) 0);
    p.cands.clear();
    p.tick = 0;
    p.pass0 = 0;
}

int DsTpExpertStore::promote_pending(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker) {
    Impl& p = *impl_;
    if (p.cfg.diag_tier_frozen || !p.attached) return 0;
    return p.promote(st0, st1, worker);
}

int DsTpExpertStore::plan_fetch(int layer, const int32_t* ids, int T, FetchPlan& out) {
    Impl& p = *impl_;
    out.layer = layer;
    out.bank_slot = layer & 1;
    out.clear(p.NE);
    if (!p.bus_on || p.cfg.diag_tier_frozen || !p.attached || layer < 0 || layer >= p.NL || T <= 0 ||
        !p.pinned[(size_t) layer])
        return 0;
    const size_t l = (size_t) layer;
    bool has_free_room = false;
    for (int r = 0; r < 2; ++r)
        if (p.count[r][l] + p.inflight_cnt[r][l] < p.cap[r][l] &&
            p.used[r][l] + p.inflight_bytes[r][l] < p.plan.budget[r][l])
            has_free_room = true;
    uint8_t* slot_ptr[2] = {p.bank[0][out.bank_slot], p.bank[1][out.bank_slot]};
    return select_fetch_plan(layer, p.NE, T, ids, T * p.cfg.top_k, p.owner_.data(), p.len_.data(), p.looks.data(),
                             p.weight.data(), p.admit.margin, p.stamp.data(), p.pass0, has_free_room, p.bus_share,
                             p.bus_cap, p.bus_probe_tick, slot_ptr, p.bank_bytes, p.fetch_cands, p.fetch_pos, out,
                             [&](size_t x) { return p.home_[x].ptr != nullptr; });
}

bool DsTpExpertStore::issue_fetch(int rank, const FetchPlan& fp, int bank_slot, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || bank_slot < 0 || bank_slot > 1 || fp.items[rank].empty() || !p.bus_on || !p.fetch_st[rank])
        return true;
    std::vector<void*> dst;
    std::vector<const void*> src;
    std::vector<size_t> n;
    dst.reserve(fp.items[rank].size()), src.reserve(fp.items[rank].size()), n.reserve(fp.items[rank].size());
    for (const FetchItem& it : fp.items[rank])
        dst.push_back(it.dst), src.push_back(p.host((size_t) it.idx)), n.push_back((size_t) it.bytes);
    bool ok = !p.bank_armed[rank][bank_slot] ||
              cuda_ok(cudaStreamWaitEvent(p.fetch_st[rank], p.bank_free[rank][bank_slot], 0), "bus bank wait", err);
    if (ok)
        ok = queue_raw_copies_impl(p.fetch_st[rank], dst, src, n, err) &&
             cuda_ok(cudaEventRecord(p.fetch_done[rank][bank_slot], p.fetch_st[rank]), "bus fetch event", err);
    if (ok) {
        (void) cudaStreamQuery(p.fetch_st[rank]);
        if (p.copy_st[rank]) (void) cudaStreamWaitEvent(p.copy_st[rank], p.fetch_done[rank][bank_slot], 0);
    } else {
        (void) cudaStreamSynchronize(p.fetch_st[rank]);
        p.bank_armed[rank][bank_slot] = false;
    }
    return ok;
}

bool DsTpExpertStore::await_fetch(int rank, int bank_slot, cudaStream_t st, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || bank_slot < 0 || bank_slot > 1 || !p.fetch_done[rank][bank_slot]) return true;
    return cuda_ok(cudaStreamWaitEvent(st, p.fetch_done[rank][bank_slot], 0), "bus fetch await", err);
}

bool DsTpExpertStore::release_fetch(int rank, int bank_slot, cudaStream_t st, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || bank_slot < 0 || bank_slot > 1 || !p.bank_free[rank][bank_slot]) return true;
    const bool ok = cuda_ok(cudaEventRecord(p.bank_free[rank][bank_slot], st), "bus bank release", err);
    p.bank_armed[rank][bank_slot] = ok;
    return ok;
}

int DsTpExpertStore::query_fetch_busy(int rank, int bank_slot) const {
    const Impl& p = *impl_;
    if (rank < 0 || rank > 1 || bank_slot < 0 || bank_slot > 1 || !p.fetch_done[rank][bank_slot]) return -1;
    const cudaError_t q = cudaEventQuery(p.fetch_done[rank][bank_slot]);
    if (q == cudaSuccess) return 0;
    if (q == cudaErrorNotReady) return 1;
    (void) cudaGetLastError();
    return -1;
}

void DsTpExpertStore::update_bus_share(bool bus_busy) {
    Impl& p = *impl_;
    if (!p.bus_on || p.bus_cap <= 0.0f) return;
    const float raw = core::policy::update_bus_share(p.bus_share, bus_busy, p.bus_obs);
    const float lo = std::min(core::policy::kBusShareMin, p.bus_cap);
    p.bus_share = std::clamp(raw, lo, p.bus_cap);
    p.bus_share_sum += (double) p.bus_share;
    ++p.bus_obs;
}

void DsTpExpertStore::sync_async_ops(core::TpWorker& worker) {
    Impl& p = *impl_;
    if (!p.attached) return;
    std::string e;
    for (int r = 0; r < 2; ++r) {
        if (!p.settle_fetch(r, worker, e))
            log::error(kTag, "tensor-mode experts: GPU %d %s", p.dev[r], e.c_str()), e.clear();
        if (!p.settle_inflight(r, worker, e))
            log::error(kTag, "tensor-mode experts: GPU %d %s", p.dev[r], e.c_str()), e.clear();
    }
}

void DsTpExpertStore::note_layer_stats(int64_t hits, int64_t bus, int64_t cpu) {
    Impl& p = *impl_;
    p.stat_hits += hits;
    p.stat_bus += bus;
    p.stat_cpu += cpu;
}

void DsTpExpertStore::log_tier_final() const {
    const Impl& p = *impl_;
    const int64_t n = p.stat_hits + p.stat_bus + p.stat_cpu;
    if (n <= 0) return;
    const double avg = p.bus_on ? (p.bus_obs > 0 ? p.bus_share_sum / (double) p.bus_obs : (double) p.bus_share) : 0.0;
    const double cap = p.bus_on ? (double) p.bus_cap : 0.0;
    log::info(kTag,
              "TIER final: %llu lookups: %.1f%% VRAM, 0.0%% second card, %.1f%% bus copy, %.1f%% CPU (file 0.0%%); "
              "promoted %llu, dropped 0, bus %.0f%%/%.0f%%",
              (unsigned long long) n,
              100.0 * (double) p.stat_hits / (double) n,
              100.0 * (double) p.stat_bus / (double) n,
              100.0 * (double) p.stat_cpu / (double) n,
              (unsigned long long) p.stat_promoted,
              100.0 * avg, 100.0 * cap);
    if (p.sole.n > 0)
        log::info(kTag, "TIER final: %lld sole copies (%s), RAM tier %s, %s short, loan line %s a card; re-homing %s: "
                  "donated %lld, rescued %lld, failed %lld, moved again %lld, %lld lookups of sole copies, %zu homes free",
                  (long long) p.sole_n, gib_text(p.sole_bytes).c_str(), gib_text(p.ram_total).c_str(),
                  gib_text(p.pack_ram - p.ram_room).c_str(), gib_text(p.sole.loan).c_str(), p.rehome_on ? "on" : "off",
                  (long long) p.stat_donated, (long long) p.stat_rescued, (long long) p.stat_rescue_failed,
                  (long long) p.stat_moved_again, (long long) p.stat_sole_looks,
                  p.pool_homes.free() + p.pool_homes.parked());
    if (p.pool && p.pool->multi_bytes > 0) {
        const double ms = p.pool->ms_multi_gu + p.pool->ms_multi_down;
        log::info(kTag, "TIER final: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s",
                  (double) p.pool->multi_bytes / 1e6, ms, (double) p.pool->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
    }
}

// Gives back at least `bytes` more of the card's arena (whole segments), whatever it has lent before.
bool DsTpExpertStore::lend(int rank, uint64_t bytes, cudaStream_t stream, core::TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || !p.attached) return refuse(err, "a lend needs an attached store and rank 0 or 1");
    if (bytes == 0) return true;
    Arena& a = p.arena[rank];
    const std::string gpu = "GPU " + std::to_string(p.dev[rank]);
    if (bytes > a.mapped())
        return refuse(err, gpu + " cannot lend " + std::to_string(bytes >> 20) + " MiB of its " +
                               std::to_string(a.mapped() >> 20) + " MiB of experts");
    const uint64_t keep = (a.mapped() - bytes) / a.seg() * a.seg();
    bool ok = false;
    std::string e;
    p.on_rank(rank, worker, [&] { ok = cuda_ok(cudaStreamSynchronize(stream), "the work before the lend", e); });
    if (ok) ok = p.settle_fetch(rank, worker, e);
    if (ok) ok = p.settle_inflight(rank, worker, e);
    if (!ok) return refuse(err, gpu + ": " + e);
    std::vector<Place> tail;
    for (size_t i = 0; i < p.owner_.size(); ++i)
        if (p.owner_[i] == rank && p.off_[i] + p.len_[i] > arena_limit(keep))
            tail.push_back({(int32_t) i, rank, p.off_[i]});
    for (const Place& t : tail)
        if (!p.home_[(size_t) t.idx].ptr)
            return refuse(err, gpu + " can lend " + std::to_string(lendable_bytes(rank) >> 20) + " MiB, not " +
                                   std::to_string(bytes >> 20) + ": the experts below have no RAM copy");
    for (const Place& t : tail) p.evict((size_t) t.idx);
    p.on_rank(rank, worker, [&] { ok = a.unmap_to(keep, e); });
    for (const Place& t : tail) {
        if (!ok && a.spans.take(t.off, p.len_[(size_t) t.idx], a.limit())) p.assign((size_t) t.idx, rank, t.off);
        else p.lent[rank].push_back(t);
    }
    return ok || refuse(err, gpu + ": " + e);
}

bool DsTpExpertStore::reclaim(int rank, cudaStream_t stream, core::TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (rank < 0 || rank > 1 || !p.attached) return refuse(err, "a reclaim needs an attached store and rank 0 or 1");
    Arena& a = p.arena[rank];
    if (lent_bytes(rank) == 0 && p.lent[rank].empty()) return true;
    bool ok = false, grown = false;
    std::string e;
    p.on_rank(rank, worker, [&] { ok = cuda_ok(cudaStreamSynchronize(stream), "the work before the reclaim", e); });
    if (ok) ok = p.settle_fetch(rank, worker, e);
    if (ok) ok = p.settle_inflight(rank, worker, e);
    if (!ok) return refuse(err, "GPU " + std::to_string(p.dev[rank]) + ": " + e);
    p.on_rank(rank, worker, [&] {
        size_t f = 0, t = 0;
        if (!cuda_ok(core::gpu_mem_info(&f, &t), "free memory", e)) return;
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
        if (p.owner_[idx] != kDsOwnerCpu || p.inflight_flag[idx] || seen[idx]) continue;
        seen[idx] = 1;
        const uint64_t len = p.len_[idx];
        const bool fits = p.count[rank][l] + p.inflight_cnt[rank][l] + n_more[l] < p.cap[rank][l] &&
                          p.used[rank][l] + p.inflight_bytes[rank][l] + more[l] + len <= p.plan.budget[rank][l];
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
    if (ok && lent_bytes(rank) == 0) wait.clear();
    p.lent[rank].swap(wait);
    if (!ok || !grown) return refuse(err, "GPU " + std::to_string(p.dev[rank]) + ": " + e);
    if (const uint64_t out = lent_bytes(rank))
        log::warn(kTag, "tensor-mode experts: GPU %d still has %llu MiB of experts lent", p.dev[rank],
                  (unsigned long long) (out >> 20));
    return true;
}

uint64_t DsTpExpertStore::lent_bytes(int rank) const { return impl_->arena[rank & 1].full() - impl_->arena[rank & 1].mapped(); }

uint64_t DsTpExpertStore::lendable_bytes(int rank) const {
    const Impl& p = *impl_;
    const Arena& a = p.arena[rank & 1];
    uint64_t end = 0;
    for (size_t i = 0; p.sole_n > 0 && i < p.owner_.size(); ++i)
        if (p.owner_[i] == (rank & 1) && !p.home_[i].ptr) end = std::max(end, p.off_[i] + p.len_[i]);
    const uint64_t keep = end > 0 ? (end + kReadPast + a.seg() - 1) / a.seg() * a.seg() : 0;
    return a.mapped() > keep ? a.mapped() - keep : 0;
}
int64_t DsTpExpertStore::sole_count() const { return impl_->sole_n; }

bool DsTpExpertStore::run_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows,
                                     std::string& err) {
    if (!impl_->take_misses(layer, h_x, h_ids, T, h_rows, err)) return false;
    impl_->run_misses(layer);
    return true;
}

bool DsTpExpertStore::start_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows,
                                       std::string& err) {
    Impl& p = *impl_;
    if (!p.take_misses(layer, h_x, h_ids, T, h_rows, err)) return false;
    p.cpu_layer = layer;
    if (p.cpu_batch.miss.empty()) return true;
    const cpu::NativeFmt& f = p.next_jobs(layer);
    p.cpu_batch.running = p.pool->start_split_multi_native(f, p.cpu_batch.jobs.data(), (int) p.cpu_batch.jobs.size());
    return true;
}

void DsTpExpertStore::finish_cpu_misses(bool rest) {
    Impl& p = *impl_;
    if (p.cpu_batch.running) p.pool->finish_split_multi_native();
    p.cpu_batch.running = false;
    if (rest) p.run_misses(p.cpu_layer);
    p.cpu_batch.miss.clear();
}

void DsTpExpertStore::log_summary(const char* area) const {
    const Impl& p = *impl_;
    if (p.owner_.empty()) return;
    const double gib = 1073741824.0;
    for (int r = 0; r < 2; ++r) {
        uint64_t bytes = 0;
        for (const uint64_t b : p.used[r]) bytes += b;
        log::info(area, "tensor-mode experts: GPU %d holds %lld experts, %.2f of %.2f GiB", p.dev[r],
                  (long long) p.resident[r], (double) bytes / gib, (double) p.arena[r].mapped() / gib);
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
