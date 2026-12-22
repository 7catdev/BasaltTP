// src/models/deepseek41/tp_experts_impl.hpp - the state of the TP=2 routed-expert store and how it opens its RAM tier and
// the cards' arenas, promotes experts and runs the CPU path. Included by tp_experts.cpp alone.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/tp_config.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/tp_experts.hpp"
#include "models/deepseek41/tp_experts_bus.hpp"
#include "models/deepseek41/tp_experts_cpu.hpp"
#include "models/deepseek41/tp_experts_home.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace cpu = kernels::cpu;

using namespace ds_tp_detail;

struct DsTpExpertStore::Impl {
    DsTpExpertConfig cfg;
    int NL = 0, NE = 0;
    int dev[2] = {0, 1};
    bool attached = false;
    std::vector<int32_t> rank;
    // the RAM tier: one span a layer, its experts in the pack's order
    std::vector<core::RamAllocation> ram;
    std::vector<core::RamPin> pins;
    std::vector<uint8_t> pinned;           // [l]
    uint64_t ram_total = 0;                // the tier's bytes
    uint64_t pack_ram = 0;                 // what every expert would take
    uint64_t ram_room = 0;                 // the most the tier may take
    std::vector<uint64_t> blob_;           // [idx] an expert's bytes
    std::vector<Home> home_;               // [idx] its place in RAM, none for a sole copy
    SolePlan sole;                         // the start's sole copies; `place` is spent by attach
    int64_t sole_n = 0;                    // the sole copies now
    uint64_t sole_bytes = 0;
    // re-homing (BASALT_TP2_REHOME): both experts stay on their cards, so no owner changes
    bool rehome_on = false;
    RehomeCfg rehome_cfg;
    std::vector<uint8_t> moved;            // [idx] its RAM copy was given away or came back before
    int64_t stat_moved_again = 0, stat_sole_looks = 0;   // such moves of a `moved` expert; lookups of sole copies
    uint64_t line[2] = {0, 0};             // a donor ends below its card's loan line, as every sole copy does
    std::vector<uint64_t> sole_len;        // [l] the sole copies' arena bytes
    HomePool pool_homes;
    std::vector<Rescue> landing[2];        // the rescues in card r's running copy batch
    bool rescue_bad[2] = {false, false};   // their copies were refused
    int64_t stat_donated = 0, stat_rescued = 0, stat_rescue_failed = 0;
    // the placement
    Arena arena[2];
    SeedPlan plan;                         // its places are spent by attach, its budgets stay
    std::vector<int64_t> cap[2];           // [l] the most experts of the layer on the card
    std::vector<int64_t> count[2];         // [l] how many are published there
    std::vector<uint64_t> used[2];         // [l] and their arena bytes
    std::vector<uint8_t> owner_;           // [idx] DsExpertOwner
    std::vector<uint64_t> off_, len_;      // [idx] the offset on the owner's card, the 256-aligned size
    int64_t resident[2] = {0, 0};
    uint64_t epoch = 0;                    // counts changes of owner_
    std::vector<Place> lent[2];            // what a lend took off the card, for the reclaim
    // the policy
    AdmitCfg admit;
    std::vector<uint32_t> weight;          // [idx] what one lookup scores
    std::vector<uint16_t> looks;
    std::vector<uint64_t> stamp;
    std::vector<uint8_t> queued;           // [idx] already in `cands`
    std::vector<int32_t> cands;
    std::vector<uint64_t> tokens, fresh;   // [l] rows seen, and those since the last promotions
    std::vector<int32_t> last_rows;        // [l] batch size T of most recent window (no admit margin for T <= 3)
    uint64_t tick = 0, pass0 = 0;          // stamps after pass0: used since the last promotions
    std::vector<int32_t> uniq;
    // async promotion streams, events, and inflight tracking (owner_ stays kDsOwnerCpu until done_ev signals)
    cudaStream_t copy_st[2] = {};
    cudaEvent_t use_ev[2] = {}, done_ev[2] = {};
    bool copy_busy[2] = {false, false};
    std::vector<InflightEntry> inflight[2];
    std::vector<uint8_t> inflight_flag;    // [idx] 1 while an H2D promotion copy is in-flight
    std::vector<int64_t> inflight_cnt[2];  // [l] reserved expert count in-flight on card r
    std::vector<uint64_t> inflight_bytes[2];   // [l] reserved arena bytes in-flight on card r
    // dual-card lossless PCIe DMA-on-miss
    BusCfg bus_cfg;
    bool bus_on = false;
    float bus_cap = 0.0f;
    float bus_share = 0.0f;
    double bus_share_sum = 0.0;
    uint32_t bus_obs = 0;
    uint32_t bus_probe_tick = 0;
    cudaStream_t fetch_st[2] = {};
    uint8_t* bank[2][2] = {};
    uint64_t bank_bytes[2] = {0, 0};
    cudaEvent_t fetch_done[2][2] = {};
    cudaEvent_t bank_free[2][2] = {};
    bool bank_armed[2][2] = {{false, false}, {false, false}};
    std::vector<FetchCand> fetch_cands;
    std::vector<int32_t> fetch_pos;        // [e] index into fetch_cands, else -1
    // unique-expert telemetry
    int64_t stat_hits = 0, stat_bus = 0, stat_cpu = 0, stat_promoted = 0;
    // the CPU path
    std::unique_ptr<cpu::ExpertPool> pool;
    std::vector<cpu::NativeFmt> fmt;       // [idx]
    size_t act_stride = 0;
    CpuMissBatch cpu_batch;
    int cpu_layer = 0;                     // start_cpu_misses' layer

    // The worker may be gone by now and has nothing of the store's running (every job was joined), so the second card's
    // objects are freed from this thread.
    ~Impl() {
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(dev[r]);
            if (fetch_st[r]) cudaStreamSynchronize(fetch_st[r]), cudaStreamDestroy(fetch_st[r]);
            if (copy_st[r]) cudaStreamSynchronize(copy_st[r]), cudaStreamDestroy(copy_st[r]);
            for (cudaEvent_t e : {use_ev[r], done_ev[r], fetch_done[r][0], fetch_done[r][1], bank_free[r][0], bank_free[r][1]})
                if (e) cudaEventDestroy(e);
            for (int b = 0; b < 2; ++b)
                if (bank[r][b]) cudaFree(bank[r][b]), bank[r][b] = nullptr;
            bank_armed[r][0] = bank_armed[r][1] = false;
            inflight[r].clear();
            copy_busy[r] = false;
            arena[r].close();
        }
        pool.reset();
        for (size_t l = 0; l < pins.size() && l < ram.size(); ++l) core::unpin_ram(ram[l].data(), pins[l]);
    }

    int64_t score(size_t idx) const { return score_of(looks[idx], weight[idx]); }
    size_t at(int l, int e) const { return (size_t) l * (size_t) NE + (size_t) e; }
    bool inside(int l, int e) const { return l >= 0 && l < NL && e >= 0 && e < NE && !owner_.empty(); }
    const uint8_t* host(size_t idx) const { return home_[idx].ptr; }
    uint64_t blob(size_t idx) const { return blob_[idx]; }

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

    /// Names card `r` the owner of an expert whose span at `off` is claimed and holds its bytes.
    void assign(size_t idx, int r, uint64_t off) {
        const size_t l = idx / (size_t) NE;
        owner_[idx] = (uint8_t) r;
        off_[idx] = off;
        ++count[r][l], ++resident[r], ++epoch;
        used[r][l] += len_[idx];
    }
    void evict(size_t idx) {
        const int r = owner_[idx];
        if (r == kDsOwnerCpu) return;
        const size_t l = idx / (size_t) NE;
        owner_[idx] = kDsOwnerCpu;
        --count[r][l], --resident[r], ++epoch;
        used[r][l] -= len_[idx];
        arena[r].spans.free(off_[idx], len_[idx]);
    }
    /// Whether layer `l` may hold `len` more bytes on card `r` once `gone` bytes of `n_gone` of its experts left.
    bool within(int r, size_t l, uint64_t len, uint64_t gone = 0, int n_gone = 0) const {
        return count[r][l] + inflight_cnt[r][l] - n_gone < cap[r][l] &&
               used[r][l] + inflight_bytes[r][l] - gone + len <= plan.budget[r][l];
    }

    /// Publishes or reverts all in-flight promotions on card `r` after `done_ev[r]` or `copy_st[r]` settled.
    void clear_inflight(int r, bool publish) {
        for (const InflightEntry& e : inflight[r]) {
            const size_t idx = (size_t) e.idx, l = idx / (size_t) NE;
            inflight_flag[idx] = 0;
            --inflight_cnt[r][l], inflight_bytes[r][l] -= e.len;
            if (publish) assign(idx, r, e.off), ++stat_promoted;
            else arena[r].spans.free(e.off, e.len);
        }
        inflight[r].clear();
        copy_busy[r] = false;
        clear_landing(r, publish);
    }
    /// The end of card `r`'s rescues: the experts have their homes, or the homes are free again and the experts stay alone.
    void clear_landing(int r, bool landed) {
        for (const Rescue& x : landing[r]) {
            const size_t idx = (size_t) x.idx;
            inflight_flag[idx] = 0;
            if (landed) home_[idx] = x.to, count_sole(idx, -1), ++stat_rescued, count_move(idx);
            else pool_homes.put(x.to);
        }
        if (!landed && !landing[r].empty() && ++stat_rescue_failed == kRescueFailures) {
            rehome_on = false;
            log::warn(kTag, "tensor-mode experts: re-homing is off after %d failed copies to RAM", kRescueFailures);
        }
        landing[r].clear();
    }
    void count_move(size_t idx) {
        if (moved.empty()) moved.assign(owner_.size(), 0);
        stat_moved_again += moved[idx], moved[idx] = 1;
    }
    void count_sole(size_t idx, int by) {
        sole_n += by;
        sole_bytes += by > 0 ? blob_[idx] : 0 - blob_[idx];
        sole_len[idx / (size_t) NE] += by > 0 ? len_[idx] : 0 - len_[idx];
    }
    void publish_inflight(int r) { clear_inflight(r, true); }
    void revert_inflight(int r) { clear_inflight(r, false); }

    /// Queues the RAM copies of `places` onto card `r`'s copy stream (the card current, on its thread).
    bool queue_copies(int r, const std::vector<Place>& places, std::string& err) {
        std::vector<void*> dst;
        std::vector<const void*> src;
        std::vector<size_t> n;
        for (const Place& p : places) {
            const size_t idx = (size_t) p.idx;
            if (pinned[idx / (size_t) NE])
                dst.push_back(arena[r].ptr(p.off)), src.push_back(host(idx)), n.push_back((size_t) blob(idx));
            else if (!cuda_ok(cudaMemcpyAsync(arena[r].ptr(p.off), host(idx), (size_t) blob(idx),
                                              cudaMemcpyHostToDevice, copy_st[r]), "expert copy", err))
                return false;
        }
        return queue_raw_copies_impl(copy_st[r], dst, src, n, err);
    }
    /// queue_copies and the wait for them: every byte is on the card when it returns true. The stream is idle either way.
    bool fill(int r, const std::vector<Place>& places, std::string& err) {
        const bool queued_all = queue_copies(r, places, err);
        return cuda_ok(cudaStreamSynchronize(copy_st[r]), "expert copies", err) && queued_all;
    }

    // ---- open -------------------------------------------------------------------------------------------------------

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
                                           std::to_string(el.blob_size(e)) + " bytes, its types need " +
                                           std::to_string(f.bytes));
                act_stride = std::max(act_stride, f.act_bytes);
            }
        act_stride = (act_stride + 63) / 64 * 64;
        return true;
    }

    /// The RAM every expert would take and the room there is; `why` says what is short when the room is smaller.
    bool size_ram(const core::LoadPlan& reads, std::string& why, std::string& err) {
        pack_ram = 0;
        for (int l = 0; l < NL; ++l) {
            const ExpertLayer& el = cfg.layers[(size_t) l];
            uint64_t span = 0;
            for (int e = 0; e < NE; ++e) span = std::max(span, el.blob_offset(e) - el.offset + el.blob_size(e));
            if (el.offset > cfg.experts_range.bytes || span > cfg.experts_range.bytes - el.offset)
                return refuse(err, "layer " + std::to_string(l) + " runs past the experts section");
            if (span != el.total_bytes(NE)) return refuse(err, "layer " + std::to_string(l) + "'s experts are not packed end to end");
            pack_ram += core::ram_padded(span);
        }
        const uint64_t free = platform::pinnable_memory(), keep = platform::ram_reserve();
        ram_room = ds41_tp_ram_room(cfg.resident_budget, free, reads.planned_ram_bytes, keep);
        (void) ds41_tp_ram_fits(pack_ram, cfg.resident_budget, free, reads.planned_ram_bytes, keep, why);
        return true;
    }

    /// Picks the experts that live on a card alone, once the arenas say what is where.
    bool choose_homes(const core::LoadPlan& reads, std::string& err) {
        std::string why;
        if (!size_ram(reads, why, err)) return false;   // the RAM as it is now: the arenas took some
        SoleInput in;
        in.n_layers = NL, in.n_expert = NE, in.bytes = &blob_, in.len = &len_, in.places = &plan.places;
        for (int r = 0; r < 2; ++r) in.arena[r] = arena[r].full(), in.seg[r] = arena[r].seg();
        in.room = ram_room, in.loans = cfg.loans;
        sole = choose_sole(in);
        if (sole.short_of > 0) return refuse(err, sole_refusal(why, sole, pack_ram, ram_room));
        if (sole.n == 0) return true;
        sole_len.assign((size_t) NL, 0);
        for (size_t i = 0; i < sole.place.size(); ++i)
            if (sole.place[i] >= 0) count_sole(i, 1);
        for (int r = 0; r < 2; ++r) line[r] = loan_line(in.arena[r], in.seg[r], sole.loan);
        log::info(kTag, "tensor-mode experts: %s", sole_text(sole, pack_ram, ram_room).c_str());
        if (sole.loan < cfg.loans.front())
            log::warn(kTag, "tensor-mode experts: prompts can borrow %s a card, not %s: long prompts may read in smaller chunks",
                      gib_text(sole.loan).c_str(), gib_text(cfg.loans.front()).c_str());
        return true;
    }

    /// Allocates the RAM tier and queues the experts' reads: neighbours with a home as one read into RAM, a sole copy straight
    /// into its place on its card (the arenas are mapped by then).
    bool open_ram(core::LoadPlan& reads, std::string& err) {
        const auto on_card = [&](size_t idx) { return !sole.place.empty() && sole.place[idx] >= 0; };
        std::vector<uint64_t> span((size_t) NL, 0);
        for (size_t i = 0; i < blob_.size(); ++i)
            if (!on_card(i)) span[i / (size_t) NE] += blob_[i];
        ram_total = 0;
        for (const uint64_t s : span) ram_total += core::ram_padded(s);
        const bool huge = !core::pin_reaches_cma(ram_total);
        const int file = cfg.fd >= 0 ? reads.file_fd(cfg.fd) : reads.file(cfg.experts_range.path);
        ram.resize((size_t) NL);
        home_.assign(blob_.size(), {});
        uint64_t committed = 0;
        for (size_t l = 0; l < (size_t) NL; ++l) {
            if (!ram[l].allocate(span[l], true, huge, /*all_devices=*/true))
                return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(ram_total >> 20) + " MiB)");
            if (ram[l].allocation_pinned()) committed += ram[l].capacity();
            uint8_t* at = ram[l].data();
            core::LoadItem run;
            const auto flush = [&] {
                if (run.bytes > 0) reads.add(run);
                run = {};
            };
            for (int e = 0; e < NE; ++e) {
                const size_t idx = l * (size_t) NE + (size_t) e;
                core::LoadItem it;
                it.file = file;
                it.off = cfg.experts_range.offset + cfg.layers[l].blob_offset(e);
                it.bytes = blob_[idx];
                if (on_card(idx)) {
                    const Place& p = plan.places[(size_t) sole.place[idx]];
                    it.dev = arena[p.rank].ptr(p.off);
                    it.device = dev[p.rank];
                    flush();
                    reads.add(it);
                    continue;
                }
                home_[idx] = {at, blob_[idx]};
                it.host = at;
                at += blob_[idx];
                if (run.bytes > 0) run.bytes += it.bytes;
                else run = it;
            }
            flush();
        }
        reads.planned_ram_bytes += ram_total - std::min(ram_total, committed);   // the OS already counts what is committed
        return true;
    }

    /// Allocates double-buffered PCIe fetch scratch banks BEFORE open_arenas() queries free VRAM so arenas never OOM.
    bool open_bus_banks(core::TpWorker& worker, std::string& err) {
        bus_cfg = parse_bus_env();
        bus_on = !cfg.diag_tier_frozen && bus_cfg.enabled && bus_cfg.cap > 0.0f && bus_cfg.mib > 0;
        bus_cap = bus_on ? bus_cfg.cap : 0.0f;
        bus_share = bus_on ? std::min(core::policy::kBusShareInit, bus_cap) : 0.0f;
        if (!bus_on) return true;
        const uint64_t per_bank = (uint64_t) bus_cfg.mib << 20;
        bool ok[2] = {true, true};
        std::string e[2];
        on_both(worker, [&](int r) {
            for (int b = 0; b < 2 && ok[r]; ++b) {
                void* p = nullptr;
                ok[r] = cuda_ok(cudaMalloc(&p, (size_t) per_bank), "bus fetch bank", e[r]);
                if (ok[r]) bank[r][b] = static_cast<uint8_t*>(p);
            }
            if (ok[r]) bank_bytes[r] = per_bank;
        });
        for (int r = 0; r < 2; ++r)
            if (!ok[r]) return refuse(err, "GPU " + std::to_string(dev[r]) + ": " + e[r]);
        log::info(kTag, "tensor-mode experts: PCIe bus fetch enabled (2 x %d MiB/card, global cap %.0f%%)",
                  bus_cfg.mib, 100.0 * (double) bus_cap);
        return true;
    }

    /// Reads each card's room, plans the hot experts into it and maps the arenas.
    bool open_arenas(core::TpWorker& worker, std::string& err) {
        SeedInput in;
        in.n_layers = NL, in.n_expert = NE, in.len = &len_, in.rank = &rank;
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        const uint64_t side = floor_bytes() + core::pin_mapping_bytes(pack_ram);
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
            if (!ok)
                return refuse(err, "GPU " + std::to_string(dev[r]) + " gives no free memory or no virtual memory management");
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
            if (const int64_t n = plan.n[0] + plan.n[1]; n < cfg.expert_cache)
                return err = core::exact_slots_refusal(cfg.expert_cache, n, "", room[0] + room[1],
                                                       cfg.vram_reserve_mib), false;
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
        for (int r = 0; r < 2; ++r) {
            cap[r] = in.counts[r];
            const uint64_t bytes = seed_arena_bytes(in, plan, r, seg[r]);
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

    // ---- async promotions -------------------------------------------------------------------------------------------

    /// Polls done_ev[r] for any card with an in-flight promotion batch; publishes on completion, reverts on error.
    void poll_ready(core::TpWorker& worker) {
        if (!copy_busy[0] && !copy_busy[1]) return;
        cudaError_t q[2] = {cudaSuccess, cudaSuccess};
        auto check_r = [&](int r) {
            if (!copy_busy[r]) return;
            q[r] = cudaEventQuery(done_ev[r]);
            if (q[r] != cudaSuccess && q[r] != cudaErrorNotReady) {
                (void) cudaGetLastError();
                (void) cudaStreamSynchronize(copy_st[r]);
            }
        };
        if (copy_busy[0] && copy_busy[1]) on_both(worker, check_r);
        else on_rank(copy_busy[0] ? 0 : 1, worker, [&] { check_r(copy_busy[0] ? 0 : 1); });
        for (int r = 0; r < 2; ++r) {
            if (!copy_busy[r]) continue;
            if (q[r] == cudaSuccess) {
                publish_inflight(r);
            } else if (q[r] != cudaErrorNotReady) {
                revert_inflight(r);
                log::error(kTag, "tensor-mode experts: GPU %d async promotion event: %s", dev[r], cudaGetErrorString(q[r]));
            }
        }
    }

    bool settle_inflight(int r, core::TpWorker& worker, std::string& err) {
        if (!copy_busy[r]) return true;
        bool ok = false;
        std::string e;
        on_rank(r, worker, [&] { ok = cuda_ok(cudaStreamSynchronize(copy_st[r]), "the copies before settle", e); });
        if (ok) publish_inflight(r);
        else revert_inflight(r), err = e;
        return ok;
    }

    bool settle_fetch(int r, core::TpWorker& worker, std::string& err) {
        if (!fetch_st[r]) return true;
        bool ok = false;
        std::string e;
        on_rank(r, worker, [&] { ok = cuda_ok(cudaStreamSynchronize(fetch_st[r]), "the bus fetches before settle", e); });
        bank_armed[r][0] = bank_armed[r][1] = false;
        if (!ok) err = e;
        return ok;
    }

    /// Claims a span for candidate `idx`: free room on the card its layer has more left on, else the coldest expert of the
    /// layer on either card not used since the last promotions (without the admit margin for T <= 3). A sole copy never leaves.
    bool claim(size_t idx, const size_t room[2], Place& out) {
        const size_t l = idx / (size_t) NE;
        const uint64_t len = len_[idx];
        const auto left = [&](int r) {
            const uint64_t cur = used[r][l] + inflight_bytes[r][l];
            return plan.budget[r][l] > cur ? plan.budget[r][l] - cur : 0;
        };
        const int first = left(0) != left(1) ? left(1) > left(0) : snake((int) l, (int) (idx % (size_t) NE));
        for (const int r : {first, 1 - first}) {
            if (room[r] == 0 || !within(r, l, len)) continue;
            const uint64_t off = arena[r].spans.alloc(len, arena[r].limit());
            if (off != kNone) return out = {(int32_t) idx, r, off}, true;
        }
        const int64_t bar = score(idx) - (last_rows[l] <= 3 ? 0 : (int64_t) admit.margin * kScoreOne);
        size_t victim = kNone;
        int64_t least = 0;   // the victim's score
        for (size_t x = l * (size_t) NE; x < (l + 1) * (size_t) NE; ++x) {
            const int r = owner_[x];
            if (r == kDsOwnerCpu || !home_[x].ptr || room[r] == 0 || stamp[x] > pass0) continue;
            const int64_t sx = score(x);
            if (sx > bar || (victim != kNone && (sx != least ? sx > least : stamp[x] >= stamp[victim]))) continue;
            if (!within(r, l, len, len_[x], 1) || arena[r].spans.merged_span(off_[x], len_[x], arena[r].limit()) < len)
                continue;
            victim = x, least = sx;
        }
        if (victim == kNone) return false;
        const int r = owner_[victim];
        evict(victim);   // withdrawn immediately; copy_st[r] waits on use_ev[r] before overwriting victim's span
        const uint64_t off = arena[r].spans.alloc(len, arena[r].limit());
        if (off == kNone) return false;
        return out = {(int32_t) idx, r, off}, true;
    }

    /// Queues card `r`'s rescues behind its promotions. Weights never change, so the card reads them all the while.
    bool queue_rescues(int r, std::string& err) {
        for (const Rescue& x : landing[r])
            if (!cuda_ok(cudaMemcpyAsync(x.to.ptr, arena[r].ptr(off_[(size_t) x.idx]), (size_t) blob((size_t) x.idx),
                                         cudaMemcpyDeviceToHost, copy_st[r]), "expert copy to RAM", err))
                return false;
        return true;
    }

    /// Moves RAM copies from hot experts to cold sole copies, so that the ones promotions replace can leave. A home given up
    /// here is used in a later pass, once no bus fetch can read it (HomePool). Leaves the rescues to copy in `landing`.
    void rehome(core::TpWorker& worker) {
        if (pool_homes.parked() > 0) {
            uint32_t done[2] = {0, 0};
            const auto ask = [&](int r) {
                for (int b = 0; b < 2; ++b) {
                    const cudaError_t q = fetch_done[r][b] ? cudaEventQuery(fetch_done[r][b]) : cudaSuccess;
                    if (q == cudaSuccess) done[r] |= 1u << (2 * r + b);
                    else if (q != cudaErrorNotReady) (void) cudaGetLastError();
                }
            };
            if (bus_on) on_both(worker, ask);
            else ask(0), ask(1);   // no fetches, no events
            pool_homes.next_pass(done[0] | done[1]);
        }
        std::vector<RehomeCand> cold, hot;
        bool any = false;   // nothing to weigh by after reset_usage
        for (size_t i = 0; i < owner_.size(); ++i) {
            const int r = owner_[i];
            if (r == kDsOwnerCpu || inflight_flag[i]) continue;
            const int64_t s = score(i);
            any = any || s > 0;
            if (!home_[i].ptr) cold.push_back({(int32_t) i, r, s, stamp[i], blob_[i]});
            else if (s >= (int64_t) rehome_cfg.margin * kScoreOne && off_[i] + len_[i] <= line[r])
                hot.push_back({(int32_t) i, r, s, stamp[i], home_[i].cap});
        }
        if (!any) return;
        rehome_order(cold, 2 * kHomesOut + 2 * kRescuesPerCard, false);
        rehome_order(hot, (size_t) rehome_cfg.hot, true);
        pick_rescues(cold, pool_homes, copy_busy, landing);
        for (const std::vector<Rescue>& l : landing)
            for (const Rescue& x : l) inflight_flag[(size_t) x.idx] = 1;
        const size_t out = pool_homes.free() + pool_homes.parked();
        const auto may = [&](int32_t idx) {
            const size_t l = (size_t) idx / (size_t) NE;
            if ((sole_len[l] + len_[(size_t) idx]) * kSoleOf > (used[0][l] + used[1][l]) * kSolePart) return false;
            count_sole((size_t) idx, 1);
            return true;
        };
        for (const int32_t d : pick_donors(cold, hot, out, kHomesOut - std::min(out, kHomesOut), may, rehome_cfg.margin)) {
            pool_homes.park(home_[(size_t) d]);
            home_[(size_t) d] = {};
            ++stat_donated, count_move((size_t) d);
        }
    }

    /// Card `r`'s promotions and rescues behind the work already on `st` — main stream `st` NEVER waits on `done_ev[r]`.
    bool issue(int r, cudaStream_t st, const std::vector<Place>& places, std::string& err) {
        bool ok = cuda_ok(cudaEventRecord(use_ev[r], st), "use event", err) &&
                  cuda_ok(cudaStreamWaitEvent(copy_st[r], use_ev[r], 0), "copy wait", err) && queue_copies(r, places, err);
        if (ok && !queue_rescues(r, err)) {   // the promotions stand; nothing writes the homes the caller takes back
            rescue_bad[r] = true;
            (void) cudaStreamSynchronize(copy_st[r]);
        }
        ok = ok && cuda_ok(cudaEventRecord(done_ev[r], copy_st[r]), "copy event", err);
        if (ok) (void) cudaStreamQuery(copy_st[r]);
        else (void) cudaStreamSynchronize(copy_st[r]);   // nothing writes the spans the caller takes back
        return ok;
    }

    /// Claims places for the queued candidates, the best first, into `go`.
    void claim_places(std::vector<Place> go[2]) {
        std::vector<int32_t> todo;
        todo.swap(cands);
        for (const int32_t c : todo) queued[(size_t) c] = 0;
        const uint64_t rows = *std::max_element(fresh.begin(), fresh.end());
        std::fill(fresh.begin(), fresh.end(), 0);
        const size_t most = (size_t) std::min<uint64_t>((uint64_t) kClaimsPerRow * std::max<uint64_t>(rows, 1), kPromoteCap);
        std::stable_sort(todo.begin(), todo.end(),
                         [&](int32_t a, int32_t b) { return score((size_t) a) > score((size_t) b); });
        const bool any_busy = copy_busy[0] || copy_busy[1];
        for (size_t ti = 0; ti < todo.size(); ++ti) {
            const int32_t c = todo[ti];
            const size_t idx = (size_t) c;
            const size_t l = idx / (size_t) NE;
            if (owner_[idx] != kDsOwnerCpu || inflight_flag[idx] || !pinned[l]) continue;
            const size_t room[2] = {copy_busy[0] ? 0 : most / 2 - go[0].size(),
                                    copy_busy[1] ? 0 : most / 2 - go[1].size()};
            if (room[0] + room[1] == 0) {
                for (size_t k = ti; k < todo.size(); ++k) {
                    const int32_t rem = todo[k];
                    if (owner_[(size_t) rem] == kDsOwnerCpu && !inflight_flag[(size_t) rem] && !queued[(size_t) rem])
                        queued[(size_t) rem] = 1, cands.push_back(rem);
                }
                break;
            }
            Place p;
            if (!claim(idx, room, p)) {
                if (any_busy && !queued[idx]) queued[idx] = 1, cands.push_back(c);
                continue;
            }
            const uint64_t len = len_[idx];
            inflight_flag[idx] = 1;
            ++inflight_cnt[p.rank][l];
            inflight_bytes[p.rank][l] += len;
            inflight[p.rank].push_back({p.idx, p.off, len});
            go[p.rank].push_back(p);
        }
        pass0 = tick;
    }

    int promote(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker) {
        poll_ready(worker);
        if (copy_busy[0] && copy_busy[1]) return 0;
        std::vector<Place> go[2];
        if (!cands.empty()) claim_places(go);
        if (rehome_on) rehome(worker);
        bool run[2];
        for (int r = 0; r < 2; ++r) run[r] = !copy_busy[r] && (!go[r].empty() || !landing[r].empty());
        if (!run[0] && !run[1]) return 0;
        bool ok[2] = {true, true};
        std::string e[2];
        const cudaStream_t st[2] = {st0, st1};
        on_both(worker, [&](int r) { if (run[r]) ok[r] = issue(r, st[r], go[r], e[r]); });
        int n = 0;
        for (int r = 0; r < 2; ++r) {
            if (!run[r]) continue;
            if (ok[r] && rescue_bad[r]) {
                log::error(kTag, "tensor-mode experts: GPU %d rescues: %s", dev[r], e[r].c_str());
                clear_landing(r, false);
            }
            rescue_bad[r] = false;
            if (ok[r]) {
                copy_busy[r] = !go[r].empty() || !landing[r].empty();
                n += (int) go[r].size();
                continue;
            }
            revert_inflight(r);
            log::error(kTag, "tensor-mode experts: GPU %d promotions: %s", dev[r], e[r].c_str());
        }
        return n;
    }

    // ---- the CPU path -----------------------------------------------------------------------------------------------

    bool take_misses(int l, const float* x, const int32_t* ids, int T, float* out, std::string& err) {
        if (cpu_batch.running) return refuse(err, "a layer's CPU experts are still running");
        if (owner_.empty() || l < 0 || l >= NL || T < 0 || T > std::numeric_limits<int32_t>::max() / cfg.top_k)
            return refuse(err, "no CPU experts for layer " + std::to_string(l) + " with " + std::to_string(T) + " rows");
        std::string why;
        return cpu_batch.take(owner_.data() + at(l, 0), x, ids, T, out, why) || refuse(err, "layer " + std::to_string(l) + ": " + why);
    }
    const cpu::NativeFmt& next_jobs(int l) {
        return cpu_batch.next(fmt.data() + at(l, 0), [&](int e) { return host(at(l, e)); });
    }
    void run_misses(int l) {
        while (!cpu_batch.miss.empty()) {
            const cpu::NativeFmt& f = next_jobs(l);
            pool->run_split_multi_native(f, cpu_batch.jobs.data(), (int) cpu_batch.jobs.size(), /*decode=*/true);
        }
    }
};

}  // namespace basalt::models::deepseek41
