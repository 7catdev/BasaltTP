// src/models/deepseek41/tp_experts.hpp - Dual-GPU TP=2 owner-split routed-expert store for DeepSeek-V4.1.
//
// Disjoint experts reside on dev0 (owner=0) or dev1 (owner=1); remaining experts sit in the shared pinned RAM tier
// (owner=2) and run once on the host CPU pool. RAM also keeps a copy of the cards' experts, except the sole copies that make
// up for RAM too small for every expert (tp_experts_home.hpp). Supports v8 per-expert variable blob sizes and mixed EXL3/STQ types.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/tp2_host_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// Ownership encoding shared across host planning and GPU dispatch.
enum DsExpertOwner : uint8_t {
    kDsOwnerR0 = 0,
    kDsOwnerR1 = 1,
    kDsOwnerCpu = 2,
};

struct DsTpExpertConfig {
    int dev0 = 0;
    int dev1 = 1;
    int n_layers = 40;
    int n_expert = 384;
    int top_k = 6;
    int n_embd = 5120;
    int n_ff_exp = 2304;
    int fd = -1;
    std::string path;
    core::FileRange experts_range;
    std::vector<ExpertLayer> layers;
    std::string expert_profile;
    int pool_workers = 0;
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    int vram_reserve_mib = 512;
    int expert_cache = 0;
    int diag_tier_vram = -1;
    bool diag_tier_frozen = false;
    uint64_t need_r0 = 0;   // non-expert fixed bytes needed on dev0 beside weights
    uint64_t need_r1 = 0;   // non-expert fixed bytes needed on dev1 beside weights
    std::vector<float> clamp_exp;   // per-layer SwiGLU limit (empty falls back to open_pack(path))
    uint64_t resident_budget = 0;   // --resident-budget-gib cap (0 = unlimited)
    // what each card should still be able to lend beside its sole copies, the preferred size first (prompts borrow up to
    // tp2_lend_bytes(), 2 GiB by default); lend() itself refuses to reach a sole copy
    std::vector<uint64_t> loans = tp2_loan_sizes();
};

class DsTpExpertStore {
public:
    DsTpExpertStore();
    ~DsTpExpertStore();
    DsTpExpertStore(const DsTpExpertStore&) = delete;
    DsTpExpertStore& operator=(const DsTpExpertStore&) = delete;

    /// Sizes pinned RAM tier and per-GPU expert slot arenas, queueing one-pass pack reads into `reads`.
    bool open(const DsTpExpertConfig& cfg, core::TpWorker& worker, core::LoadPlan& reads, std::string& err);

    /// Pins RAM spans and seeds disjoint hot experts onto dev0 and dev1 in parallel (interleaved across layers).
    bool attach(core::TpWorker& worker, std::string& err);

    /// Current residency queries (thread-safe read-only after open/attach/settle).
    uint8_t owner(int layer, int expert) const;
    const uint8_t* resident_dev(int rank, int layer, int expert) const;
    /// The expert's RAM copy; null for a sole copy, which a card owns.
    const uint8_t* host_blob(int layer, int expert) const;
    bool host_pinned(int layer, int expert) const;
    int64_t resident_count(int rank) const;
    /// A count that moves with every change of an owner, and the table a residency-biased router reads
    /// (kernels::ResidentTabs): [n_layers * n_expert], 0 where either card holds the expert, else -1.
    uint64_t owner_epoch() const;
    void held_table(int32_t* out) const;
    int64_t total_slots(int rank) const;
    int64_t total_bytes(int rank) const;
    bool is_frozen() const;

    /// Per-layer ownership & address snapshot for one rank's routed-expert dispatch.
    /// `dev_ptr[e]` is non-null iff owner(l,e) == rank; CPU-owned experts are read via `host_blob(layer, e)`.
    struct LayerLookup {
        int layer = 0;
        int rank = 0;
        std::vector<const uint8_t*> dev_ptr;   // length n_expert
        std::vector<uint8_t> is_local;         // length n_expert (1 iff owner == rank)
        std::vector<uint8_t> is_cpu;           // length n_expert (1 iff owner == kDsOwnerCpu)
    };
    void snapshot_layer(int rank, int layer, LayerLookup& out) const;

    /// One CPU-owned miss scheduled for lossless PCIe DMA into a card's scratch bank.
    struct FetchItem {
        int32_t idx = 0;       // layer * n_expert + expert
        int32_t expert = 0;
        uint8_t* dst = nullptr;
        uint64_t bytes = 0;    // raw blob bytes copied from pinned host RAM
        uint64_t aligned = 0;  // 256-aligned bytes reserved inside scratch bank
    };

    /// Reusable per-layer fetch plan across both ranks (zero heap allocs after warmup).
    struct FetchPlan {
        int layer = 0;
        int bank_slot = 0;
        std::vector<FetchItem> items[2];
        std::vector<uint8_t> fetched_on[2];   // length n_expert
        void clear(int n_expert) {
            items[0].clear();
            items[1].clear();
            for (int r = 0; r < 2; ++r) {
                if ((int) fetched_on[r].size() != n_expert) fetched_on[r].assign((size_t) n_expert, 0);
                else std::fill(fetched_on[r].begin(), fetched_on[r].end(), (uint8_t) 0);
            }
        }
        int count(int r) const { return (int) items[r].size(); }
        bool any() const { return !items[0].empty() || !items[1].empty(); }
        bool on_rank(int r, int e) const {
            return r >= 0 && r < 2 && e >= 0 && (size_t) e < fetched_on[r].size() && fetched_on[r][(size_t) e] != 0;
        }
        bool fetched_any(int e) const { return on_rank(0, e) || on_rank(1, e); }
    };

    /// Record routed expert picks for LRU promotion (no-op when diag_tier_frozen).
    void record_picks(int layer, const int32_t* ids, int n_ids);

    /// Clear look counts, stamps, and queued promotion candidates when a new conversation starts (pos == 0).
    void reset_usage();

    /// Poll completed async promotions and issue new non-blocking promotions (never waits on main stream).
    /// Returns number of promotions issued.
    int promote_pending(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker);

    /// Dual-card lossless PCIe DMA-on-miss controls (disabled when BASALT_TP2_BUS=0 or diag_tier_frozen).
    bool bus_enabled() const;
    int plan_fetch(int layer, const int32_t* ids, int T, FetchPlan& out);
    bool issue_fetch(int rank, const FetchPlan& fp, int bank_slot, std::string& err);
    bool await_fetch(int rank, int bank_slot, cudaStream_t st, std::string& err);
    bool release_fetch(int rank, int bank_slot, cudaStream_t st, std::string& err);
    int query_fetch_busy(int rank, int bank_slot) const;   // 1 busy, 0 ready, -1 unavailable/error
    void update_bus_share(bool bus_busy);
    void sync_async_ops(core::TpWorker& worker);

    /// Unique-expert decode telemetry and `TIER final:` summary (matches split & dstread.py).
    void note_layer_stats(int64_t hits, int64_t bus, int64_t cpu);
    void log_tier_final() const;

    /// Segmented lend / reclaim for prefill or elastic KV growth (mirrors Mistral-5 TpExpertStore semantics).
    bool lend(int rank, uint64_t bytes, cudaStream_t stream, core::TpWorker& worker, std::string& err);
    bool reclaim(int rank, cudaStream_t stream, core::TpWorker& worker, std::string& err);
    uint64_t lent_bytes(int rank) const;
    /// The most bytes lend() gives now: what the arena has mapped above its last sole copy.
    uint64_t lendable_bytes(int rank) const;
    /// The experts that live on a card alone.
    int64_t sole_count() const;

    /// CPU pool runner for misses (owner == kDsOwnerCpu) executed once on host by Rank 0 coordinator.
    /// Computes rows for `ids[0..T*top_k)` (skipping local/peer hits and -1) into `h_rows[T*top_k][n_embd]`.
    bool run_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows, std::string& err);

    /// run_cpu_misses in two halves, on one thread: start hands the first batch to the pool's workers and returns; finish joins
    /// them and, with `rest`, runs the pairs that batch could not hold. `h_x`, `h_ids` and `h_rows` stay untouched and no owner
    /// changes in between. A start that returned false needs no finish, and a finish without a start does nothing.
    bool start_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows, std::string& err);
    void finish_cpu_misses(bool rest);

    /// Per-layer counts & bytes summary for startup/shutdown logging.
    void log_summary(const char* area) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// A layer's CPU misses, started; joined on every way out, so nothing writes the rows or holds the pool after it.
struct DsTpCpuShare {
    DsTpExpertStore* store = nullptr;
    DsTpCpuShare() = default;
    DsTpCpuShare(const DsTpCpuShare&) = delete;
    DsTpCpuShare& operator=(const DsTpCpuShare&) = delete;
    ~DsTpCpuShare() { if (store) store->finish_cpu_misses(false); }
    bool start(DsTpExpertStore* s, int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows, std::string& err) {
        store = s;   // before the start: an exception inside it joins too
        return s->start_cpu_misses(layer, h_x, h_ids, T, h_rows, err);
    }
    void finish() {
        if (store) store->finish_cpu_misses(true);
        store = nullptr;
    }
};

}  // namespace basalt::models::deepseek41
