// src/models/deepseek41/tp_experts.hpp - Dual-GPU TP=2 owner-split routed-expert store for DeepSeek-V4.1.
//
// Disjoint experts reside on dev0 (owner=0) or dev1 (owner=1); remaining experts sit in the shared pinned RAM tier
// (owner=2) and run once on the host CPU pool. Supports v8 per-expert variable blob sizes and mixed EXL3/STQ types.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/deepseek41/pack.hpp"

#include <cuda_runtime.h>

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
    const uint8_t* host_blob(int layer, int expert) const;
    bool host_pinned(int layer, int expert) const;
    int64_t resident_count(int rank) const;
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

    /// Record routed expert picks for LRU promotion (no-op when diag_tier_frozen).
    void record_picks(int layer, const int32_t* ids, int n_ids);

    /// Run dynamic LRU promotions across both cards (called only when both ranks' streams are settled or behind events).
    /// Returns number of promotions issued.
    int promote_pending(cudaStream_t st0, cudaStream_t st1, core::TpWorker& worker);

    /// Segmented lend / reclaim for prefill or elastic KV growth (mirrors Mistral-5 TpExpertStore semantics).
    bool lend(int rank, uint64_t bytes, cudaStream_t stream, core::TpWorker& worker, std::string& err);
    bool reclaim(int rank, cudaStream_t stream, core::TpWorker& worker, std::string& err);
    uint64_t lent_bytes(int rank) const;

    /// CPU pool runner for misses (owner == kDsOwnerCpu) executed once on host by Rank 0 coordinator.
    /// Computes rows for `ids[0..T*top_k)` (skipping local/peer hits and -1) into `h_rows[T*top_k][n_embd]`.
    bool run_cpu_misses(int layer, const float* h_x, const int32_t* h_ids, int T, float* h_rows, std::string& err);

    /// Per-layer counts & bytes summary for startup/shutdown logging.
    void log_summary(const char* area) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::deepseek41
