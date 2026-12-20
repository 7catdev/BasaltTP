// src/models/mistral5/tp_experts.hpp - Dual-GPU TP=2 routed-expert store, disjoint VRAM caches, and Rank 0 CPU doorbell.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class TpWorker;

/// Dual-GPU TP=2 routed-expert store + CPU cold-tail doorbell.
///
/// Owns:
///  - A shared pinned host RAM tier holding all routed experts (46.22 GiB for Mistral 5, accessible by GPU 0, GPU 1,
///    and the shared CPU pool).
///  - Two segmented core::ExpertCache arenas (`cache_[0]` on dev0, `cache_[1]` on dev1, 128 MiB segments) holding
///    disjoint hot experts across both cards (snake hotness assignment for the 28 main MoE layers, and 256/256
///    disjoint 100% resident placement for the MTP layer when enabled). MTP slots sit at the tail of each arena so
///    prefill `lend()` reclaims unused MTP VRAM first before trimming main-layer depth slots.
///  - A single authoritative ownership table `owner_[l * n_expert + e]` in `{0=R0, 1=R1, 2=CPU}` that atomically
///    generates:
///      * `tab(0, l)`       : Rank 0 VRAM blob addresses (0 if on R1 or CPU) -> Rank 0 `moe_plan`
///      * `tab(1, l)`       : Rank 1 VRAM blob addresses (0 if on R0 or CPU) -> Rank 1 `moe_plan`
///      * `ring_tab(r, l)`  : non-zero if on R0 OR R1, 0 iff on CPU, mirrored on both cards -> Rank 0 `moe_ring` /
///                            `moe_merge`, and both ranks' `layer_has_cpu` (tp_moe_route_plan_ring_q8) from the same bits
///      * `own_mask(0, l)`  : uint8_t[NE], 1 if on R0 OR CPU, 0 if on R1 -> Rank 0 latent combine
///      * `own_mask(1, l)`  : uint8_t[NE], 1 if on R1, 0 otherwise -> Rank 1 latent combine
///      * host `on_gpu`     : exact match with `ring_tab_r0` -> Rank 0 CPU doorbell thread
///  - Dynamic LRU promotions across both cards (matching ExpertTier's kAdmitUses=2, kVictimHalfLife=256,
///    kAdmitMargin=2), with per-rank copy streams & events (`done_ev[1][l]` created & waited on dev1 via TpWorker).
///  - Symmetric segmented `lend` / `lend_all` / `reclaim` / `shrink` / `grow` for prefill, KV growth, and SLEEP/WAKE.
class TpExpertStore {
public:
    struct Config {
        int dev0 = 0;
        int dev1 = 1;
        int n_layers = 0;        ///< 28 (no MTP) or 29 (with MTP as last layer)
        int n_moe = 0;           ///< 28 main routed layers
        int n_expert = 512;
        int top_k = 10;
        int n_latent = 768;
        int n_ff_exp = 2048;
        float clamp = 0.0f;
        int window_rows = kRows;
        uint64_t slot_bytes = 0; ///< 256B-aligned blob size
        int fd = -1;
        std::string path;
        core::FileRange experts_range;
        std::vector<ExpertLayer> layers;
        std::string expert_profile;
        int profile_layers = 0;
        int profile_layer_lo = 0;
        std::vector<float> layer_weights;
        int pool_workers = 0;
        kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
        bool pool_affinity_given = false;
        int vram_reserve_mib = 512;
        int expert_cache = 0;
        int diag_tier_vram = -1;
        bool diag_tier_frozen = false;
        uint64_t need_r0 = 0;    ///< non-expert fixed bytes needed on dev0 beside weights
        uint64_t need_r1 = 0;    ///< non-expert fixed bytes needed on dev1 beside weights
    };

    TpExpertStore();
    ~TpExpertStore();
    TpExpertStore(const TpExpertStore&) = delete;
    TpExpertStore& operator=(const TpExpertStore&) = delete;

    /// Sizes RAM tier + per-GPU segmented caches and queues file reads into `reads` (one pass over pack).
    bool open(const Config& cfg, TpWorker& worker, core::LoadPlan& reads, std::string& err);

    /// Pins RAM spans, seeds initial disjoint hot experts into cache_[0] & cache_[1] in parallel, builds & uploads
    /// device tables, and starts the Rank 0 CPU doorbell thread.
    bool attach(TpWorker& worker, std::string& err);

    /// Device tables (valid after attach; updated by begin_window / prompt_begin).
    const unsigned long long* tab(int rank, int layer) const;
    const unsigned long long* ring_tab(int rank, int layer) const;   ///< the same bits on both cards (one upload)
    const unsigned long long* ring_tab_r0(int layer) const { return ring_tab(0, layer); }
    const uint8_t* own_mask(int rank, int layer) const;

    /// Prefill helpers: current residency & RAM blob views.
    const uint8_t* resident_dev(int rank, int l, int e) const;
    const uint8_t* host_blob(int l, int e) const;
    bool host_pinned(int l, int e) const;

    /// Decode window lifecycle:
    /// 1. Settles prior promotion copies on both GPUs, rebuilds & uploads tables to st0 (on dev0) & st1 (on dev1
    ///    via worker) if placement moved, and wakes the CPU doorbell thread.
    bool begin_window(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err);

    /// 2. Recorded inside Rank 0 window/graph BEFORE fork_ev on main stream: rings doorbell iff any expert is CPU-only.
    void ring_r0(int l, int rows, const float* x, const int32_t* ids, cudaStream_t st0);

    /// 2b. Recorded on Rank 0 side stream: copies choices to d_log for deferred LRU promotion.
    void log_ids_r0(int l, int rows, const int32_t* ids, cudaStream_t side0);

    /// 3. Recorded on Rank 0 or Rank 1 side stream right after moe_local: records done_ev[rank][l] off critical path.
    void mark_done(int rank, int l, cudaStream_t side);
    void mark_done_r1(int l, cudaStream_t st1) { mark_done(1, l, st1); }

    /// 3b. Doorbell device pointers for fused tp_latent_merge_allreduce_norm on Rank 0.
    struct DoorbellR0 {
        const float* host_rows = nullptr;
        MoeBell* bell = nullptr;
        const uint32_t* seq = nullptr;
    };
    DoorbellR0 doorbell_r0() const;

    /// 3c. Rank 0's hand-off for the fused dispatch (tp_moe_route_plan_ring_q8): moe_ring's mapped inputs and choices,
    /// the bell and its device sequence, and layer `l`'s row of the choice log (log_ids_r0's destination).
    struct RingR0 {
        float* x_m = nullptr;
        int32_t* ids_m = nullptr;
        MoeBell* bell = nullptr;
        uint32_t* seq = nullptr;
        int32_t* log = nullptr;
    };
    RingR0 ring_args_r0(int l) const;

    /// Legacy separate merge (retained for callers outside fused latent AR).
    void merge_r0(int l, int rows, const int32_t* ids, float* out, cudaStream_t st0,
                  const void* warm = nullptr, size_t warm_bytes = 0);

    /// 5. Called ONLY AFTER BOTH ranks' windows have been launched (`run_pair` joined):
    ///    Processes prior window's kept choices (LRU promote to R0 or R1) and issues H2D copies behind
    ///    done_ev[0][l] on dev0 and done_ev[1][l] on dev1 (via `worker`).
    void issue_copies(TpWorker& worker);

    /// 5b. Called right after `draft_begin_tp2` launches the MTP draft chain (while both GPUs execute layer 28):
    ///     rebuilds dirty main-layer (0..n_moe-1) host tables on CPU and uploads them on `copy_st[0/1]` behind
    ///     in-flight promotion copies, eliminating CPU & table-H2D stalls before the next verify window.
    bool prepare_behind_draft(TpWorker& worker, std::string& err);

    /// 6. Recorded at end of Rank 0 window (before sync): copies choice log D2H for next window's issue_copies.
    void end_window_r0(int rows, cudaStream_t st0);

    /// Marks kept rows of last window before settle so only accepted tokens update LRU recency.
    void settle_rows(int row0, int kept);

    /// Settles all in-flight copies on both GPUs, processes pending choices, and uploads tables to both streams.
    bool prompt_begin(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err);

    /// Segmented VRAM loan/reclaim across BOTH GPUs (used by PromptPath, Session::ensure, and set_low_memory).
    bool lend(uint64_t need_r0, uint64_t need_r1, TpWorker& worker);
    void lend_all(TpWorker& worker);
    bool reclaim(TpWorker& worker, std::string& err, bool restore = false);
    void shrink(TpWorker& worker);
    void grow(TpWorker& worker);

    /// Status / reporting / invariants.
    uint64_t generation() const;              ///< bumped on every placement change (promote/lend/reclaim)
    bool sparse_down() const;                 ///< true when RAM W_down is col-major permuted (#3406)
    size_t down_off() const;                  ///< byte offset of W_down inside an expert blob
    bool off_card() const;
    bool frozen() const;
    uint64_t free_floor() const;
    bool failed(std::string& err) const;
    int64_t gpu_slots(int rank = -1) const;   ///< -1: combined R0+R1; 0: R0; 1: R1
    uint64_t gpu_bytes(int rank = -1) const;
    uint64_t ram_bytes() const;
    int64_t hits() const;
    int64_t lookups() const;
    int64_t offloaded() const;
    std::string info_words(const char* kv_str) const;
    std::vector<model::ModelSession::CardExperts> experts_by_card() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
