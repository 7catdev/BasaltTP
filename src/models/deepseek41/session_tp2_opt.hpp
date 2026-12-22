// src/models/deepseek41/session_tp2_opt.hpp - what the TP=2 decode session (session_tp2.cpp) keeps outside its class: the
// session_tp2_state.cpp entry points, the per-rank layer graphs, and the lossy decode routing (--route-prior,
// --route-tail-skip, the confidence-skip experiment).
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/kernels/bf16_vhead.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/session_tp2.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

// State, KV, prefill, routing, attention, and sampling helpers in session_tp2_state.cpp.
size_t tp2_plan_buffer_bytes(bool has_v8);
size_t tp2_drawn_pack_bytes();
int tp2_kv_source(int il);
uint64_t tp2_fixed_bytes(const DsModel& m);
void tp2_fill_pos_table(const Geometry& g, int64_t pos, int T, int32_t* h_pos);
bool tp2_init_rank_streams(int rank, int dev, bool need_feat, cudaStream_t& stream, cudaStream_t& mix_st,
                           cudaStream_t& row_st, cudaStream_t& eng_st, cudaStream_t br[2], cudaEvent_t mix_ev[4],
                           cudaEvent_t row_ev[2], cudaEvent_t br_ev[6], cudaEvent_t rows_done_ev[2],
                           cudaEvent_t& eng_go, cudaEvent_t& feat_ev, std::string& err);
bool tp2_init_rope_and_iws(DsModel& m, int rank, int dev, int ctx, float* freq[2], RopeTable rope[2],
                           std::shared_ptr<void>& iws_hold, void*& iws, std::string& err);
bool tp2_run_attention(const DsModel& m, int rank, int il, int T, int ctx, CacheFormat fmt, int local_heads,
                       int local_groups, const int32_t* dpos, const float* normed, void* xq, void* xq2,
                       float* kvraw, float* qr, float* q, float* attn, float* oa, float* mws, void* iws, void* cws,
                       const std::vector<void*>& cws_l, const std::vector<uint8_t*>& ring,
                       const std::vector<uint8_t*>& comp_kv, const std::vector<uint8_t*>& comp_ik,
                       const std::vector<float*>& st_kv, const std::vector<float*>& st_sc,
                       const float* const freq[2], const RopeTable rope[2], int32_t* idx_ids, int32_t* idx_n,
                       int32_t* cand, int32_t* cand_n, float* attn_out_buf, cudaStream_t br[2], cudaEvent_t br_ev[6],
                       cudaStream_t st, std::string& err);
void tp2_engram_finish(DsModel& m, ngram::PleReader::Ticket& t);
void tp2_engram_issue(DsModel& m, const std::vector<int32_t>& hist, const int32_t* tokens, int n, int64_t pos,
                      int from, int slot, bool first, size_t efirst, std::vector<int32_t>& eids,
                      std::vector<uint32_t>& erows, std::vector<std::vector<uint8_t>>& eraw,
                      std::vector<std::array<ngram::PleReader::Ticket, 2>>& eread, const int32_t* prev_in);
bool tp2_engram_rows(DsModel& m, size_t k, int T, std::vector<std::vector<uint8_t>>& eraw,
                     std::vector<std::array<ngram::PleReader::Ticket, 2>>& eread, std::vector<float*>& erow_h,
                     std::string& err);
bool tp2_launch_shared_expert(const DsModel& m, int rank, int il, int T, bool split_shexp, int nf_local, int nf_full,
                              const float* normed, void* sh_q1, void* sh_q2, float* sh_g, float* sh_u, float* sh_h,
                              float* sh_out, cudaStream_t st, std::string& err);
bool tp2_dispatch_routed_local(const DsModel& m, int il, int T, const int32_t* layer_ids,
                               const DsTpExpertStore::LayerLookup& lk, const void* ex_xq, const void* ex_xf32,
                               void* ex_scr, void* ex_plan, float* ex_rows, cudaStream_t st, std::string& err);
bool tp2_ensure_positions_rank(DsModel& m, int rank, core::PooledKv& fixed, std::vector<core::PooledKv>& pk,
                               int64_t& backed_pos, bool& pool_short, int64_t positions, std::string& err);
void tp2_trim_to_rank(DsModel& m, int rank, core::PooledKv& fixed, std::vector<core::PooledKv>& pk,
                      int64_t& backed_pos, int64_t keep);
uint64_t tp2_kv_backing(const core::PooledKv& fixed, const std::vector<core::PooledKv>& pk);
size_t tp2_cells_bytes(const DsModel& m, const std::vector<core::PooledKv>& pk0, int64_t positions);
model::Result tp2_save_cells(DsModel& m, cudaStream_t st0, const std::vector<core::PooledKv>& pk0,
                             const std::vector<uint8_t*>& comp_kv0, const std::vector<uint8_t*>& comp_ik0,
                             int64_t positions, std::vector<core::ConversationKv>& kv);
model::Result tp2_restore_cells(DsModel& m, cudaStream_t st0, cudaStream_t st1,
                                const std::vector<core::PooledKv>* const pk[2],
                                const std::vector<uint8_t*>* const comp_kv[2],
                                const std::vector<uint8_t*>* const comp_ik[2],
                                const std::vector<core::ConversationKv>& kv);
size_t tp2_turn_bytes(const DsModel& m, const std::vector<uint8_t*>& ring0, const std::vector<float*>& st_kv0);
void tp2_turn_regions(const DsModel& m, const std::vector<uint8_t*>& ring, const std::vector<float*>& st_kv,
                      const std::vector<float*>& st_sc, std::vector<core::DeviceRegion>& out);
void tp2_reset_state_rank(DsModel& m, int rank, const core::PooledKv& fixed, const std::vector<float*>& st_kv,
                          const std::vector<float*>& st_sc);
void tp2_commit_window_rank(DsModel& m, int rank, int64_t win_pos0, int win_n, int64_t next_pos, const int32_t* dpos,
                            const std::vector<float*>& st_kv, const std::vector<float*>& st_sc,
                            const std::vector<uint8_t*>& comp_kv, const std::vector<uint8_t*>& comp_ik,
                            const std::vector<void*>& cws_l, const float* freq_comp, cudaStream_t st);
model::Result tp2_set_low_memory(DsModel& m, cudaStream_t st0, cudaStream_t st1, bool low, int64_t& slots);
model::Result tp2_set_vram_reserve(DsModel& m, cudaStream_t st0, cudaStream_t st1, int64_t mib, int64_t& slots);
bool tp2_prepare_draw(DsModel& m, const model::DecodeRequest& r, cudaStream_t st0, std::vector<void*>& allocs0,
                      const core::HeadDraws& draws, kernels::SamplerParams& sp, bool& has_sampling,
                      bool& draw_kernel, int& history_len, int32_t*& d_hist, void*& h_drawn_raw,
                      void*& d_drawn_raw, DsparkDraft& last_drawn, std::string& err);
model::Result tp2_resample_row(int dev0, cudaStream_t st0, core::HeadDraws& draws, const float* logits,
                               const int32_t* d_hist, int hist_len, const kernels::SamplerParams& sampling,
                               int row, const uint32_t* allow_mask, const float* bias, int32_t* am_dev,
                               int32_t* h_next, int32_t& token);
model::Result tp2_row_logprobs(int dev0, cudaStream_t st0, core::HeadDraws& draws, const float* logits,
                               const int32_t* d_hist, int hist_len, int n_vocab, float* lp_buf,
                               int row0, int n, const int32_t* picks, int top, float* out);
model::Result tp2_copy_logits(int dev0, cudaStream_t st0, const float* logits, int n_vocab, int row, float* out);
std::vector<model::ModelSession::CardExperts> tp2_experts_by_card(const DsModel& m);
double tp2_off_card_expert_share(const DsModel& m);
bool tp2_expert_map(const DsModel& m, core::ExpertMapTally& tally, int64_t& total, std::vector<uint8_t>& homes,
                    std::vector<uint32_t>& routed);
std::string tp2_info_words(const DsModel& m);
std::string tp2_kv_pool_line(const DsModel& m, const std::vector<model::ModelSession::CardKv>& kv_cards);
std::vector<model::ModelSession::CardKv> tp2_kv_unmapped_by_card(const DsModel& m);
model::Result tp2_prefill_chunk(DsModel& m, const model::PrefillRequest& r, const Tp2RankCtx ctx[2],
                                std::unique_ptr<Tp2Prefill>& prefill, std::vector<int32_t>& hist, int64_t& kv_valid,
                                int64_t whole_from, DsparkDrafter* drafter, int feat_first, float* dfeat_drafter,
                                int& tap_rows, int64_t& feat_pos0, int& feat_n, bool& staged,
                                const std::function<void(int64_t)>& sync_rewind,
                                const std::function<bool(int64_t, std::string&)>& flush_features,
                                const std::function<bool(int64_t, std::string&)>& ensure_all_positions,
                                const std::function<bool(const int32_t*, int, int64_t, const std::function<void(int)>&,
                                                         const std::function<bool()>&, std::string&)>& step_prompt);

/// One rank's captured layer segments, by window size: a layer's phase A (collapse to shared expert, the attention
/// all-reduce inside it) and its tail (the FFN all-reduce and the expansion). Everything a segment reads is at a fixed
/// address of the rank and every launch shape follows from (T, layer) alone: the positions, window bounds and visible
/// compressed rows are data in `dpos`. Used on the rank's own thread only; a rank whose graph is missing launches the same
/// kernels one by one, so the two ranks never have to agree on it.
class Tp2GraphCache {
public:
    enum Segment { kPhaseA = 0, kTail = 1, kSegments = 2 };
    /// Every window size drafting makes (the anchor and up to kDsparkBlock drafts); one size fewer would run eagerly.
    static constexpr size_t kMaxSizes = kDsparkBlock + 1;
    /// A size gives its place up only when it sat out this many segments (about 64 windows of 40 layers), so sizes that
    /// take turns past the cap run eagerly instead of being captured over and over.
    static constexpr uint64_t kColdUses = 64 * 40 * kSegments;

    void open(int n_layers) {
        n_layers_ = n_layers;
        const char* s = std::getenv("BASALT_TP2_GRAPHS");
        on_ = !(s && std::strcmp(s, "0") == 0);
    }
    /// The rank's streams are idle and its card is current.
    void clear() { sizes_.clear(); }
    void disable() { on_ = false; }

    /// The graph of (T, il, seg), captured from `body(err)` on `st` on first use; null: launch the segment eagerly. `body`
    /// only enqueues work, on `st` and on streams it forks from `st` and joins back.
    template <class F>
    const core::CapturedGraph* get(int T, int il, Segment seg, cudaStream_t st, F&& body) {
        if (!on_) return nullptr;
        Size* z = size_of(T);
        if (!z) return nullptr;
        core::CapturedGraph& g = z->graphs[(size_t) il * kSegments + (size_t) seg];
        if (g.valid()) return &g;
        std::string err;
        bool ok = capture(g, st, body, err);
        if (!ok && g.status() == cudaErrorMemoryAllocation && sizes_.size() > 1) {   // once more without the other sizes
            sizes_.erase(std::remove_if(sizes_.begin(), sizes_.end(), [&](const auto& p) { return p.get() != z; }), sizes_.end());
            err.clear();
            ok = capture(g, st, body, err);
        }
        if (ok) return &g;
        g = {};
        on_ = false;   // what is captured goes with the session; nothing launches it again
        log::warn("basalt deepseek41", "tp2: layer %d (%d rows) runs without CUDA graphs from here on: %s", il, T, err.c_str());
        return nullptr;
    }

private:
    struct Size {
        int T = 0;
        uint64_t used = 0;
        std::vector<core::CapturedGraph> graphs;   // [layer * kSegments + segment]
    };

    Size* size_of(int T) {
        ++tick_;
        for (auto& z : sizes_)
            if (z->T == T) return z->used = tick_, z.get();
        if (sizes_.size() >= kMaxSizes) {
            const auto old = std::min_element(sizes_.begin(), sizes_.end(), [](const auto& a, const auto& b) { return a->used < b->used; });
            if (tick_ - (*old)->used < kColdUses) return nullptr;
            sizes_.erase(old);
        }
        sizes_.push_back(std::make_unique<Size>());
        Size& z = *sizes_.back();
        z.T = T, z.used = tick_;
        z.graphs.resize((size_t) n_layers_ * kSegments);
        return &z;
    }

    template <class F>
    static bool capture(core::CapturedGraph& g, cudaStream_t st, F& body, std::string& err) {
        g = {};
        if (!g.begin(st, err)) return false;
        bool ok = false;
        std::string body_err;
        try {
            ok = body(body_err);
        } catch (const std::exception& e) {
            body_err = e.what();
        }
        if (const cudaError_t ce = cudaGetLastError(); ok && ce != cudaSuccess) ok = false, body_err = cudaGetErrorString(ce);
        std::string end_err;   // the capture ends either way, or its streams stay unusable
        const bool ended = g.end(st, end_err, core::CapturedGraph::Priority::Captured);
        (void) cudaGetLastError();
        if (ok && ended) return true;
        err = ok ? end_err : body_err;
        return false;
    }

    int n_layers_ = 0;
    bool on_ = false;
    uint64_t tick_ = 0;
    std::vector<std::unique_ptr<Size>> sizes_;
};

/// BASALT_TP2_LAYER_STATS=1: what the decode windows of the layer-by-layer path routed, a line a layer when the session ends.
/// The routing is not changed; rank 0's router weights are copied to the host beside its ids.
struct Tp2LayerStats {
    static constexpr int kRanks = 8;
    struct Layer {
        int64_t rows = 0, hits = 0, bus = 0, cpu = 0;
        double ratio[kRanks] = {};   ///< summed over the rows: the pick of each place by weight against the row's largest
        double weight = 0.0, missed = 0.0;   ///< the summed weights, and those of picks neither card held
    };
    bool on = false;
    std::vector<Layer> layers;

    void open(int n_layers) {
        const char* s = std::getenv("BASALT_TP2_LAYER_STATS");
        if (on = s && std::strcmp(s, "1") == 0; on) layers.assign((size_t) n_layers, {});
    }
    /// `ids` and `w` [T * K]: a window's picks (-1: dropped) and weights; the counts are of its distinct experts.
    void note(int il, int T, int K, const int32_t* ids, const float* w, const std::vector<uint8_t>& is_cpu, int64_t hits,
              int64_t bus, int64_t cpu) {
        Layer& l = layers[(size_t) il];
        l.rows += T, l.hits += hits, l.bus += bus, l.cpu += cpu;
        for (int t = 0; t < T; ++t) {
            const float top = *std::max_element(w + t * K, w + (t + 1) * K);
            for (int i = t * K; i < (t + 1) * K; ++i) {
                if (const int rank = kernels::route_weight_rank(w, i, K); rank < kRanks && top > 0.0f) l.ratio[rank] += (double) (w[i] / top);
                l.weight += (double) w[i];
                if (ids[i] >= 0 && (size_t) ids[i] < is_cpu.size() && is_cpu[(size_t) ids[i]]) l.missed += (double) w[i];
            }
        }
    }
    void report(int K) const {
        for (size_t il = 0; il < layers.size(); ++il) {
            const Layer& l = layers[il];
            const int64_t n = l.hits + l.bus + l.cpu;
            if (l.rows == 0 || n == 0) continue;
            std::string r;
            char b[32];
            for (int k = 0; k < std::min(K, kRanks); ++k) std::snprintf(b, sizeof b, " %.3f", l.ratio[k] / (double) l.rows), r += b;
            log::info("basalt deepseek41", "LAYER %zu: %lld rows, %lld experts: %.1f%% VRAM, %.1f%% bus, %.1f%% CPU; misses carry %.1f%% of the weight; weight / row's largest by place:%s",
                      il, (long long) l.rows, (long long) n, 100.0 * (double) l.hits / (double) n, 100.0 * (double) l.bus / (double) n,
                      100.0 * (double) l.cpu / (double) n, l.weight > 0.0 ? 100.0 * l.missed / l.weight : 0.0, r.c_str());
        }
    }
};

/// The opt-in routing changes of a decode window. Prompts, and a run with --diag-tier-frozen, route as the model does.
///   prior   both routers prefer the experts either card holds, from one table in the same bytes on both cards
///   tail    kernels::route_tail_skip's rule, applied on the host to the ids both ranks then share
///   conf    BASALT_CONF_SKIP=P (experiment): in a row that checks a draft the confidence head gives P or more, the picks from
///           place BASALT_CONF_SKIP_RANK (3) down are dropped when no card holds them and no other row needs them
struct Tp2RouteSkips {
    float prior = 0.0f, conf = 0.0f;
    int tail = 0, conf_rank = 3;
    bool live = false;                       ///< the running window is a decode window that may change its routing
    bool row_skip[kMaxT] = {};
    int32_t *h_held = nullptr, *d_held[2] = {};      ///< [n_layers * n_expert] 0: a card holds it, -1: none does
    float *h_w = nullptr, *d_w_host = nullptr;       ///< [T * k] mapped: rank 0's router weights (`tail` ranks by them)
    uint64_t held_epoch = ~0ull;             ///< the owner table's epoch in d_held
    unsigned long long counts[6] = {};       ///< core::route_report's
    unsigned long long conf_checked = 0, conf_dropped = 0;
    Tp2LayerStats stats;
    std::vector<int32_t> picks;              ///< `conf`: [layer][T * k] the ids before its drops, which the policy counts

    void open(const model::RouteFlags& f, bool frozen, int n_layers) {
        if (const char* s = std::getenv("BASALT_CONF_SKIP"); s && *s) conf = std::clamp((float) std::atof(s), 0.0f, 1.0f);
        if (const char* s = std::getenv("BASALT_CONF_SKIP_RANK"); s && *s) conf_rank = std::clamp(std::atoi(s), 0, 8);
        stats.open(n_layers);
        prior = std::max(f.prior, 0.0f), tail = std::max(f.tail_skip, 0);
        if (frozen && (prior > 0.0f || tail > 0 || conf > 0.0f)) {
            log::warn("basalt deepseek41", "tp2: a frozen expert tier routes losslessly: route-prior, route-tail-skip and conf skip are off");
            prior = conf = 0.0f, tail = 0;
        }
        if (conf > 0.0f) {
            log::info("basalt deepseek41", "conf skip experiment: thresh=%.2f rank>=%d", (double) conf, conf_rank);
            picks.assign((size_t) n_layers * (size_t) kWindowRowPtrs, -1);
        }
    }
    /// Whether rank 0 copies its router weights to `h_w` in this window.
    bool copies_weights(bool in_prompt) const { return (live && tail > 0) || (stats.on && !in_prompt); }
    bool any() const { return prior > 0.0f || tail > 0 || conf > 0.0f; }

    /// Starts a window of `T` rows at `pos`: which rows check a draft the confidence head trusts. d.conf[i] is the chance
    /// that d.token[i] is accepted. The window is the anchor and then the drafts (tokens[t] == d.token[t - 1]), and row t
    /// scores the position after tokens[t], so what it decides is d.token[t]: d.conf[t] is row t's. The last row checks no
    /// draft (its pick goes out unverified) and is never skipped, nor is a row past a token that is not the drafter's.
    void begin(bool decode, const int32_t* tokens, int T, int64_t pos, const DsparkDraft& d) {
        live = decode && any();
        std::fill(std::begin(row_skip), std::end(row_skip), false);
        if (!live || conf <= 0.0f || d.pos != pos || d.anchor != tokens[0]) return;
        for (int t = 0; t + 1 < T && t < d.n && d.token[t] == tokens[t + 1]; ++t) row_skip[t] = d.conf[t] >= conf;
    }

    /// Drops picks of layer il's window from `ids` [T * K] (-1) before anything is fetched, computed or summed for them.
    void apply(int il, int T, int K, int n_expert, int32_t* ids, const std::vector<uint8_t>& is_cpu) {
        if (!live) return;
        const int n = T * K;
        const auto miss = [&](int32_t e) { return e >= 0 && e < n_expert && is_cpu[(size_t) e] != 0; };
        if (tail > 0) {
            int32_t was[kWindowRowPtrs];
            uint8_t low[kWindowRowPtrs];
            for (int i = 0; i < n; ++i) was[i] = ids[i], low[i] = kernels::route_weight_rank(h_w, i, K) >= tail;
            for (int i = 0; i < n; ++i) {
                const bool m = miss(was[i]), drop = kernels::route_tail_drop(was, low, n, i, m);
                ++counts[0], counts[1] += m, counts[2] += drop;
                if (drop) ids[i] = -1;
            }
        }
        if (conf > 0.0f) {
            int32_t* was = picks.data() + (size_t) il * (size_t) kWindowRowPtrs;
            std::copy(ids, ids + n, was);
            for (int i = 0; i < n; ++i) {
                if (!miss(was[i]) || std::find(was, was + i, was[i]) != was + i) continue;   // each missed expert once
                bool drop = true;
                for (int j = i; drop && j < n; ++j) drop = was[j] != was[i] || (row_skip[j / K] && j % K >= conf_rank);
                ++conf_checked, conf_dropped += drop;
                for (int j = i; drop && j < n; ++j) if (was[j] == was[i]) ids[j] = -1;
            }
        }
    }
    /// The picks the promotion policy counts: an expert the confidence skip dropped is still wanted, as on one card.
    const int32_t* counted(int il, const int32_t* saved) const {
        return live && conf > 0.0f ? picks.data() + (size_t) il * (size_t) kWindowRowPtrs : saved;
    }
    /// Doorbell-thread variant of apply(): `ids_m` holds CPU-miss expert IDs (-1 for GPU hits and inactive slots)
    /// and `rw_host` holds all T*K router weights. Only CPU-owned misses are dropped (rank-consistent with Rank 1).
    /// Sets `dropped[i] = 1` for every slot cleared to -1 so the caller zeros `host_rows[i * width]`.
    void apply_doorbell(int T, int K, int n_expert, int32_t* ids_m, const float* rw_host, uint8_t* dropped) {
        const int n = T * K;
        std::fill_n(dropped, n, (uint8_t) 0);
        if (!live) return;
        const auto miss = [&](int32_t e) { return e >= 0 && e < n_expert; };
        if (tail > 0 && rw_host) {
            int32_t was[kWindowRowPtrs];
            uint8_t low[kWindowRowPtrs];
            for (int i = 0; i < n; ++i) was[i] = ids_m[i], low[i] = kernels::route_weight_rank(rw_host, i, K) >= tail;
            for (int i = 0; i < n; ++i) {
                const bool m = miss(was[i]), drop = kernels::route_tail_drop(was, low, n, i, m);
                ++counts[0], counts[1] += m, counts[2] += drop;
                if (drop) ids_m[i] = -1, dropped[i] = 1;
            }
        }
        if (conf > 0.0f) {
            int32_t was[kWindowRowPtrs];
            std::copy_n(ids_m, n, was);
            for (int i = 0; i < n; ++i) {
                if (!miss(was[i]) || std::find(was, was + i, was[i]) != was + i) continue;
                bool drop = true;
                for (int j = i; drop && j < n; ++j) drop = was[j] != was[i] || (row_skip[j / K] && j % K >= conf_rank);
                ++conf_checked, conf_dropped += drop;
                for (int j = i; drop && j < n; ++j) if (was[j] == was[i]) ids_m[j] = -1, dropped[j] = 1;
            }
        }
    }

    void report(int K) const {
        stats.report(K);
        for (const std::string& line : core::route_report(counts, tail, prior))
            log::info("basalt deepseek41", "TIER final: %s", line.c_str());
        if (conf > 0.0f && conf_checked > 0)
            log::info("basalt deepseek41", "conf skip experiment: thresh=%.2f rank>=%d dropped %llu / %llu missed experts (%.1f%%)",
                      (double) conf, conf_rank, conf_dropped, conf_checked, 100.0 * (double) conf_dropped / (double) conf_checked);
    }
};

/// Runs DSpark's striped TP=2 head across both cards using the shared bf16_vhead shard proxies and `tp_dspark` sync pair.
/// Uses dedicated `loc[0..1]` buffers so `ensure_full_logits()` on the main head's `local_logits` is never overwritten.
inline bool tp2_run_dspark_striped_head(DsModel& m, int d0, int dev0, int dev1, cudaStream_t st1,
                                        void* xq1, float* loc0, float* loc1, float* r1_dev0, float* r1_dev1,
                                        cudaEvent_t xq_ev, const int32_t* zero_keep_d1, const void* xq, int nc,
                                        float* out, void* st, std::string& err) {
    const Geometry& g = m.geo();
    const int n = g.n_embd, hv = g.n_vocab / kTpRanks, V = g.n_vocab, d1 = 1 - d0;
    if (nc < 1 || nc > kDsparkBlock) {
        err = "deepseek41/tp2: striped DSpark head column count out of range: " + std::to_string(nc);
        return false;
    }
    const bool p2p = m.tp_dspark(0).link == kernels::TpLink::P2P;
    const bool vh = m.tp_vhead_type() == 30 && m.tp_vhead_proxy(0) && m.tp_vhead_proxy(1) &&
                    kernels::bf16_vhead_supported(n, hv, nc);
    float* const loc[2] = {loc0, loc1};
    const auto run_shard = [&](int r, const void* xq_r, float* dst, cudaStream_t cs) {
        const DevTensor* hd = m.tp_global(r, "output.weight");
        if (!hd || !hd->ptr) return false;
        if (vh) {
            kernels::bf16_vhead_score(m.tp_vhead_proxy(r), xq_r, dst, n, hv, nc, m.tp_vhead_ws(r), cs);
            kernels::tp_allmax_f32(kernels::bf16_vhead_cutoffs(m.tp_vhead_ws(r)), nc, m.tp_dspark(r), cs);
            kernels::bf16_vhead_rescore(hd->ptr, xq_r, dst, n, hv, nc, m.tp_vhead_ws(r), cs);
        } else {
            kernels::native_mmvq(hd->type, hd->ptr, xq_r, dst, n, hv, nc, cs);
        }
        return true;
    };
    const cudaStream_t d0_st = (cudaStream_t) st;
    if (cudaEventRecord(xq_ev, d0_st) != cudaSuccess) {
        err = "deepseek41/tp2: dspark xq event record failed";
        return false;
    }
    bool ok[2] = {true, true};
    auto fn_d0 = [&] {
        const cudaError_t ce0 = cudaGetLastError();
        (void) ce0;
        if (!run_shard(d0, xq, loc[d0], d0_st)) { ok[d0] = false; return; }
        cudaMemcpy2DAsync(out + (d0 == 1 ? 128 : 0), 1024, loc[d0], 512, 512, (size_t) nc * (size_t) (hv / 128),
                          cudaMemcpyDeviceToDevice, d0_st);
        kernels::tp_wait_logits(m.tp_dspark(d0), d0_st);
        if (!p2p)
            cudaMemcpy2DAsync(out + (d1 == 1 ? 128 : 0), 1024, r1_dev0, 512, 512, (size_t) nc * (size_t) (hv / 128),
                              cudaMemcpyDeviceToDevice, d0_st);
        if (cudaGetLastError() != cudaSuccess) ok[d0] = false;
    };
    auto fn_d1 = [&] {
        if (cudaStreamWaitEvent(st1, xq_ev, 0) != cudaSuccess ||
            cudaMemcpyAsync(xq1, xq, kernels::native_q8_1_bytes(n, nc), cudaMemcpyDefault, st1) != cudaSuccess) {
            (void) cudaGetLastError();
            ok[d1] = false;
            return;
        }
        if (!run_shard(d1, xq1, loc[d1], st1)) { ok[d1] = false; return; }
        kernels::tp_head_push(loc[d1], p2p ? out : r1_dev1, zero_keep_d1, nc, hv, hv, p2p ? V : hv, m.tp_dspark(d1),
                              st1, true);
        if (cudaGetLastError() != cudaSuccess) ok[d1] = false;
    };
    m.tp_worker().run_pair(
        [&] { const core::OnDevice g0(dev0); if (d0 == 0) fn_d0(); else fn_d1(); },
        [&] { (void) dev1; if (d0 == 0) fn_d1(); else fn_d0(); });
    if (!ok[0] || !ok[1]) {
        err = "deepseek41/tp2: striped DSpark head failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
