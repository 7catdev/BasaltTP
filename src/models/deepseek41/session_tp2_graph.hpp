// src/models/deepseek41/session_tp2_graph.hpp - Wave 3 fused AR/HC/Norm helpers (Mode 1) and full-window
// persistent-doorbell CUDA graph engine (Mode 2) for DeepSeek-V4.1 TP=2 decode sessions (session_tp2.cpp).
#pragma once

#include "basalt/core/expert_map.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/tp_fused.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/session_tp2_opt.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

/// Env switch for Mode 1 fused 640-thread AR/HC(/Norm) kernels (default ON; BASALT_TP2_FUSED=0 disables).
inline bool tp2_fused_enabled() {
    const char* s = std::getenv("BASALT_TP2_FUSED");
    return !(s && (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0));
}

/// Env switch for Mode 2 full-window persistent-doorbell CUDA graphs (default OFF until GPU-verified).
inline bool tp2_full_graph_enabled() {
    const char* s = std::getenv("BASALT_TP2_FULL_GRAPH");
    return s && (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "on") == 0);
}

/// Env switch for TP=2 wire format inside fused AR kernels (BASALT_TP2_WIRE=f32|bf16, default f32).
inline Ds41WireFormat tp2_wire_format() {
    const char* s = std::getenv("BASALT_TP2_WIRE");
    if (!s || !*s || std::strcmp(s, "f32") == 0 || std::strcmp(s, "fp32") == 0) return Ds41WireFormat::F32;
    if (std::strcmp(s, "bf16") == 0) return Ds41WireFormat::BF16;
    log::warn("basalt deepseek41", "tp2: unknown BASALT_TP2_WIRE='%s', using f32", s);
    return Ds41WireFormat::F32;
}

/// Shared Engram dense_f32 + engram_apply launcher used by both Mode 1 and Mode 2.
inline bool tp2_run_engram_stage(const DsModel& m, int r, int il, int T, int width,
                                 const std::vector<size_t>& eng_here, const std::vector<float*>& erow_d,
                                 const std::vector<void*>& eq8, const std::vector<float*>& ekv, float* x,
                                 cudaStream_t st, std::string& err) {
    for (size_t k : eng_here) {
        const DevTensor *kvw = m.tp_tensor(r, il, "engram_kv.weight"), *gw = m.tp_tensor(r, il, "engram_gate.weight");
        if (!kvw || !gw) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks Engram tensors"; return false; }
        dense_f32(*kvw, erow_d[k], eq8[k], ekv[k], m.pack().engram.hash.n_cols() * 256, 5 * width, T, st);
        engram_apply(ekv[k], (const float*) gw->ptr, nullptr, T, EngramArgs{width, 1e-20f}, x, st);
    }
    return true;
}

/// Mode 1 helper for Phase A: wait for `mix_ev`, then fuse attn AR + hc_post(-> x2) (or run eager fallback).
inline bool tp2_phase_a_ar_hc(bool fuse, Ds41WireFormat wire, int T, int n, float* attn_out, const float* x,
                              const float* coef_a, float* x2, const kernels::TpSync& sync, cudaEvent_t mix_ev,
                              cudaStream_t st, std::string& err) {
    if (!fuse) kernels::tp_allreduce_f32(attn_out, attn_out, T * n, sync, st);
    if (cudaStreamWaitEvent(st, mix_ev, 0) != cudaSuccess) { err = "deepseek41/tp2: mix join failed"; return false; }
    const kernels::PdlScope no_pdl(false);
    if (!fuse) { hc_post(attn_out, x, coef_a, kHcCoef, T, n, x2, st); return true; }
    try {
        Ds41TpArHcOnlyArgs a{};
        a.in_local = attn_out; a.x = x; a.coef_post = coef_a; a.x_out = x2; a.T = T; a.wire = wire;
        ds41_tp_ar_hc_only(a, sync, st);
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

/// Mode 1 helper for Phase B tail: fuse FFN AR + hc_post(-> x) (+ next-layer attn hc_pre_rms_norm when eligible).
inline bool tp2_phase_b_tail(bool fuse_ar, bool fuse_norm, Ds41WireFormat wire, int T, int n, float* ffn_sum,
                             const float* x2, const float* coef_f, float* x, const float* next_norm_w, float rms_eps,
                             float* cur, float* normed, const kernels::TpSync& sync, cudaStream_t st, std::string& err) {
    const kernels::PdlScope no_pdl(false);
    if (!fuse_ar) {
        kernels::tp_allreduce_f32(ffn_sum, ffn_sum, T * n, sync, st);
        hc_post(ffn_sum, x2, coef_f, kHcCoef, T, n, x, st);
        return true;
    }
    try {
        if (fuse_norm) {
            Ds41TpArHcNormQ8Args a{};
            a.in_local = ffn_sum; a.x = x2; a.coef_post = coef_f; a.x_out = x; a.coef_pre = coef_f;
            a.norm_w = next_norm_w; a.rms_eps = rms_eps; a.cur = cur; a.out_norm = normed; a.T = T; a.wire = wire;
            ds41_tp_ar_hc_norm_q8(a, sync, st);
        } else {
            Ds41TpArHcOnlyArgs a{};
            a.in_local = ffn_sum; a.x = x2; a.coef_post = coef_f; a.x_out = x; a.T = T; a.wire = wire;
            ds41_tp_ar_hc_only(a, sync, st);
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

/// Non-owning per-rank device pointers/streams/events viewed by Tp2FullGraph (owned by RankState in session_tp2.cpp).
struct Tp2GraphRank {
    int rank = 0;
    int dev = 0;
    cudaStream_t stream = nullptr, mix_st = nullptr, br[2] = {};
    cudaEvent_t mix_ev[4] = {}, br_ev[6] = {}, feat_ev = nullptr;
    const int32_t* dpos = nullptr;
    int32_t *rids = nullptr, *idx_ids = nullptr, *idx_n = nullptr, *cand = nullptr, *cand_n = nullptr;
    float *freq[2] = {}, *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr;
    float *sh_out = nullptr, *coef_a = nullptr, *coef_f[2] = {}, *hc_ws = nullptr;
    float *rlogits = nullptr, *rw = nullptr, *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr;
    float *oa = nullptr, *mws = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr, *ex_rows = nullptr;
    float* dfeat = nullptr;
    void *iws = nullptr, *xq = nullptr, *xq2 = nullptr, *cws = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr;
    void* ex_scr = nullptr;
    const std::vector<void*>* cws_l = nullptr;
    const std::vector<uint8_t*>* ring = nullptr;
    const std::vector<uint8_t*>* comp_kv = nullptr;
    const std::vector<uint8_t*>* comp_ik = nullptr;
    const std::vector<float*>* st_kv = nullptr;
    const std::vector<float*>* st_sc = nullptr;
    const std::vector<float*>* erow_d = nullptr;
    const std::vector<float*>* ekv = nullptr;
    const std::vector<void*>* eq8 = nullptr;
    RopeTable rope[2]{};
};

/// Mode 2: full-window persistent-doorbell CUDA graph engine for PAIR1 v8 TP=2 decode without bus fetch.
/// Splits segments only at Engram layers and the first DSpark feature-tap layer; runs a single host doorbell thread
/// that sleeps between windows and polls `bell->ring` during active windows to serve CPU-owned misses rank-consistently.
class Tp2FullGraph {
public:
    enum class RunStatus { Ok, Fallback, Failed };

    static constexpr size_t kMaxSizes = kDsparkBlock + 1;
    static constexpr uint64_t kColdUses = 64;

    Tp2FullGraph(DsModel& m, DsTpExpertStore* ex, Tp2RouteSkips* route, Ds41WireFormat wire, int ctx, CacheFormat fmt,
                 int local_heads, int local_groups, bool split_shexp, int nf_local, int nf_full,
                 DsparkDrafter* drafter, int drafter_card, int feat_first, int feat_last, float* h_x_host,
                 float* d_x_host, float* h_host_rows, float* d_host_rows)
        : m_(m),
          g_(m.geo()),
          ex_(ex),
          route_(route),
          wire_(wire),
          ctx_(ctx),
          fmt_(fmt),
          local_heads_(local_heads),
          local_groups_(local_groups),
          split_shexp_(split_shexp),
          nf_local_(nf_local),
          nf_full_(nf_full),
          drafter_(drafter),
          drafter_card_(drafter_card),
          feat_first_(feat_first),
          feat_last_(feat_last),
          h_x_host_(h_x_host),
          d_x_host_(d_x_host),
          h_host_rows_(h_host_rows),
          d_host_rows_(d_host_rows),
          nl_(g_.n_layers),
          ne_(g_.n_expert),
          k_(g_.n_used),
          width_(g_.n_embd) {}

    ~Tp2FullGraph() { shutdown(); }
    Tp2FullGraph(const Tp2FullGraph&) = delete;
    Tp2FullGraph& operator=(const Tp2FullGraph&) = delete;

    bool init(const Tp2GraphRank& r0, const Tp2GraphRank& r1, bool has_v8, bool has_gguf, std::string& err) {
        rv_[0] = r0;
        rv_[1] = r1;
        if (!ex_ || !has_v8 || has_gguf || ex_->bus_enabled() || width_ != kDs41TpWidth || (width_ % 128) != 0 ||
            (g_.n_ff_exp % 128) != 0 || nl_ < 1 || nl_ > 255 || ne_ < 1 || ne_ > kDs41TpMaxExperts || k_ < 1 ||
            k_ > kDs41TpMaxK || kDs41TpMaxT * k_ > kDs41TpMaxPairs) {
            enabled_ = false;
            return true;
        }
        // exl3_expert_desc_pair1() aborts on non-PAIR1 experts, so verify every expert across all layers up front.
        const size_t total = (size_t) nl_ * (size_t) ne_;
        std::vector<kernels::Exl3ExpertDesc> descs(total);
        for (int il = 0; il < nl_; ++il) {
            const ExpertLayer& el = m_.pack().experts[(size_t) il];
            for (int e = 0; e < ne_; ++e) {
                const int gt = el.gu_type_of(e), dt = el.d_type_of(e);
                if (!kernels::cpu::stq_pair_supported(gt) || !kernels::cpu::stq_pair_supported(dt) ||
                    !kernels::exl3_expert_supported(gt, dt, width_, g_.n_ff_exp)) {
                    enabled_ = false;
                    return true;
                }
                descs[(size_t) il * (size_t) ne_ + (size_t) e] =
                    kernels::exl3_expert_desc_pair1(gt, dt, width_, g_.n_ff_exp);
            }
        }
        if (!alloc_host_staging(total, err) || !alloc_rank_dev(0, total, descs, err)) return false;
        bool ok1 = false;
        std::string e1;
        m_.tp_worker().run([&] { ok1 = alloc_rank_dev(1, total, descs, e1); });
        if (!ok1) {
            err = e1;
            return false;
        }
        build_segments();
        dropped_.assign((size_t) kDs41TpMaxPairs, 0);
        bell_thread_ = std::thread([this] { doorbell_loop(); });
        enabled_ = true;
        log::info("basalt deepseek41", "tp2 full-window graph enabled: %zu segments, wire=%s", segs_.size(),
                  wire_ == Ds41WireFormat::BF16 ? "bf16" : "f32");
        return true;
    }

    bool eligible(bool in_prompt, int T) const {
        return enabled_ && !in_prompt && T >= 1 && T <= kDs41TpMaxT && T * k_ <= kDs41TpMaxPairs &&
               !ex_->bus_enabled();
    }

    void abort_and_wait() {
        if (!bell_thread_.joinable()) return;
        if (h_bell_) std::atomic_ref<uint32_t>(h_bell_->abort).store(1u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&] { return !in_flight_.load(std::memory_order_acquire); });
    }

    void reset_after_recover() {
        clear_graphs();
        if (h_bell_) {
            std::atomic_ref<uint32_t>(h_bell_->ring).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(h_bell_->ticket).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(h_bell_->done).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(h_bell_->abort).store(0u, std::memory_order_release);
        }
        if (d_seq_) {
            const core::OnDevice d(rv_[0].dev);
            (void) cudaMemset(d_seq_, 0, sizeof(uint32_t));
        }
        bell_failed_.store(false, std::memory_order_release);
        synced_epoch_ = ~0ull;
    }

    void clear_graphs() { sizes_.clear(); }

    void shutdown() {
        if (bell_thread_.joinable()) {
            if (h_bell_) std::atomic_ref<uint32_t>(h_bell_->abort).store(1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
                active_.store(false, std::memory_order_release);
            }
            cv_.notify_all();
            bell_thread_.join();
        }
        sizes_.clear();
        auto free_r = [&](int r) {
            for (void* p : dev_allocs_[r])
                if (p) cudaFree(p);
            dev_allocs_[r].clear();
            if (r == 0 && log_ev_) {
                cudaEventDestroy(log_ev_);
                log_ev_ = nullptr;
            }
        };
        if (m_.tp_worker().active()) {
            m_.tp_worker().run_pair([&] { const core::OnDevice d(rv_[0].dev); free_r(0); }, [&] { free_r(1); });
        } else {
            for (int r = 0; r < kTpRanks; ++r) {
                const core::OnDevice d(rv_[r].dev);
                free_r(r);
            }
        }
        const core::OnDevice d0(rv_[0].dev);
        for (void* p : {(void*) h_tab_[0], (void*) h_tab_[1], (void*) h_mask_[0], (void*) h_mask_[1],
                        (void*) h_ring_tab_, (void*) h_bell_, (void*) h_ids_m_, (void*) h_log_})
            if (p) cudaFreeHost(p);
        h_tab_[0] = h_tab_[1] = h_ring_tab_ = nullptr;
        h_mask_[0] = h_mask_[1] = nullptr;
        h_bell_ = nullptr;
        h_ids_m_ = h_log_ = nullptr;
        d_bell_ = nullptr;
        d_ids_m_ = d_log_ = nullptr;
        d_seq_ = d_ring_mask_ = nullptr;
        enabled_ = false;
    }

    RunStatus run_layers(int T, int from, int64_t pos, const int32_t* tokens, const EngramInfo& en, size_t efirst,
                         std::vector<int32_t>& eids, std::vector<uint32_t>& erows,
                         std::vector<std::vector<uint8_t>>& eraw,
                         std::vector<std::array<ngram::PleReader::Ticket, 2>>& eread, std::vector<float*>& erow_h,
                         const std::vector<int32_t>& hist, int dwin, bool& staged, std::string& err) {
        if (!sync_device_tables(err)) return RunStatus::Failed;
        Size* z = ensure_size_captured(T, err);
        if (!z) {
            enabled_ = false;
            log::warn("basalt deepseek41", "tp2 full-window graph disabled (T=%d), falling back to Mode 1: %s", T,
                      err.c_str());
            err.clear();
            return RunStatus::Fallback;
        }
        bell_failed_.store(false, std::memory_order_release);
        std::atomic_ref<uint32_t>(h_bell_->abort).store(0u, std::memory_order_release);
        std::atomic_ref<uint32_t>(h_bell_->ring).store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(true, std::memory_order_release);
        }
        cv_.notify_one();

        for (size_t si = 0; si < segs_.size(); ++si) {
            const Segment& seg = segs_[si];
            for (size_t k : seg.eng_here)
                if (!tp2_engram_rows(m_, k, T, eraw, eread, erow_h, err)) { set_idle(); return RunStatus::Failed; }
            if (!en.layers.empty() && seg.start == en.layers[efirst] && from < T)
                tp2_engram_issue(m_, hist, tokens + from, T - from, pos + from, from, 1, false, efirst, eids, erows,
                                 eraw, eread, nullptr);
            if (std::atomic_ref<uint32_t>(h_bell_->abort).load(std::memory_order_acquire) != 0u ||
                kernels::tp_sync_timed_out(m_.tp_dec(0)) || kernels::tp_sync_timed_out(m_.tp_dec(1))) {
                err = bell_failed_.load(std::memory_order_acquire) ? take_bell_err()
                                                                   : "deepseek41/tp2: full-window graph aborted";
                return RunStatus::Failed;
            }
            bool ok0 = false, ok1 = false;
            std::string e0, e1;
            const auto run_seg = [&](int r, std::string& e) -> bool {
                const Tp2GraphRank& rv = rv_[r];
                if (!tp2_run_engram_stage(m_, r, seg.start, T, width_, seg.eng_here, *rv.erow_d, *rv.eq8, *rv.ekv,
                                          rv.x, rv.stream, e))
                    return false;
                if (drafter_ && r == drafter_card_) {
                    if (seg.start == feat_first_) drafter_->after_staging(rv.stream);
                    if (const int slot = drafter_->feature_slot(seg.start); slot >= 0)
                        dspark_hc_mean(rv.x, T, width_, rv.dfeat + (size_t) slot * (size_t) width_,
                                       drafter_->feature_floats(), rv.stream);
                }
                if (!m_.tp_gate().arrive(r)) {
                    e = "deepseek41/tp2: launch gate aborted before segment " + std::to_string(si);
                    return false;
                }
                const core::CapturedGraph& gr = z->segs[(size_t) r * segs_.size() + si];
                if (!gr.launch(rv.stream, e)) return false;
                (void) cudaStreamQuery(rv.stream);
                return true;
            };
            m_.tp_worker().run_pair(
                [&] {
                    const core::OnDevice d(rv_[0].dev);
                    ok0 = run_seg(0, e0);
                    if (!ok0) {
                        m_.tp_gate().abort();
                        kernels::tp_sync_abort(m_.tp_dec(0));
                    }
                },
                [&] {
                    ok1 = run_seg(1, e1);
                    if (!ok1) {
                        m_.tp_gate().abort();
                        kernels::tp_sync_abort(m_.tp_dec(1));
                    }
                });
            if (!ok0 || !ok1 || kernels::tp_sync_timed_out(m_.tp_dec(0)) ||
                kernels::tp_sync_timed_out(m_.tp_dec(1))) {
                err = !ok0 ? e0 : !ok1 ? e1 : "deepseek41/tp2: full-window graph timeout";
                return RunStatus::Failed;
            }
        }
        // Copy logged pre-drop router IDs to pinned host memory after the final MoE layer finishes on GPU 0.
        const size_t log_bytes = (size_t) nl_ * (size_t) (T * k_) * sizeof(int32_t);
        const core::OnDevice d0(rv_[0].dev);
        if (cudaMemcpyAsync(h_log_, d_log_, log_bytes, cudaMemcpyDeviceToHost, rv_[0].stream) != cudaSuccess ||
            cudaEventRecord(log_ev_, rv_[0].stream) != cudaSuccess) {
            err = "deepseek41/tp2: full-window router log copy failed";
            return RunStatus::Failed;
        }
        if (drafter_) {
            std::string se;
            auto stage_fn = [&] {
                const Tp2GraphRank& dr = rv_[drafter_card_];
                if (cudaEventRecord(dr.feat_ev, dr.stream) == cudaSuccess)
                    staged = drafter_->stage(dwin, pos, T, dr.dfeat, dr.feat_ev, se);
                else
                    se = "deepseek41/tp2: feat_ev record failed";
            };
            if (drafter_card_ == 1) m_.tp_worker().run(stage_fn);
            else {
                const core::OnDevice d(rv_[0].dev);
                stage_fn();
            }
            if (!se.empty()) {
                err = se;
                return RunStatus::Failed;
            }
        }
        return RunStatus::Ok;
    }

    bool finish_window(int T, cudaStream_t st0, cudaStream_t st1, int64_t& hits_r0, int64_t& hits_r1,
                       int64_t& cpu_misses, core::ExpertMapTally& map_tally, std::string& err) {
        const core::OnDevice d0(rv_[0].dev);
        const cudaError_t ce = cudaEventSynchronize(log_ev_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        if (ce != cudaSuccess) {
            err = std::string("deepseek41/tp2: full-window log sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (bell_failed_.load(std::memory_order_acquire)) {
            err = take_bell_err();
            return false;
        }
        if (kernels::tp_sync_timed_out(m_.tp_dec(0)) || kernels::tp_sync_timed_out(m_.tp_dec(1))) {
            err = "deepseek41/tp2: all-reduce timed out in full-window graph";
            return false;
        }
        const int n_ids = T * k_;
        for (int il = 0; il < nl_; ++il) {
            const int32_t* ids = h_log_ + (size_t) il * (size_t) n_ids;
            const size_t base = (size_t) il * (size_t) ne_;
            uint64_t bits[8] = {};
            int64_t h0 = 0, h1 = 0, cpu = 0;
            for (int i = 0; i < n_ids; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= ne_) continue;
                const uint64_t bit = 1ull << (e & 63);
                if (bits[e >> 6] & bit) continue;
                bits[e >> 6] |= bit;
                if (map_tally.is_open()) map_tally.note(il, e);
                const size_t idx = base + (size_t) e;
                if (h_ring_tab_[idx] == 0ULL) ++cpu;
                else if (h_mask_[1][idx] != 0) ++h1;
                else ++h0;
            }
            hits_r0 += h0;
            hits_r1 += h1;
            cpu_misses += cpu;
            ex_->note_layer_stats(h0 + h1, 0, cpu);
            if (!ex_->is_frozen()) ex_->record_picks(il, ids, n_ids);
        }
        if (!ex_->is_frozen()) (void) ex_->promote_pending(st0, st1, m_.tp_worker());
        return true;
    }

private:
    struct RankPlan {
        unsigned long long* grp_ptr = nullptr;
        int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr,
                *ent_expert_ids = nullptr;
    };
    struct Segment {
        int start = 0;
        int end = 0;
        std::vector<size_t> eng_here;
    };
    struct Size {
        int T = 0;
        uint64_t used = 0;
        std::vector<core::CapturedGraph> segs;  // [rank * segs_.size() + si]
    };

    const float* wf(int r, int il, const char* s) const {
        const DevTensor* t = m_.tp_tensor(r, il, s);
        return t ? (const float*) t->ptr : nullptr;
    }
    bool engram_at(int il) const {
        for (int l : m_.pack().engram.layers)
            if (l == il) return true;
        return false;
    }
    bool drafter_tap_at(int il) const { return drafter_ && drafter_->feature_slot(il) >= 0; }
    bool need_x0() const { return engram_at(0) || drafter_tap_at(0); }
    bool fuse_next_attn(int il, int T) const {
        return width_ == kDs41TpWidth && T >= 1 && T <= kDs41TpMaxT && il + 1 < nl_ && !engram_at(il + 1) &&
               !drafter_tap_at(il + 1);
    }

    template <class P>
    bool dev_buf(int r, P*& p, size_t n, bool zero = false) {
        if (!n) {
            p = nullptr;
            return true;
        }
        void* v = nullptr;
        if (cudaMalloc(&v, n * sizeof(P)) != cudaSuccess) return false;
        if (zero && cudaMemset(v, 0, n * sizeof(P)) != cudaSuccess) {
            cudaFree(v);
            return false;
        }
        dev_allocs_[r].push_back(v);
        p = static_cast<P*>(v);
        return true;
    }

    bool alloc_host_staging(size_t total, std::string& err) {
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        const bool ok =
            cudaHostAlloc((void**) &h_tab_[0], total * sizeof(uint64_t), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_tab_[1], total * sizeof(uint64_t), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_mask_[0], total * sizeof(uint8_t), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_mask_[1], total * sizeof(uint8_t), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_ring_tab_, total * sizeof(uint64_t), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_bell_, sizeof(Ds41MoeBell), kMapped) == cudaSuccess &&
            cudaHostAlloc((void**) &h_ids_m_, (size_t) kDs41TpMaxPairs * sizeof(int32_t), kMapped) == cudaSuccess &&
            cudaHostAlloc((void**) &h_log_, (size_t) nl_ * (size_t) kDs41TpMaxPairs * sizeof(int32_t),
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &d_bell_, h_bell_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &d_ids_m_, h_ids_m_, 0) == cudaSuccess &&
            cudaEventCreateWithFlags(&log_ev_, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            err = "deepseek41/tp2: OOM allocating full-window graph host staging";
            return false;
        }
        std::memset(h_bell_, 0, sizeof(Ds41MoeBell));
        std::fill_n(h_ids_m_, kDs41TpMaxPairs, -1);
        return true;
    }

    bool alloc_rank_dev(int r, size_t total, const std::vector<kernels::Exl3ExpertDesc>& descs, std::string& err) {
        RankPlan& rp = plan_[r];
        bool ok = dev_buf(r, d_tab_[r], total) && dev_buf(r, d_mask_[r], total) &&
                  dev_buf(r, d_descs_[r], total) &&
                  dev_buf(r, rp.grp_ptr, (size_t) kDs41TpMaxPairs) &&
                  dev_buf(r, rp.grp_start, (size_t) kDs41TpMaxPairs + 1) &&
                  dev_buf(r, rp.n_groups, 1, true) &&
                  dev_buf(r, rp.ent_dst, (size_t) kDs41TpMaxPairs) &&
                  dev_buf(r, rp.ent_tok, (size_t) kDs41TpMaxPairs) &&
                  dev_buf(r, rp.ent_expert_ids, (size_t) kDs41TpMaxPairs);
        if (ok && r == 0) {
            ok = dev_buf(0, d_ring_tab_, total) && dev_buf(0, d_seq_, 1, true) &&
                 dev_buf(0, d_ring_mask_, 1, true) &&
                 dev_buf(0, d_log_, (size_t) nl_ * (size_t) kDs41TpMaxPairs);
        }
        if (ok)
            ok = cudaMemcpy(d_descs_[r], descs.data(), total * sizeof(kernels::Exl3ExpertDesc),
                            cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            err = "deepseek41/tp2: OOM allocating full-window graph device buffers on GPU " + std::to_string(rv_[r].dev);
            return false;
        }
        return true;
    }

    void build_segments() {
        segs_.clear();
        const EngramInfo& en = m_.pack().engram;
        for (int il = 0; il < nl_; ++il) {
            std::vector<size_t> eng_here;
            for (size_t k = 0; k < en.layers.size(); ++k)
                if (en.layers[k] == il) eng_here.push_back(k);
            const bool split = il == 0 || !eng_here.empty() || (drafter_ && il == feat_first_);
            if (split) {
                segs_.push_back({il, il, std::move(eng_here)});
            } else {
                segs_.back().end = il;
            }
        }
    }

    bool sync_device_tables(std::string& err) {
        const uint64_t ep = ex_->owner_epoch();
        if (ep == synced_epoch_) return true;
        for (int l = 0; l < nl_; ++l) {
            for (int e = 0; e < ne_; ++e) {
                const size_t idx = (size_t) l * (size_t) ne_ + (size_t) e;
                const uint8_t o = ex_->owner(l, e);
                const uint64_t p0 = (uint64_t) (uintptr_t) ex_->resident_dev(0, l, e);
                const uint64_t p1 = (uint64_t) (uintptr_t) ex_->resident_dev(1, l, e);
                h_tab_[0][idx] = p0;
                h_tab_[1][idx] = p1;
                h_mask_[0][idx] = (o != kDsOwnerR1) ? 1u : 0u;
                h_mask_[1][idx] = (o == kDsOwnerR1) ? 1u : 0u;
                h_ring_tab_[idx] = (o == kDsOwnerR0) ? p0 : (o == kDsOwnerR1) ? p1 : 0ULL;
            }
        }
        const size_t total = (size_t) nl_ * (size_t) ne_;
        cudaError_t ce[2] = {cudaSuccess, cudaSuccess};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice d(rv_[0].dev);
                if (cudaMemcpyAsync(d_tab_[0], h_tab_[0], total * 8, cudaMemcpyHostToDevice, rv_[0].stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_mask_[0], h_mask_[0], total, cudaMemcpyHostToDevice, rv_[0].stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_ring_tab_, h_ring_tab_, total * 8, cudaMemcpyHostToDevice, rv_[0].stream) != cudaSuccess)
                    ce[0] = cudaGetLastError();
            },
            [&] {
                if (cudaMemcpyAsync(d_tab_[1], h_tab_[1], total * 8, cudaMemcpyHostToDevice, rv_[1].stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_mask_[1], h_mask_[1], total, cudaMemcpyHostToDevice, rv_[1].stream) != cudaSuccess)
                    ce[1] = cudaGetLastError();
            });
        if (ce[0] != cudaSuccess || ce[1] != cudaSuccess) {
            synced_epoch_ = ~0ull;
            err = "deepseek41/tp2: failed syncing full-window expert tables";
            return false;
        }
        synced_epoch_ = ep;
        return true;
    }

    Size* find_or_add_size(int T) {
        ++tick_;
        for (auto& z : sizes_)
            if (z->T == T) return z->used = tick_, z.get();
        if (sizes_.size() >= kMaxSizes) {
            const auto old = std::min_element(sizes_.begin(), sizes_.end(),
                                              [](const auto& a, const auto& b) { return a->used < b->used; });
            if (tick_ - (*old)->used < kColdUses) return nullptr;
            sizes_.erase(old);
        }
        sizes_.push_back(std::make_unique<Size>());
        Size& z = *sizes_.back();
        z.T = T;
        z.used = tick_;
        z.segs.resize((size_t) kTpRanks * segs_.size());
        return &z;
    }

    Size* ensure_size_captured(int T, std::string& err) {
        Size* z = find_or_add_size(T);
        if (!z) {
            err = "size cache saturated";
            return nullptr;
        }
        bool all_valid = true;
        for (const auto& gr : z->segs) all_valid = all_valid && gr.valid();
        if (all_valid) return z;
        bool ok[2] = {true, true};
        std::string e[2];
        const auto cap_rank = [&](int r) {
            for (size_t si = 0; si < segs_.size() && ok[r]; ++si) {
                core::CapturedGraph& g = z->segs[(size_t) r * segs_.size() + si];
                if (g.valid()) continue;
                ok[r] = capture_segment(g, r, segs_[si], T, e[r]);
            }
        };
        m_.tp_worker().run_pair([&] { const core::OnDevice d(rv_[0].dev); cap_rank(0); }, [&] { cap_rank(1); });
        if (ok[0] && ok[1]) return z;
        for (auto& gr : z->segs) gr = {};
        sizes_.erase(std::remove_if(sizes_.begin(), sizes_.end(), [&](const auto& p) { return p.get() == z; }),
                     sizes_.end());
        err = !ok[0] ? e[0] : e[1];
        return nullptr;
    }

    bool capture_segment(core::CapturedGraph& gr, int r, const Segment& seg, int T, std::string& err) {
        gr = {};
        cudaStream_t st = rv_[r].stream;
        if (!gr.begin(st, err)) return false;
        bool ok = true;
        std::string body_err;
        try {
            for (int il = seg.start; il <= seg.end && ok; ++il) {
                if (il > seg.start && drafter_ && r == drafter_card_)
                    if (const int slot = drafter_->feature_slot(il); slot >= 0)
                        dspark_hc_mean(rv_[r].x, T, width_, rv_[r].dfeat + (size_t) slot * (size_t) width_,
                                       drafter_->feature_floats(), st);
                ok = capture_layer(r, il, T, body_err);
            }
        } catch (const std::exception& e) {
            ok = false;
            body_err = e.what();
        }
        if (const cudaError_t ce = cudaGetLastError(); ok && ce != cudaSuccess) {
            ok = false;
            body_err = cudaGetErrorString(ce);
        }
        std::string end_err;
        const bool ended = gr.end(st, end_err, core::CapturedGraph::Priority::Captured);
        (void) cudaGetLastError();
        if (ok && ended) return true;
        err = ok ? end_err : body_err;
        return false;
    }

    bool capture_layer(int r, int il, int T, std::string& err) {
        const Tp2GraphRank& rv = rv_[r];
        const RankPlan& rp = plan_[r];
        const int n = width_, n_ids = T * k_;
        const bool skip_attn_norm = (il > 0) && fuse_next_attn(il - 1, T);
        const auto after = [](cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
            return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
        };
        HcArgs hca{n, 1e-20f, g_.hc_eps, g_.sinkhorn_iters};
        RouterArgs ra{};
        ra.n_expert = ne_;
        ra.n_embd = n;
        ra.k = k_;
        ra.weight_scale = g_.weight_scale;
        if (route_ && route_->prior > 0.0f) {
            ra.prior = route_->prior;
            ra.held.add(route_->d_held[r] + (size_t) il * (size_t) ne_);
        }
        if (!after(rv.stream, rv.mix_st, rv.mix_ev[0])) {
            err = "deepseek41/tp2: full-graph mix fork failed";
            return false;
        }
        if (!skip_attn_norm) {
            if (il > 0) {
                hc_pre_rms_norm(rv.x, rv.coef_f[(il - 1) & 1], kHcCoef, wf(r, il, "attn_norm.weight"), T, n,
                                g_.rms_eps, rv.cur, rv.normed, rv.stream);
            } else {
                if (engram_at(0))
                    for (int t = 0; t < T; ++t)
                        copy_rows(rv.x + (size_t) t * kHcMult * (size_t) n, rv.cur + (size_t) t * (size_t) n, n,
                                  rv.stream);
                rms_norm(rv.cur, wf(r, il, "attn_norm.weight"), T, n, g_.rms_eps, rv.normed, rv.stream);
            }
        }
        if (il == 0 && !need_x0()) broadcast_streams(rv.cur, rv.x, T, n, rv.mix_st);
        hc_mixes(rv.x, wf(r, il, "hc_attn_fn.weight"), wf(r, il, "hc_attn_scale.weight"),
                 wf(r, il, "hc_attn_base.weight"), T, hca, rv.hc_ws, rv.coef_a, rv.mix_st);
        if (cudaEventRecord(rv.mix_ev[1], rv.mix_st) != cudaSuccess) {
            err = "deepseek41/tp2: full-graph mix ev failed";
            return false;
        }
        if (!tp2_run_attention(m_, r, il, T, ctx_, fmt_, local_heads_, local_groups_, rv.dpos, rv.normed, rv.xq,
                               rv.xq2, rv.kvraw, rv.qr, rv.q, rv.attn, rv.oa, rv.mws, rv.iws, rv.cws, *rv.cws_l,
                               *rv.ring, *rv.comp_kv, *rv.comp_ik, *rv.st_kv, *rv.st_sc, rv.freq, rv.rope,
                               rv.idx_ids, rv.idx_n, rv.cand, rv.cand_n, rv.attn_out,
                               const_cast<cudaStream_t*>(rv.br), const_cast<cudaEvent_t*>(rv.br_ev), rv.stream, err))
            return false;
        if (!tp2_phase_a_ar_hc(true, wire_, T, n, rv.attn_out, rv.x, rv.coef_a, rv.x2, m_.tp_dec(r), rv.mix_ev[1],
                               rv.stream, err))
            return false;
        if (!after(rv.stream, rv.mix_st, rv.mix_ev[2])) {
            err = "deepseek41/tp2: full-graph ffn mix fork failed";
            return false;
        }
        hc_mixes(rv.x2, wf(r, il, "hc_ffn_fn.weight"), wf(r, il, "hc_ffn_scale.weight"),
                 wf(r, il, "hc_ffn_base.weight"), T, hca, rv.hc_ws, rv.coef_f[il & 1], rv.mix_st);
        if (cudaEventRecord(rv.mix_ev[3], rv.mix_st) != cudaSuccess) {
            err = "deepseek41/tp2: full-graph ffn mix ev failed";
            return false;
        }
        hc_pre_rms_norm(rv.x2, rv.coef_a, kHcCoef, wf(r, il, "ffn_norm.weight"), T, n, g_.rms_eps, rv.cur, rv.normed,
                        rv.stream);
        router(rv.normed, wf(r, il, "ffn_gate_inp.weight"), wf(r, il, "exp_probs_b.bias"), T, ra, rv.rlogits, rv.rids,
               rv.rw, rv.stream);
        if (r == 0) {
            copy_words(rv.rids, d_log_ + (size_t) il * (size_t) n_ids, n_ids, rv.stream);
            if (route_ && route_->tail > 0) copy_words(rv.rw, route_->d_w_host, n_ids, rv.stream);
        }
        // Plan + ring CPU doorbell BEFORE shared expert so host CPU misses overlap both GPU routed and shared experts.
        Ds41PlanV8Args pa{};
        pa.rids = rv.rids;
        pa.d_tab = d_tab_[r] + (size_t) il * (size_t) ne_;
        pa.d_mask = d_mask_[r] + (size_t) il * (size_t) ne_;
        pa.d_ring_tab = (r == 0) ? (d_ring_tab_ + (size_t) il * (size_t) ne_) : nullptr;
        pa.T = T;
        pa.K = k_;
        pa.n_expert = ne_;
        pa.layer = il;
        pa.grp_ptr = rp.grp_ptr;
        pa.grp_start = rp.grp_start;
        pa.n_groups = rp.n_groups;
        pa.ent_dst = rp.ent_dst;
        pa.ent_tok = rp.ent_tok;
        pa.ent_expert_ids = rp.ent_expert_ids;
        pa.d_ring_mask = (r == 0) ? d_ring_mask_ : nullptr;
        pa.ids_m = (r == 0) ? d_ids_m_ : nullptr;
        pa.x_src = (r == 0) ? rv.normed : nullptr;
        pa.x_host = (r == 0) ? d_x_host_ : nullptr;
        pa.x_width = n;
        pa.bell = (r == 0) ? d_bell_ : nullptr;
        pa.seq = (r == 0) ? d_seq_ : nullptr;
        {
            const kernels::PdlScope no_pdl(false);
            ds41_plan_v8_kernel(pa, rv.stream);
        }
        {
            const kernels::PdlScope pdl(true);
            kernels::exl3_expert_grouped_v8_dev(n, g_.n_ff_exp, d_descs_[r] + (size_t) il * (size_t) ne_,
                                                rp.ent_expert_ids, rp.grp_ptr, rp.grp_start, rp.n_groups, rp.ent_dst,
                                                rp.ent_tok, n_ids, n_ids, rv.normed, rv.ex_scr, rv.ex_rows,
                                                rv.stream, 0, g_.clamp_exp[(size_t) il]);
        }
        if (cudaStreamWaitEvent(rv.stream, rv.mix_ev[3], 0) != cudaSuccess) {
            err = "deepseek41/tp2: full-graph ffn mix join failed";
            return false;
        }
        if (!tp2_launch_shared_expert(m_, r, il, T, split_shexp_, nf_local_, nf_full_, rv.normed, rv.sh_q1, rv.sh_q2,
                                      rv.sh_g, rv.sh_u, rv.sh_h, rv.sh_out, rv.stream, err))
            return false;
        Ds41MoeMergeArHcArgs ma{};
        ma.ex_rows = rv.ex_rows;
        ma.host_rows = (r == 0) ? d_host_rows_ : nullptr;
        ma.rw = rv.rw;
        ma.rids = rv.rids;
        ma.d_mask = d_mask_[r] + (size_t) il * (size_t) ne_;
        ma.d_ring_tab = (r == 0) ? (d_ring_tab_ + (size_t) il * (size_t) ne_) : nullptr;
        ma.sh_out = (r == 0 || split_shexp_) ? rv.sh_out : nullptr;
        ma.bell = (r == 0) ? d_bell_ : nullptr;
        ma.seq = (r == 0) ? d_seq_ : nullptr;
        ma.abort_every = 8;
        ma.T = T;
        ma.K = k_;
        ma.n_expert = ne_;
        ma.x = rv.x2;
        ma.coef_post = rv.coef_f[il & 1];
        ma.coef_post_stride = kHcCoef;
        ma.x_out = rv.x;
        if (fuse_next_attn(il, T)) {
            ma.coef_pre = rv.coef_f[il & 1];
            ma.coef_pre_stride = kHcCoef;
            ma.norm_w = wf(r, il + 1, "attn_norm.weight");
            ma.rms_eps = g_.rms_eps;
            ma.cur = rv.cur;
            ma.out_norm = rv.normed;
        }
        ma.wire = wire_;
        const kernels::PdlScope no_pdl(false);
        ds41_moe_merge_ar_hc(ma, m_.tp_dec(r), rv.stream);
        return true;
    }

    void set_bell_err(const std::string& msg) {
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            bell_err_ = msg;
        }
        bell_failed_.store(true, std::memory_order_release);
        std::atomic_ref<uint32_t>(h_bell_->abort).store(1u, std::memory_order_release);
    }

    std::string take_bell_err() {
        std::lock_guard<std::mutex> lk(err_mu_);
        return bell_err_.empty() ? std::string("deepseek41/tp2: doorbell CPU miss failed") : bell_err_;
    }

    void doorbell_loop() {
        for (;;) {
            if (!active_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_acquire) || active_.load(std::memory_order_acquire);
                });
                if (stop_.load(std::memory_order_acquire)) return;
            }
            in_flight_.store(true, std::memory_order_seq_cst);
            const uint32_t ring = std::atomic_ref<uint32_t>(h_bell_->ring).load(std::memory_order_acquire);
            if (ring == 0u) {
                in_flight_.store(false, std::memory_order_seq_cst);
                if (!active_.load(std::memory_order_seq_cst)) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                    }
                    idle_cv_.notify_all();
                    continue;
                }
                if (stop_.load(std::memory_order_acquire)) return;
                platform::cpu_relax();
                continue;
            }
            const uint32_t ticket = std::atomic_ref<uint32_t>(h_bell_->ticket).load(std::memory_order_relaxed);
            // Clear ring before running CPU misses and before release-storing done=ticket so the next layer cannot race.
            std::atomic_ref<uint32_t>(h_bell_->ring).store(0u, std::memory_order_relaxed);
            if (std::atomic_ref<uint32_t>(h_bell_->abort).load(std::memory_order_acquire) == 0u &&
                !stop_.load(std::memory_order_acquire)) {
                const int layer = (int) ((ring >> 8) & 0xffu);
                const int T = (int) ((ring >> 16) & 0xffffu);
                if (layer < 0 || layer >= nl_ || T < 1 || T > kDs41TpMaxT) {
                    set_bell_err("deepseek41/tp2: invalid doorbell geometry");
                } else {
                    if (route_) route_->apply_doorbell(T, k_, ne_, h_ids_m_, route_->h_w, dropped_.data());
                    for (int p = 0; p < T * k_; ++p)
                        if (route_ && dropped_[(size_t) p])
                            std::memset(h_host_rows_ + (size_t) p * (size_t) width_, 0,
                                        (size_t) width_ * sizeof(float));
                    std::string err;
                    if (!ex_->run_cpu_misses(layer, h_x_host_, h_ids_m_, T, h_host_rows_, err)) set_bell_err(err);
                    else std::atomic_ref<uint32_t>(h_bell_->done).store(ticket, std::memory_order_release);
                }
            }
            in_flight_.store(false, std::memory_order_seq_cst);
            if (!active_.load(std::memory_order_seq_cst)) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                }
                idle_cv_.notify_all();
            }
        }
    }

    void set_idle() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
    }

    DsModel& m_;
    const Geometry& g_;
    DsTpExpertStore* ex_ = nullptr;
    Tp2RouteSkips* route_ = nullptr;
    Ds41WireFormat wire_ = Ds41WireFormat::F32;
    int ctx_ = 0;
    CacheFormat fmt_ = CacheFormat::Fp8;
    int local_heads_ = 0, local_groups_ = 0;
    bool split_shexp_ = false;
    int nf_local_ = 0, nf_full_ = 0;
    DsparkDrafter* drafter_ = nullptr;
    int drafter_card_ = 0, feat_first_ = -1, feat_last_ = -1;
    float *h_x_host_ = nullptr, *d_x_host_ = nullptr, *h_host_rows_ = nullptr, *d_host_rows_ = nullptr;
    int nl_ = 0, ne_ = 0, k_ = 0, width_ = 0;
    bool enabled_ = false;
    uint64_t synced_epoch_ = ~0ull;
    uint64_t tick_ = 0;

    Tp2GraphRank rv_[2];
    RankPlan plan_[2];
    std::vector<Segment> segs_;
    std::vector<std::unique_ptr<Size>> sizes_;
    std::vector<void*> dev_allocs_[2];
    uint64_t *h_tab_[2] = {}, *d_tab_[2] = {}, *h_ring_tab_ = nullptr, *d_ring_tab_ = nullptr;
    uint8_t *h_mask_[2] = {}, *d_mask_[2] = {};
    kernels::Exl3ExpertDesc* d_descs_[2] = {};
    Ds41MoeBell *h_bell_ = nullptr, *d_bell_ = nullptr;
    uint32_t *d_seq_ = nullptr, *d_ring_mask_ = nullptr;
    int32_t *h_ids_m_ = nullptr, *d_ids_m_ = nullptr, *h_log_ = nullptr, *d_log_ = nullptr;
    cudaEvent_t log_ev_ = nullptr;
    std::vector<uint8_t> dropped_;

    std::thread bell_thread_;
    std::mutex mu_, err_mu_;
    std::condition_variable cv_, idle_cv_;
    std::atomic<bool> stop_{false}, active_{false}, in_flight_{false}, bell_failed_{false};
    std::string bell_err_;
};

}  // namespace basalt::models::deepseek41
