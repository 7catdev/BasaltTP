// src/models/deepseek41/session_tp2_graph.hpp - Wave 3/4 fused AR/HC/Norm helpers (Mode 1) and full-window
// persistent-doorbell CUDA graph engine (Mode 2, with optional dual-card PCIe DMA bus fetch) for DeepSeek-V4.1 TP=2.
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
#include "models/deepseek41/engram_tp2.hpp"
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

inline bool tp2_env_off(const char* name) {
    const char* s = std::getenv(name);
    return s && (std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 || std::strcmp(s, "off") == 0);
}
/// Env switches for Mode 1 fused AR/HC(/Norm), FG bus fetch (both default ON), and Mode 2 full-window graphs.
inline bool tp2_fused_enabled() { return !tp2_env_off("BASALT_TP2_FUSED"); }
inline bool tp2_fg_bus_enabled() {
    const char* s = std::getenv("BASALT_TP2_FG_BUS_UNSAFE");
    return s && std::strcmp(s, "1") == 0;
}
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

/// Shared Engram product (engram_tp2.hpp: whole, or this card's half and the all-reduce) + engram_apply of Modes 1 and 2.
inline bool tp2_run_engram_stage(const DsModel& m, int r, int il, int T, int width,
                                 const std::vector<size_t>& eng_here, const std::vector<float*>& erow_d,
                                 const std::vector<void*>& eq8, const std::vector<float*>& ekv, float* x,
                                 cudaStream_t st, std::string& err) {
    for (size_t k : eng_here) {
        const DevTensor *kvw = m.tp_tensor(r, il, "engram_kv.weight"), *gw = m.tp_tensor(r, il, "engram_gate.weight");
        if (!kvw || !gw) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks Engram tensors"; return false; }
        if (!tp2_engram_dense(*kvw, r, erow_d[k], eq8[k], ekv[k], m.pack().engram.hash.n_cols() * 256, 5 * width, T, st, err) ||
            !tp2_engram_join(m, r, *kvw, ekv[k], 5 * width, T, st, err)) return false;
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
                             float* cur, float* normed, const kernels::TpSync& sync, cudaStream_t st, std::string& err,
                             float* row_ss = nullptr, uint32_t* row_cnt = nullptr) {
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
            a.norm_w = next_norm_w; a.rms_eps = rms_eps; a.cur = cur; a.out_norm = normed;
            a.row_ss = row_ss; a.row_cnt = row_cnt; a.T = T; a.wire = wire;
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
    int rank = 0, dev = 0;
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

/// Mode 2: full-window persistent-doorbell CUDA graph engine for PAIR1 or EXL3 mul1 v8 TP=2 decode, with optional
/// dual-card PCIe DMA bus fetch overlapped with local routed experts, shared expert, and the CPU pool.
class Tp2FullGraph {
public:
    enum class RunStatus { Ok, Fallback, Failed };
    static constexpr size_t kMaxSizes = kDs41TpMaxT;
    static constexpr uint64_t kColdUses = 64;

    Tp2FullGraph(DsModel& m, DsTpExpertStore* ex, Tp2RouteSkips* route, Ds41WireFormat wire, int ctx, CacheFormat fmt,
                 int local_heads, int local_groups, bool split_shexp, int nf_local, int nf_full,
                 DsparkDrafter* drafter, int drafter_card, int feat_first, int feat_last, float* h_x_host,
                 float* d_x_host, float* h_host_rows, float* d_host_rows)
        : m_(m), g_(m.geo()), ex_(ex), route_(route), wire_(wire), ctx_(ctx), fmt_(fmt),
          local_heads_(local_heads), local_groups_(local_groups), split_shexp_(split_shexp),
          nf_local_(nf_local), nf_full_(nf_full), drafter_(drafter), drafter_card_(drafter_card),
          feat_first_(feat_first), feat_last_(feat_last), h_x_host_(h_x_host), d_x_host_(d_x_host),
          h_host_rows_(h_host_rows), d_host_rows_(d_host_rows),
          nl_(g_.n_layers), ne_(g_.n_expert), k_(g_.n_used), width_(g_.n_embd) {}

    ~Tp2FullGraph() { shutdown(); }
    Tp2FullGraph(const Tp2FullGraph&) = delete;
    Tp2FullGraph& operator=(const Tp2FullGraph&) = delete;

    bool init(const Tp2GraphRank& r0, const Tp2GraphRank& r1, bool has_v8, bool has_gguf, std::string& err) {
        rv_[0] = r0; rv_[1] = r1;
        // open_bus_banks() runs after Session::prepare(), so check the env switches instead of ex_->bus_enabled().
        // When the store later leaves bus off (e.g. --diag-tier-frozen), plan_fetch() returns 0 safely.
        const bool bus_on = ex_ && tp2_fg_bus_enabled() && !tp2_env_off("BASALT_TP2_BUS");
        auto disable = [&](const std::string& why) {
            enabled_ = fg_bus_ = mul1_ = false;
            log::warn("basalt deepseek41", "tp2 full-window graph disabled: %s", why.c_str());
            return true;
        };
        if (!ex_) return disable("no tp expert store");
        if (!has_v8) return disable("model lacks per-expert v8 layout");
        if (has_gguf) return disable("contains non-EXL3 GGUF experts");
        if (!tp2_fg_bus_enabled() && !tp2_env_off("BASALT_TP2_BUS"))
            return disable("bus fetch enabled while FG_BUS is guarded off (set BASALT_TP2_FG_BUS_UNSAFE=1 to test)");
        if (width_ != kDs41TpWidth || (width_ % 128) != 0 || (g_.n_ff_exp % 128) != 0)
            return disable("unsupported shape " + std::to_string(width_) + "x" + std::to_string(g_.n_ff_exp));
        if (nl_ < 1 || nl_ > 255 || ne_ < 1 || ne_ > kDs41TpMaxExperts || k_ < 1 || k_ > kDs41TpMaxK || kDs41TpMaxT * k_ > kDs41TpMaxPairs)
            return disable("unsupported topology nl=" + std::to_string(nl_) + " ne=" + std::to_string(ne_) + " k=" + std::to_string(k_));
        // Verify all experts across all layers are uniformly PAIR1 or uniformly EXL3 mul1 (k2 in 2..8).
        const int g0 = m_.pack().experts[0].gu_type_of(0), d0 = m_.pack().experts[0].d_type_of(0);
        const bool is_pair = kernels::cpu::stq_pair_supported(g0), is_mul1 = kernels::cpu::exl3_supported(g0);
        if (!is_pair && !is_mul1)
            return disable("layer 0 expert 0 unsupported types gu=" + std::to_string(g0) + " d=" + std::to_string(d0));
        const size_t total = (size_t) nl_ * (size_t) ne_;
        std::vector<kernels::Exl3ExpertDesc> descs(total);
        for (int il = 0; il < nl_; ++il) {
            const ExpertLayer& el = m_.pack().experts[(size_t) il];
            for (int e = 0; e < ne_; ++e) {
                const int gt = el.gu_type_of(e), dt = el.d_type_of(e);
                const std::string tag = "layer " + std::to_string(il) + " expert " + std::to_string(e) +
                                        " (gu=" + std::to_string(gt) + " d=" + std::to_string(dt) + ")";
                if (!kernels::exl3_expert_supported(gt, dt, width_, g_.n_ff_exp)) return disable(tag + " unsupported");
                if (is_pair) {
                    if (!kernels::cpu::stq_pair_supported(gt) || !kernels::cpu::stq_pair_supported(dt))
                        return disable(tag + " not PAIR1");
                    descs[(size_t) il * (size_t) ne_ + (size_t) e] = kernels::exl3_expert_desc_pair1(gt, dt, width_, g_.n_ff_exp);
                } else {
                    const int gk2 = kernels::cpu::exl3_k2(gt), dk2 = kernels::cpu::exl3_k2(dt);
                    if (gk2 < 2 || gk2 > 8 || dk2 < 2 || dk2 > 8) return disable(tag + " mul1 k2 out of 2..8");
                    descs[(size_t) il * (size_t) ne_ + (size_t) e] = kernels::exl3_expert_desc_mul1(gt, dt, width_, g_.n_ff_exp);
                }
            }
        }
        fg_bus_ = bus_on;
        mul1_ = is_mul1;
        if (!alloc_host_staging(total, err) || !alloc_rank_dev(0, total, descs, err)) return false;
        bool ok1 = false; std::string e1;
        m_.tp_worker().run([&] { ok1 = alloc_rank_dev(1, total, descs, e1); });
        if (!ok1) { err = e1; return false; }
        build_segments();
        dropped_.assign((size_t) kDs41TpMaxPairs, 0); ids_work_.assign((size_t) kDs41TpMaxPairs, -1); layer_bus_.assign((size_t) nl_, 0);
        bell_thread_ = std::thread([this] { doorbell_loop(); });
        if (fg_bus_) bus_watch_thread_ = std::thread([this] { bus_watch_loop(); });
        enabled_ = true;
        log::info("basalt deepseek41", "tp2 full-window graph enabled: %zu segments, fmt=%s, wire=%s, fg_bus=%d",
                  segs_.size(), mul1_ ? "mul1" : "pair1", wire_ == Ds41WireFormat::BF16 ? "bf16" : "f32", fg_bus_ ? 1 : 0);
        return true;
    }

    bool eligible(bool in_prompt, int T) const {
        return enabled_ && !in_prompt && T >= 1 && T <= kDs41TpMaxT && T * k_ <= kDs41TpMaxPairs &&
               (!ex_->bus_enabled() || fg_bus_);
    }

    void abort_and_wait() {
        if (!bell_thread_.joinable()) return;
        set_all_aborts(1u); set_idle();
        { std::lock_guard<std::mutex> lk(watch_mu_); } watch_cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&] { return !in_flight_.load(std::memory_order_acquire); });
    }
    void reset_after_recover() {
        clear_graphs();
        auto clr_bell = [](Ds41MoeBell* b) {
            if (!b) return;
            std::atomic_ref<uint32_t>(b->ring).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(b->ticket).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(b->done).store(0u, std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(b->abort).store(0u, std::memory_order_release);
        };
        clr_bell(h_bell_); clr_bell(h_bus_bell_[0]); clr_bell(h_bus_bell_[1]);
        auto clr_dev = [&](int r) {
            if (d_seq_[r]) (void) cudaMemset(d_seq_[r], 0, sizeof(uint32_t));
            if (d_row_ss_[r]) (void) cudaMemset(d_row_ss_[r], 0, kDs41TpRowSsFloats * sizeof(float));
            if (d_row_cnt_[r]) (void) cudaMemset(d_row_cnt_[r], 0, kDs41TpRowCntWords * sizeof(uint32_t));
            if (d_bus_mask_[r]) (void) cudaMemset(d_bus_mask_[r], 0, kDs41TpMaxPairs);
        };
        if (m_.tp_worker().active()) m_.tp_worker().run_pair([&] { const core::OnDevice d(rv_[0].dev); clr_dev(0); }, [&] { clr_dev(1); });
        else for (int r = 0; r < kTpRanks; ++r) { const core::OnDevice d(rv_[r].dev); clr_dev(r); }
        std::fill(layer_bus_.begin(), layer_bus_.end(), 0);
        bell_failed_.store(false, std::memory_order_release);
        synced_epoch_ = ~0ull;
    }
    void clear_graphs() { sizes_.clear(); }
    void shutdown() {
        if (bell_thread_.joinable() || bus_watch_thread_.joinable()) {
            set_all_aborts(1u);
            { std::lock_guard<std::mutex> lk(mu_); stop_.store(true, std::memory_order_release); active_.store(false, std::memory_order_release); }
            cv_.notify_all();
            { std::lock_guard<std::mutex> lk(watch_mu_); } watch_cv_.notify_all();
            if (bell_thread_.joinable()) bell_thread_.join();
            if (bus_watch_thread_.joinable()) bus_watch_thread_.join();
        }
        sizes_.clear();
        auto free_r = [&](int r) {
            for (void* p : dev_allocs_[r]) if (p) cudaFree(p);
            dev_allocs_[r].clear();
            if (r == 0 && log_ev_) { cudaEventDestroy(log_ev_); log_ev_ = nullptr; }
        };
        if (m_.tp_worker().active()) m_.tp_worker().run_pair([&] { const core::OnDevice d(rv_[0].dev); free_r(0); }, [&] { free_r(1); });
        else for (int r = 0; r < kTpRanks; ++r) { const core::OnDevice d(rv_[r].dev); free_r(r); }
        const core::OnDevice d0(rv_[0].dev);
        for (void* p : {(void*) h_tab_[0], (void*) h_tab_[1], (void*) h_mask_[0], (void*) h_mask_[1], (void*) h_ring_tab_,
                        (void*) h_bell_, (void*) h_bus_bell_[0], (void*) h_bus_bell_[1], (void*) h_bus_plan_[0][0],
                        (void*) h_bus_plan_[0][1], (void*) h_bus_plan_[1][0], (void*) h_bus_plan_[1][1],
                        (void*) h_ids_m_, (void*) h_log_})
            if (p) cudaFreeHost(p);
        h_tab_[0] = h_tab_[1] = h_ring_tab_ = nullptr; h_mask_[0] = h_mask_[1] = nullptr;
        h_bell_ = h_bus_bell_[0] = h_bus_bell_[1] = d_bell_ = d_bus_bell_[0] = d_bus_bell_[1] = nullptr;
        for (int r = 0; r < 2; ++r) {
            for (int s = 0; s < 2; ++s) { h_bus_plan_[r][s] = d_bus_plan_ptr_[r][s] = nullptr; }
            d_seq_[r] = d_row_cnt_[r] = nullptr; d_row_ss_[r] = bus_rows_[r] = nullptr; d_bus_mask_[r] = nullptr; bus_plan_[r] = {};
        }
        h_ids_m_ = h_log_ = d_ids_m_ = d_log_ = nullptr; d_ring_mask_ = nullptr; enabled_ = fg_bus_ = false;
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
            log::warn("basalt deepseek41", "tp2 full-window graph disabled (T=%d), falling back to Mode 1: %s", T, err.c_str());
            err.clear();
            return RunStatus::Fallback;
        }
        bell_failed_.store(false, std::memory_order_release);
        std::fill(layer_bus_.begin(), layer_bus_.end(), 0);
        set_all_aborts(0u);
        std::atomic_ref<uint32_t>(h_bell_->ring).store(0u, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(mu_); active_.store(true, std::memory_order_release); }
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
            bool ok0 = false, ok1 = false; std::string e0, e1;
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
                    if (!ok0) { m_.tp_gate().abort(); kernels::tp_sync_abort(m_.tp_dec(0)); }
                },
                [&] {
                    ok1 = run_seg(1, e1);
                    if (!ok1) { m_.tp_gate().abort(); kernels::tp_sync_abort(m_.tp_dec(1)); }
                });
            if (!ok0 || !ok1 || kernels::tp_sync_timed_out(m_.tp_dec(0)) || kernels::tp_sync_timed_out(m_.tp_dec(1))) {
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
                else se = "deepseek41/tp2: feat_ev record failed";
            };
            if (drafter_card_ == 1) m_.tp_worker().run(stage_fn);
            else { const core::OnDevice d(rv_[0].dev); stage_fn(); }
            if (!se.empty()) { err = se; return RunStatus::Failed; }
        }
        return RunStatus::Ok;
    }

    bool finish_window(int T, cudaStream_t st0, cudaStream_t st1, int64_t& hits_r0, int64_t& hits_r1,
                       int64_t& cpu_misses, core::ExpertMapTally& map_tally, std::string& err,
                       int64_t* bus_fetched = nullptr) {
        const core::OnDevice d0(rv_[0].dev);
        const cudaError_t ce = cudaEventSynchronize(log_ev_);
        set_idle();
        if (ce != cudaSuccess) {
            err = std::string("deepseek41/tp2: full-window log sync failed: ") + cudaGetErrorString(ce);
            return false;
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            idle_cv_.wait(lk, [&] { return !in_flight_.load(std::memory_order_acquire); });
        }
        if (bell_failed_.load(std::memory_order_acquire)) { err = take_bell_err(); return false; }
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
            const int64_t bus = fg_bus_ ? layer_bus_[(size_t) il] : 0;
            layer_bus_[(size_t) il] = 0;
            const int64_t cpu_real = std::max<int64_t>(0, cpu - bus);
            hits_r0 += h0; hits_r1 += h1; cpu_misses += cpu_real;
            if (bus_fetched) *bus_fetched += bus;
            ex_->note_layer_stats(h0 + h1, bus, cpu_real);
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
    struct Segment { int start = 0, end = 0; std::vector<size_t> eng_here; };
    struct Size { int T = 0; uint64_t used = 0; std::vector<core::CapturedGraph> segs; };

    const float* wf(int r, int il, const char* s) const {
        const DevTensor* t = m_.tp_tensor(r, il, s);
        return t ? (const float*) t->ptr : nullptr;
    }
    bool engram_at(int il) const {
        for (int l : m_.pack().engram.layers) if (l == il) return true;
        return false;
    }
    bool drafter_tap_at(int il) const { return drafter_ && drafter_->feature_slot(il) >= 0; }
    bool need_x0() const { return engram_at(0) || drafter_tap_at(0); }
    bool fuse_next_attn(int il, int T) const {
        return width_ == kDs41TpWidth && T >= 1 && T <= kDs41TpMaxT && il + 1 < nl_ && !engram_at(il + 1) &&
               !drafter_tap_at(il + 1);
    }
    void set_all_aborts(uint32_t v) {
        if (h_bell_) std::atomic_ref<uint32_t>(h_bell_->abort).store(v, std::memory_order_release);
        for (Ds41MoeBell* b : h_bus_bell_)
            if (b) std::atomic_ref<uint32_t>(b->abort).store(v, std::memory_order_release);
    }

    template <class P>
    bool dev_buf(int r, P*& p, size_t n, bool zero = false) {
        if (!n) { p = nullptr; return true; }
        void* v = nullptr;
        if (cudaMalloc(&v, n * sizeof(P)) != cudaSuccess) return false;
        if (zero && cudaMemset(v, 0, n * sizeof(P)) != cudaSuccess) { cudaFree(v); return false; }
        dev_allocs_[r].push_back(v);
        p = static_cast<P*>(v);
        return true;
    }

    bool alloc_host_staging(size_t total, std::string& err) {
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        bool ok =
            cudaHostAlloc((void**) &h_tab_[0], total * 8, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_tab_[1], total * 8, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_mask_[0], total, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_mask_[1], total, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_ring_tab_, total * 8, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_bell_, sizeof(Ds41MoeBell), kMapped) == cudaSuccess &&
            cudaHostAlloc((void**) &h_ids_m_, (size_t) kDs41TpMaxPairs * 4, kMapped) == cudaSuccess &&
            cudaHostAlloc((void**) &h_log_, (size_t) nl_ * (size_t) kDs41TpMaxPairs * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &d_bell_, h_bell_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &d_ids_m_, h_ids_m_, 0) == cudaSuccess &&
            cudaEventCreateWithFlags(&log_ev_, cudaEventDisableTiming) == cudaSuccess;
        if (ok && fg_bus_) {
            for (int r = 0; r < 2 && ok; ++r) {
                ok = cudaHostAlloc((void**) &h_bus_bell_[r], sizeof(Ds41MoeBell), kMapped) == cudaSuccess &&
                     cudaHostAlloc((void**) &h_bus_plan_[r][0], sizeof(Ds41BusPlan), kMapped) == cudaSuccess &&
                     cudaHostAlloc((void**) &h_bus_plan_[r][1], sizeof(Ds41BusPlan), kMapped) == cudaSuccess;
                if (ok) {
                    std::memset(h_bus_bell_[r], 0, sizeof(Ds41MoeBell));
                    std::memset(h_bus_plan_[r][0], 0, sizeof(Ds41BusPlan));
                    std::memset(h_bus_plan_[r][1], 0, sizeof(Ds41BusPlan));
                }
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            err = "deepseek41/tp2: OOM allocating full-window graph host staging";
            return false;
        }
        std::memset(h_bell_, 0, sizeof(Ds41MoeBell));
        std::fill_n(h_ids_m_, kDs41TpMaxPairs, -1);
        return true;
    }

    bool alloc_plan_dev(int r, RankPlan& rp) {
        return dev_buf(r, rp.grp_ptr, (size_t) kDs41TpMaxPairs) &&
               dev_buf(r, rp.grp_start, (size_t) kDs41TpMaxPairs + 1) &&
               dev_buf(r, rp.n_groups, 1, true) &&
               dev_buf(r, rp.ent_dst, (size_t) kDs41TpMaxPairs) &&
               dev_buf(r, rp.ent_tok, (size_t) kDs41TpMaxPairs) &&
               dev_buf(r, rp.ent_expert_ids, (size_t) kDs41TpMaxPairs);
    }

    bool alloc_rank_dev(int r, size_t total, const std::vector<kernels::Exl3ExpertDesc>& descs, std::string& err) {
        bool ok = dev_buf(r, d_tab_[r], total) && dev_buf(r, d_mask_[r], total) && dev_buf(r, d_descs_[r], total) &&
                  dev_buf(r, d_row_ss_[r], kDs41TpRowSsFloats, true) &&
                  dev_buf(r, d_row_cnt_[r], kDs41TpRowCntWords, true) && alloc_plan_dev(r, plan_[r]);
        if (ok && r == 0)
            ok = dev_buf(0, d_ring_tab_, total) && dev_buf(0, d_seq_[0], 1, true) &&
                 dev_buf(0, d_ring_mask_, 1, true) && dev_buf(0, d_log_, (size_t) nl_ * (size_t) kDs41TpMaxPairs);
        if (ok && fg_bus_) {
            ok = alloc_plan_dev(r, bus_plan_[r]) && dev_buf(r, d_bus_mask_[r], (size_t) kDs41TpMaxPairs, true) &&
                 dev_buf(r, bus_rows_[r], (size_t) kDs41TpMaxPairs * (size_t) width_) &&
                 (r == 0 || dev_buf(1, d_seq_[1], 1, true)) &&
                 cudaHostGetDevicePointer((void**) &d_bus_bell_[r], h_bus_bell_[r], 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &d_bus_plan_ptr_[r][0], h_bus_plan_[r][0], 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &d_bus_plan_ptr_[r][1], h_bus_plan_[r][1], 0) == cudaSuccess;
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
            for (size_t k = 0; k < en.layers.size(); ++k) if (en.layers[k] == il) eng_here.push_back(k);
            if (il == 0 || !eng_here.empty() || (drafter_ && il == feat_first_))
                segs_.push_back({il, il, std::move(eng_here)});
            else segs_.back().end = il;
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
                h_tab_[0][idx] = p0; h_tab_[1][idx] = p1;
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
            synced_epoch_ = ~0ull; err = "deepseek41/tp2: failed syncing full-window expert tables"; return false;
        }
        synced_epoch_ = ep;
        return true;
    }

    Size* find_or_add_size(int T) {
        ++tick_;
        for (auto& z : sizes_) if (z->T == T) return z->used = tick_, z.get();
        if (sizes_.size() >= kMaxSizes) {
            const auto old = std::min_element(sizes_.begin(), sizes_.end(),
                                              [](const auto& a, const auto& b) { return a->used < b->used; });
            if (tick_ - (*old)->used < kColdUses) return nullptr;
            sizes_.erase(old);
        }
        sizes_.push_back(std::make_unique<Size>());
        Size& z = *sizes_.back();
        z.T = T; z.used = tick_; z.segs.resize((size_t) kTpRanks * segs_.size());
        return &z;
    }

    Size* ensure_size_captured(int T, std::string& err) {
        Size* z = find_or_add_size(T);
        if (!z) { err = "size cache saturated"; return nullptr; }
        bool all_valid = true;
        for (const auto& gr : z->segs) all_valid = all_valid && gr.valid();
        if (all_valid) return z;
        bool ok[2] = {true, true}; std::string e[2];
        const auto cap_rank = [&](int r) {
            for (size_t si = 0; si < segs_.size() && ok[r]; ++si) {
                core::CapturedGraph& g = z->segs[(size_t) r * segs_.size() + si];
                if (!g.valid()) ok[r] = capture_segment(g, r, segs_[si], T, e[r]);
            }
        };
        m_.tp_worker().run_pair([&] { const core::OnDevice d(rv_[0].dev); cap_rank(0); }, [&] { cap_rank(1); });
        if (ok[0] && ok[1]) return z;
        for (auto& gr : z->segs) gr = {};
        sizes_.erase(std::remove_if(sizes_.begin(), sizes_.end(), [&](const auto& p) { return p.get() == z; }), sizes_.end());
        err = !ok[0] ? e[0] : e[1];
        return nullptr;
    }

    bool capture_segment(core::CapturedGraph& gr, int r, const Segment& seg, int T, std::string& err) {
        gr = {};
        cudaStream_t st = rv_[r].stream;
        if (!gr.begin(st, err)) return false;
        bool ok = true; std::string body_err;
        try {
            for (int il = seg.start; il <= seg.end && ok; ++il) {
                if (il > seg.start && drafter_ && r == drafter_card_)
                    if (const int slot = drafter_->feature_slot(il); slot >= 0)
                        dspark_hc_mean(rv_[r].x, T, width_, rv_[r].dfeat + (size_t) slot * (size_t) width_,
                                       drafter_->feature_floats(), st);
                ok = capture_layer(r, il, T, body_err);
            }
        } catch (const std::exception& e) { ok = false; body_err = e.what(); }
        if (const cudaError_t ce = cudaGetLastError(); ok && ce != cudaSuccess) { ok = false; body_err = cudaGetErrorString(ce); }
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
        RouterArgs ra{}; ra.n_expert = ne_; ra.n_embd = n; ra.k = k_; ra.weight_scale = g_.weight_scale;
        if (route_ && route_->prior > 0.0f) { ra.prior = route_->prior; ra.held.add(route_->d_held[r] + (size_t) il * (size_t) ne_); }
        if (!after(rv.stream, rv.mix_st, rv.mix_ev[0])) { err = "deepseek41/tp2: full-graph mix fork failed"; return false; }
        if (!skip_attn_norm) {
            if (il > 0) {
                hc_pre_rms_norm(rv.x, rv.coef_f[(il - 1) & 1], kHcCoef, wf(r, il, "attn_norm.weight"), T, n,
                                g_.rms_eps, rv.cur, rv.normed, rv.stream);
            } else {
                if (engram_at(0))
                    for (int t = 0; t < T; ++t)
                        copy_rows(rv.x + (size_t) t * kHcMult * (size_t) n, rv.cur + (size_t) t * (size_t) n, n, rv.stream);
                rms_norm(rv.cur, wf(r, il, "attn_norm.weight"), T, n, g_.rms_eps, rv.normed, rv.stream);
            }
        }
        if (il == 0 && !need_x0()) broadcast_streams(rv.cur, rv.x, T, n, rv.mix_st);
        hc_mixes(rv.x, wf(r, il, "hc_attn_fn.weight"), wf(r, il, "hc_attn_scale.weight"),
                 wf(r, il, "hc_attn_base.weight"), T, hca, rv.hc_ws, rv.coef_a, rv.mix_st);
        if (cudaEventRecord(rv.mix_ev[1], rv.mix_st) != cudaSuccess) { err = "deepseek41/tp2: full-graph mix ev failed"; return false; }
        if (!tp2_run_attention(m_, r, il, T, ctx_, fmt_, local_heads_, local_groups_, rv.dpos, rv.normed, rv.xq,
                               rv.xq2, rv.kvraw, rv.qr, rv.q, rv.attn, rv.oa, rv.mws, rv.iws, rv.cws, *rv.cws_l,
                               *rv.ring, *rv.comp_kv, *rv.comp_ik, *rv.st_kv, *rv.st_sc, rv.freq, rv.rope,
                               rv.idx_ids, rv.idx_n, rv.cand, rv.cand_n, rv.attn_out,
                               const_cast<cudaStream_t*>(rv.br), const_cast<cudaEvent_t*>(rv.br_ev), rv.stream, err))
            return false;
        if (!tp2_phase_a_ar_hc(true, wire_, T, n, rv.attn_out, rv.x, rv.coef_a, rv.x2, m_.tp_dec(r), rv.mix_ev[1],
                               rv.stream, err))
            return false;
        if (!after(rv.stream, rv.mix_st, rv.mix_ev[2])) { err = "deepseek41/tp2: full-graph ffn mix fork failed"; return false; }
        hc_mixes(rv.x2, wf(r, il, "hc_ffn_fn.weight"), wf(r, il, "hc_ffn_scale.weight"),
                 wf(r, il, "hc_ffn_base.weight"), T, hca, rv.hc_ws, rv.coef_f[il & 1], rv.mix_st);
        if (cudaEventRecord(rv.mix_ev[3], rv.mix_st) != cudaSuccess) { err = "deepseek41/tp2: full-graph ffn mix ev failed"; return false; }
        hc_pre_rms_norm(rv.x2, rv.coef_a, kHcCoef, wf(r, il, "ffn_norm.weight"), T, n, g_.rms_eps, rv.cur, rv.normed, rv.stream);
        const DevTensor* gate_t = m_.tp_tensor(r, il, "ffn_gate_inp.weight");
        if (!gate_t || !gate_t->ptr) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks router gate"; return false; }
        if (gate_t->type == 30)
            kernels::router_bf16(rv.normed, (const uint16_t*) gate_t->ptr, wf(r, il, "exp_probs_b.bias"), T, ra, rv.rlogits, rv.rids, rv.rw, rv.stream);
        else
            router(rv.normed, (const float*) gate_t->ptr, wf(r, il, "exp_probs_b.bias"), T, ra, rv.rlogits, rv.rids, rv.rw, rv.stream);
        if (r == 0) {
            copy_words(rv.rids, d_log_ + (size_t) il * (size_t) n_ids, n_ids, rv.stream);
            if (route_ && route_->needs_weights()) copy_words(rv.rw, route_->d_w_host, n_ids, rv.stream);
        }
        // Plan + ring doorbell BEFORE local/shared experts so PCIe DMAs and CPU misses overlap GPU compute.
        Ds41PlanV8Args pa{};
        pa.rids = rv.rids; pa.d_tab = d_tab_[r] + (size_t) il * (size_t) ne_;
        pa.d_mask = d_mask_[r] + (size_t) il * (size_t) ne_;
        pa.d_ring_tab = (r == 0) ? (d_ring_tab_ + (size_t) il * (size_t) ne_) : nullptr;
        pa.T = T; pa.K = k_; pa.n_expert = ne_; pa.layer = il;
        pa.grp_ptr = rp.grp_ptr; pa.grp_start = rp.grp_start; pa.n_groups = rp.n_groups;
        pa.ent_dst = rp.ent_dst; pa.ent_tok = rp.ent_tok; pa.ent_expert_ids = rp.ent_expert_ids;
        pa.d_ring_mask = (r == 0) ? d_ring_mask_ : nullptr;
        pa.ids_m = (r == 0) ? d_ids_m_ : nullptr;
        pa.x_src = (r == 0) ? rv.normed : nullptr; pa.x_host = (r == 0) ? d_x_host_ : nullptr; pa.x_width = n;
        pa.bell = (r == 0) ? d_bell_ : nullptr;
        pa.seq = (r == 0 || fg_bus_) ? d_seq_[r] : nullptr;
        pa.always_ring = fg_bus_;
        const auto run_ex = [&](const RankPlan& pl, float* dst_rows) {
            const kernels::PdlScope pdl(true);
            const kernels::Exl3ExpertDesc* ds = d_descs_[r] + (size_t) il * (size_t) ne_;
            if (mul1_)
                kernels::exl3_mul1_expert_grouped_v8_dev(n, g_.n_ff_exp, ds, pl.ent_expert_ids, pl.grp_ptr, pl.grp_start,
                                                         pl.n_groups, pl.ent_dst, pl.ent_tok, n_ids, n_ids, rv.normed,
                                                         rv.ex_scr, dst_rows, rv.stream, 0, g_.clamp_exp[(size_t) il]);
            else
                kernels::exl3_expert_grouped_v8_dev(n, g_.n_ff_exp, ds, pl.ent_expert_ids, pl.grp_ptr, pl.grp_start,
                                                    pl.n_groups, pl.ent_dst, pl.ent_tok, n_ids, n_ids, rv.normed,
                                                    rv.ex_scr, dst_rows, rv.stream, 0, g_.clamp_exp[(size_t) il]);
        };
        { const kernels::PdlScope no_pdl(false); ds41_plan_v8_kernel(pa, rv.stream); }
        run_ex(rp, rv.ex_rows);
        if (cudaStreamWaitEvent(rv.stream, rv.mix_ev[3], 0) != cudaSuccess) {
            err = "deepseek41/tp2: full-graph ffn mix join failed"; return false;
        }
        if (!tp2_launch_shared_expert(m_, r, il, T, split_shexp_, nf_local_, nf_full_, rv.normed, rv.sh_q1, rv.sh_q2,
                                      rv.sh_g, rv.sh_u, rv.sh_h, rv.sh_out, rv.stream, err))
            return false;
        if (fg_bus_) {
            const int slot = il & 1;
            const RankPlan& bp = bus_plan_[r];
            {
                const kernels::PdlScope no_pdl(false);
                ds41_doorbell_spin_plan(d_bus_bell_[r], d_seq_[r], d_bus_plan_ptr_[r][slot], bp.grp_ptr, bp.grp_start,
                                        bp.n_groups, bp.ent_dst, bp.ent_tok, bp.ent_expert_ids, d_bus_mask_[r], n_ids,
                                        m_.tp_dec(r), rv.stream, 8);
            }
            run_ex(bp, bus_rows_[r]);
        }
        Ds41MoeMergeArHcArgs ma{};
        ma.ex_rows = rv.ex_rows;
        ma.bus_rows = fg_bus_ ? bus_rows_[r] : nullptr;
        ma.d_bus_mask = fg_bus_ ? d_bus_mask_[r] : nullptr;
        ma.host_rows = (r == 0) ? d_host_rows_ : nullptr;
        ma.rw = rv.rw; ma.rids = rv.rids;
        ma.d_mask = d_mask_[r] + (size_t) il * (size_t) ne_;
        ma.d_ring_tab = (r == 0) ? (d_ring_tab_ + (size_t) il * (size_t) ne_) : nullptr;
        ma.sh_out = (r == 0 || split_shexp_) ? rv.sh_out : nullptr;
        ma.bell = (r == 0) ? d_bell_ : nullptr;
        ma.seq = (r == 0) ? d_seq_[0] : nullptr;
        ma.wait_bell_always = fg_bus_ && (r == 0);
        ma.abort_every = 8;
        ma.T = T; ma.K = k_; ma.n_expert = ne_;
        ma.x = rv.x2; ma.coef_post = rv.coef_f[il & 1]; ma.coef_post_stride = kHcCoef; ma.x_out = rv.x;
        if (fuse_next_attn(il, T)) {
            ma.coef_pre = rv.coef_f[il & 1]; ma.coef_pre_stride = kHcCoef;
            ma.norm_w = wf(r, il + 1, "attn_norm.weight"); ma.rms_eps = g_.rms_eps;
            ma.cur = rv.cur; ma.out_norm = rv.normed;
        }
        ma.row_ss = d_row_ss_[r]; ma.row_cnt = d_row_cnt_[r]; ma.wire = wire_;
        const kernels::PdlScope no_pdl(false);
        ds41_moe_merge_ar_hc(ma, m_.tp_dec(r), rv.stream);
        return true;
    }

    void build_bus_plan(int rank, int pairs, const int32_t* ids, const uint8_t* dropped, bool has_fetch, Ds41BusPlan& bp) const {
        for (int p = 0; p < pairs; ++p) {
            const int32_t e = ids[p];
            if (rank == 0) bp.pair_flag[p] = dropped[p] ? 2u : (has_fetch && e >= 0 && fp_.on_rank(0, e)) ? 1u : (has_fetch && e >= 0 && fp_.on_rank(1, e)) ? 2u : 0u;
            else bp.pair_flag[p] = (has_fetch && e >= 0 && fp_.on_rank(1, e)) ? 1u : 0u;
        }
        const int ng = has_fetch ? fp_.count(rank) : 0;
        bp.n_groups = ng;
        if (ng == 0) return;
        int16_t gof[kDs41TpMaxExperts];
        int32_t cnt[kDs41TpMaxPairs] = {}, fill[kDs41TpMaxPairs] = {}, acc = 0;
        for (int g = 0; g < ng; ++g) {
            gof[fp_.items[rank][(size_t) g].expert] = (int16_t) g;
            bp.grp_ptr[g] = (unsigned long long) (uintptr_t) fp_.items[rank][(size_t) g].dst;
        }
        for (int p = 0; p < pairs; ++p) if (bp.pair_flag[p] == 1u) ++cnt[gof[ids[p]]];
        for (int g = 0; g < ng; ++g) { bp.grp_start[g] = fill[g] = acc; acc += cnt[g]; }
        bp.grp_start[ng] = acc;
        for (int p = 0; p < pairs; ++p) {
            if (bp.pair_flag[p] == 1u) {
                const int32_t e = ids[p]; const int j = fill[gof[e]]++;
                bp.ent_dst[j] = p; bp.ent_tok[j] = p / k_; bp.ent_expert_ids[p] = e;
            } else bp.ent_expert_ids[p] = -1;
        }
    }

    void set_bell_err(const std::string& msg) {
        { std::lock_guard<std::mutex> lk(err_mu_); bell_err_ = msg; }
        bell_failed_.store(true, std::memory_order_release);
        set_all_aborts(1u);
    }

    std::string take_bell_err() {
        std::lock_guard<std::mutex> lk(err_mu_);
        return bell_err_.empty() ? std::string("deepseek41/tp2: doorbell CPU miss failed") : bell_err_;
    }

    void bus_watch_loop() {
        for (;;) {
            uint32_t ticket = 0; int slot = 0; bool rem[2] = {false, false};
            {
                std::unique_lock<std::mutex> lk(watch_mu_);
                watch_cv_.wait(lk, [&] {
                    return stop_.load(std::memory_order_acquire) || watch_pending_.load(std::memory_order_acquire);
                });
                if (stop_.load(std::memory_order_acquire)) return;
                ticket = watch_ticket_; slot = watch_slot_; rem[0] = watch_rem_[0]; rem[1] = watch_rem_[1];
            }
            while (rem[0] || rem[1]) {
                if (std::atomic_ref<uint32_t>(h_bell_->abort).load(std::memory_order_acquire) != 0u ||
                    stop_.load(std::memory_order_acquire))
                    break;
                for (int r = 0; r < 2; ++r) {
                    if (!rem[r]) continue;
                    const core::OnDevice d(rv_[r].dev);
                    const int b = ex_->query_fetch_busy(r, slot);
                    if (b == 0) {
                        std::atomic_ref<uint32_t>(h_bus_bell_[r]->done).store(ticket, std::memory_order_release);
                        rem[r] = false;
                    } else if (b < 0) {
                        set_bell_err("deepseek41/tp2: bus fetch query failed on GPU " + std::to_string(rv_[r].dev));
                        rem[0] = rem[1] = false; break;
                    }
                }
                if ((rem[0] || rem[1]) && cpu_done_.load(std::memory_order_acquire))
                    watch_saw_busy_.store(true, std::memory_order_relaxed);
                if (rem[0] || rem[1]) platform::cpu_relax();
            }
            {
                std::lock_guard<std::mutex> lk(watch_mu_);
                watch_pending_.store(false, std::memory_order_release);
            }
            watch_done_cv_.notify_all();
        }
    }

    void handle_doorbell_bus(int layer, int T, int pairs, uint32_t ticket) {
        const int slot = layer & 1;
        bool any_cpu = false;
        for (int p = 0; p < pairs; ++p) { ids_work_[p] = h_ids_m_[p]; any_cpu |= (ids_work_[p] >= 0); }
        if (route_ && any_cpu) route_->apply_doorbell(layer, T, k_, ne_, ids_work_.data(), route_->h_w, dropped_.data());
        else std::fill_n(dropped_.data(), pairs, (uint8_t) 0);
        const int n_fetch = any_cpu ? ex_->plan_fetch(layer, ids_work_.data(), T, fp_) : 0;
        const bool has_fetch = n_fetch > 0;
        for (int r = 0; r < 2; ++r)
            build_bus_plan(r, pairs, ids_work_.data(), dropped_.data(), has_fetch, *h_bus_plan_[r][slot]);
        bool has_dma[2] = {has_fetch && fp_.count(0) > 0, has_fetch && fp_.count(1) > 0};
        std::string err;
        for (int r = 0; r < 2; ++r) {
            if (has_dma[r]) {
                const core::OnDevice d(rv_[r].dev);
                if (!ex_->issue_fetch(r, fp_, slot, err)) { set_bell_err(err); return; }
            } else {
                std::atomic_ref<uint32_t>(h_bus_bell_[r]->done).store(ticket, std::memory_order_release);
            }
        }
        bool has_cpu = false;
        for (int p = 0; p < pairs; ++p) {
            if (has_fetch && ids_work_[p] >= 0 && fp_.fetched_any(ids_work_[p])) ids_work_[p] = -1;
            has_cpu |= (ids_work_[p] >= 0);
        }
        const bool need_watch = has_dma[0] || has_dma[1];
        if (need_watch) {
            cpu_done_.store(false, std::memory_order_release);
            watch_saw_busy_.store(false, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(watch_mu_);
                watch_ticket_ = ticket; watch_slot_ = slot; watch_rem_[0] = has_dma[0]; watch_rem_[1] = has_dma[1];
                watch_pending_.store(true, std::memory_order_release);
            }
            watch_cv_.notify_one();
        }
        if (has_cpu && !ex_->run_cpu_misses(layer, h_x_host_, ids_work_.data(), T, h_host_rows_, err)) set_bell_err(err);
        if (need_watch) {
            cpu_done_.store(true, std::memory_order_release);
            std::unique_lock<std::mutex> lk(watch_mu_);
            watch_done_cv_.wait(lk, [&] { return !watch_pending_.load(std::memory_order_acquire); });
            if (has_cpu && !bell_failed_.load(std::memory_order_acquire))
                ex_->update_bus_share(watch_saw_busy_.load(std::memory_order_relaxed));
        }
        layer_bus_[(size_t) layer] = n_fetch;
        if (!bell_failed_.load(std::memory_order_acquire))
            std::atomic_ref<uint32_t>(h_bell_->done).store(ticket, std::memory_order_release);
    }

    void doorbell_loop() {
        for (;;) {
            if (!active_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || active_.load(std::memory_order_acquire); });
                if (stop_.load(std::memory_order_acquire)) return;
            }
            in_flight_.store(true, std::memory_order_seq_cst);
            const uint32_t ring = std::atomic_ref<uint32_t>(h_bell_->ring).load(std::memory_order_acquire);
            if (ring == 0u) {
                in_flight_.store(false, std::memory_order_seq_cst);
                if (!active_.load(std::memory_order_seq_cst)) {
                    { std::lock_guard<std::mutex> lk(mu_); }
                    idle_cv_.notify_all();
                    continue;
                }
                if (stop_.load(std::memory_order_acquire)) return;
                platform::cpu_relax();
                continue;
            }
            const uint32_t ticket = std::atomic_ref<uint32_t>(h_bell_->ticket).load(std::memory_order_relaxed);
            // Clear ring before running CPU misses and before release-storing done=ticket so next layer cannot race.
            std::atomic_ref<uint32_t>(h_bell_->ring).store(0u, std::memory_order_relaxed);
            if (std::atomic_ref<uint32_t>(h_bell_->abort).load(std::memory_order_acquire) == 0u &&
                !stop_.load(std::memory_order_acquire)) {
                const int layer = (int) ((ring >> 8) & 0xffu);
                const int T = (int) ((ring >> 16) & 0xffffu);
                if (layer < 0 || layer >= nl_ || T < 1 || T > kDs41TpMaxT) {
                    set_bell_err("deepseek41/tp2: invalid doorbell geometry");
                } else if (fg_bus_) {
                    handle_doorbell_bus(layer, T, T * k_, ticket);
                } else {
                    const int pairs = T * k_;
                    std::copy_n(h_ids_m_, pairs, ids_work_.data());
                    if (route_) route_->apply_doorbell(layer, T, k_, ne_, ids_work_.data(), route_->h_w, dropped_.data());
                    for (int p = 0; p < pairs; ++p)
                        if (route_ && dropped_[(size_t) p])
                            std::memset(h_host_rows_ + (size_t) p * (size_t) width_, 0, (size_t) width_ * sizeof(float));
                    std::string err;
                    if (!ex_->run_cpu_misses(layer, h_x_host_, ids_work_.data(), T, h_host_rows_, err)) set_bell_err(err);
                    else std::atomic_ref<uint32_t>(h_bell_->done).store(ticket, std::memory_order_release);
                }
            }
            in_flight_.store(false, std::memory_order_seq_cst);
            if (!active_.load(std::memory_order_seq_cst)) {
                { std::lock_guard<std::mutex> lk(mu_); }
                idle_cv_.notify_all();
            }
        }
    }

    void set_idle() {
        { std::lock_guard<std::mutex> lk(mu_); active_.store(false, std::memory_order_release); }
        cv_.notify_all();
    }

    DsModel& m_; const Geometry& g_; DsTpExpertStore* ex_ = nullptr; Tp2RouteSkips* route_ = nullptr;
    Ds41WireFormat wire_ = Ds41WireFormat::F32; int ctx_ = 0; CacheFormat fmt_ = CacheFormat::Fp8;
    int local_heads_ = 0, local_groups_ = 0; bool split_shexp_ = false; int nf_local_ = 0, nf_full_ = 0;
    bool enabled_ = false, fg_bus_ = false, mul1_ = false;
    DsparkDrafter* drafter_ = nullptr; int drafter_card_ = 0, feat_first_ = -1, feat_last_ = -1;
    float *h_x_host_ = nullptr, *d_x_host_ = nullptr, *h_host_rows_ = nullptr, *d_host_rows_ = nullptr;
    int nl_ = 0, ne_ = 0, k_ = 0, width_ = 0;
    uint64_t synced_epoch_ = ~0ull, tick_ = 0;
    Tp2GraphRank rv_[2]; RankPlan plan_[2], bus_plan_[2];
    std::vector<Segment> segs_; std::vector<std::unique_ptr<Size>> sizes_; std::vector<void*> dev_allocs_[2];
    uint64_t *h_tab_[2] = {}, *d_tab_[2] = {}, *h_ring_tab_ = nullptr, *d_ring_tab_ = nullptr;
    uint8_t *h_mask_[2] = {}, *d_mask_[2] = {}, *d_bus_mask_[2] = {};
    kernels::Exl3ExpertDesc* d_descs_[2] = {};
    Ds41MoeBell *h_bell_ = nullptr, *d_bell_ = nullptr, *h_bus_bell_[2] = {}, *d_bus_bell_[2] = {};
    Ds41BusPlan *h_bus_plan_[2][2] = {}, *d_bus_plan_ptr_[2][2] = {};
    float *d_row_ss_[2] = {}, *bus_rows_[2] = {};
    uint32_t *d_row_cnt_[2] = {}, *d_seq_[2] = {}, *d_ring_mask_ = nullptr;
    int32_t *h_ids_m_ = nullptr, *d_ids_m_ = nullptr, *h_log_ = nullptr, *d_log_ = nullptr;
    cudaEvent_t log_ev_ = nullptr;
    DsTpExpertStore::FetchPlan fp_;
    std::vector<uint8_t> dropped_; std::vector<int32_t> ids_work_; std::vector<int64_t> layer_bus_;
    std::thread bell_thread_, bus_watch_thread_;
    std::mutex mu_, watch_mu_, err_mu_;
    std::condition_variable cv_, idle_cv_, watch_cv_, watch_done_cv_;
    std::atomic<bool> stop_{false}, active_{false}, in_flight_{false}, bell_failed_{false};
    std::atomic<bool> watch_pending_{false}, cpu_done_{false}, watch_saw_busy_{false};
    uint32_t watch_ticket_ = 0; int watch_slot_ = 0; bool watch_rem_[2] = {false, false};
    std::string bell_err_;
};

}  // namespace basalt::models::deepseek41
