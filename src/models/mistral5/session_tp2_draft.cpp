// src/models/mistral5/session_tp2_draft.cpp - TP=2 MTP history, 50/50 sharded draft head chain, background table
// preparation behind draft execution, and TP=2 low-memory sleep/wake for Mistral 5.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

bool Session::mtp_history_tp2(int rank, Work& w, int rows, const int32_t* staged_io, const float* h,
                              std::string& err, int mtp_slot) {
    const MtpWeights& mt = *m_.mtp(rank);
    const int E = g_.n_embd;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    if (staged_io != nullptr) {
        cudaMemcpyAsync(w.io, staged_io, (size_t) 2 * w.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (mtp_slot >= 0) cudaEventRecord(mtp_io_ev_[rank][mtp_slot], st);
    }
    embed_rows(m_.embedding(), w.io, rows, E, w.xr, st);
    mtp_concat(w.xr, h, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, st);
    bk::native_quantize_q8_1(w.proj, w.xq, (int) mt.eh.K, rows, st);
    bk::native_mxfp8_mmvq(mt.eh.w, w.xq, w.xf, (int) mt.eh.K, (int) mt.eh.rows, rows, st);
    bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, st);
    sdsa_keys_tp2(rank, w, mt.sdsa, mc, w.xa, rows, w.io + w.R, true, false);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("TP=2 mtp_history rank ") + std::to_string(rank) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void Session::draft_chain_tp2(int rank, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    Drafts& ds = rank == 0 ? ds_ : r1_.ds;
    Work& w = ds.w;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const cudaEvent_t join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_mtp(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    const float eps = g_.rms_eps;
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes(head.rows) + 255) & ~(size_t) 255;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(ds.screen) + partial_off);

    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds.io + j;
        const int32_t* tok = ds.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, st);
        mtp_concat(w.xa, j == 0 ? ds.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds.cat, st);
        bk::native_quantize_q8_1(ds.cat, w.xq, (int) mt.eh.K, 1, st);
        bk::native_mxfp8_mmvq(mt.eh.w, w.xq, ds.x, (int) mt.eh.K, (int) mt.eh.rows, 1, st);

        bk::rms_norm_rows(ds.x, mt.moe.norm, 1, E, eps, w.xr, st);
        bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w,
                                     w.lat, LT, LT, E, 1, st);
        (void) moe_dispatch_tp2(rank, w, mt.moe, 1, false);   // every MTP expert on the cards: no ring, no log

        bk::rms_norm_rows(ds.x, mt.attn_norm, 1, E, eps, w.xa, st);
        sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, 1, pos, keys, w.upd, false);
        cudaStreamWaitEvent(st, join_ev, 0);

        // Single 1-CTA fused P2P all-reduce for BOTH sdsa.out (3072) AND moe_latent (768)!
        tp_mtp_sdsa_moe_ar(ds.x, w.upd, ds.res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E, LT,
                           mt.moe.lat_norm, eps, w.latn, sync, st);

        bk::rms_norm_rows(ds.res, mt.ffn_norm, 1, E, eps, w.xf, st);
        shared_expert_tp2(rank, w, mt.moe, w.xf, 1, w.upd, false);
        const int half_lt = LT / 2;
        bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, 1, st);
        // Second 1-CTA fused P2P all-reduce for sh_down + lat_up (3072)!
        tp_add_allreduce_f32(w.upd, w.routed, w.upd, E, sync, st);

        add(w.upd, ds.res, w.upd, E, st);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, st);

        // Both GPUs screen 50% of the subset draft vocab in parallel, then reduce the 16-byte partial over P2P
        // into identical (token_id, prob) on both ranks (cuts mx_screen_score_kernel time in half!).
        float* lp = ds.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, st);
        bk::mx_screen_top1_partial(m_.head_screen(rank), head.w, w.xq, E, head.rows, m_.draft_map(rank), ds.screen,
                                   partial, st);
        tp_draft_screen_reduce(partial, ds.io + kMaxDrafts + 1 + j, rank == 0 ? lp : nullptr, sync, st);
    }
}

// Draft-in-verify: the verify window's rows through the MTP block in one step on the window's scratch after its head, row
// i from (tap[i], pick[i]) at the window's position i, keyed for `keys` like the window. Rank 0's picks go to rank 1
// first. A row attends only to itself and the rows before it, so the MTP cache's rows up to the accepted one are the
// history's (each row's bits those of draft_chain_tp2's single row); the accepted row by exact match (tp_accept_row)
// leaves its state in ds.hin and its draft (token, probability) in div_d_, the drafter's first step after the window.
void Session::div_rows_tp2(int rank, Work& w, int rows, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    Drafts& ds = rank == 0 ? ds_ : r1_.ds;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const cudaEvent_t join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_dec(rank);   // the window's pair: its inbox holds rows x (E + LT)
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    const float eps = g_.rms_eps;
    int32_t* pick = rank == 0 ? pick_ : r1_.pick;
    int32_t* out = div_d_[rank];
    float *x = w.streams, *res = w.streams + (size_t) w.R * E;   // the window's streams are spent after its head
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes(head.rows) + 255) & ~(size_t) 255;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(ds.screen) + partial_off);

    tp_broadcast_i32(pick, sync, st, rows);
    embed_rows(m_.embedding(), pick, rows, E, w.xa, st);
    mtp_concat(w.xa, rank == 0 ? tap_ : r1_.tap, mt.enorm, mt.hnorm, eps, rows, E, w.proj, st);
    bk::native_quantize_q8_1(w.proj, w.xq, (int) mt.eh.K, rows, st);
    bk::native_mxfp8_mmvq(mt.eh.w, w.xq, x, (int) mt.eh.K, (int) mt.eh.rows, rows, st);
    bk::rms_norm_rows(x, mt.moe.norm, rows, E, eps, w.xr, st);
    bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w, w.lat,
                                 LT, LT, E, rows, st);
    (void) moe_dispatch_tp2(rank, w, mt.moe, rows, false);
    bk::rms_norm_rows(x, mt.attn_norm, rows, E, eps, w.xa, st);
    sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, rows, w.io + w.R, keys, w.upd, false);
    cudaStreamWaitEvent(st, join_ev, 0);
    tp_mtp_sdsa_moe_ar(x, w.upd, res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E, LT,
                       mt.moe.lat_norm, eps, w.latn, sync, st, rows);
    bk::rms_norm_rows(res, mt.ffn_norm, rows, E, eps, w.xf, st);
    shared_expert_tp2(rank, w, mt.moe, w.xf, rows, w.upd, false);
    const int half_lt = LT / 2;
    bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, rows, st);
    tp_add_allreduce_f32(w.upd, w.routed, w.upd, rows * E, sync, st);
    add(w.upd, res, w.upd, (int64_t) rows * E, st);
    bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, st);

    tp_accept_row(pick, w.io, rows, w.hn, E, ds.hin, out, st);
    bk::native_quantize_q8_1(ds.hin, w.xq, E, 1, st);
    bk::mx_screen_top1_partial(m_.head_screen(rank), head.w, w.xq, E, head.rows, m_.draft_map(rank), ds.screen, partial,
                               st);
    tp_draft_screen_reduce(partial, out + 1, reinterpret_cast<float*>(out + 2), sync, st);
}

bool Session::div_fits(int rows) const {
    const int64_t w = (int64_t) g_.n_embd + g_.n_latent;
    return m_.mtp(0) != nullptr && rows >= 1 && rows <= kRows && w <= 4096 && rows * w <= m_.tp_dec(0).max_f32_elems;
}

// A sampled window's MTP rows (its picks are drawn after its graph): both ranks' graph of div_rows_tp2 by (keys, rows).
bool Session::div_run_tp2(int rows, int64_t keys, std::string& err) {
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) rows;
    bool direct = div_nocapture_.count(key) != 0;
    if (!direct && !(div_graphs_.count(key) && r1_.div_graphs.count(key))) {
        if (div_graphs_.size() >= 8) {
            div_graphs_.clear();
            m_.tp_worker().run([&] { r1_.div_graphs.clear(); });
        }
        auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            try {
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                div_rows_tp2(rank, rank == 0 ? w_ : r1_.w, rows, keys);
                return gr.end(st, er);
            } catch (const std::exception& e) { er = e.what(); return false; }
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        if (cap0 && cap1) {
            div_graphs_.emplace(key, std::move(gr0));
            m_.tp_worker().run([&] { r1_.div_graphs.emplace(key, std::move(gr1)); });
        } else {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); });
            div_nocapture_.insert(key);
            direct = true;
        }
    }
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        if (!m_.tp_gate().arrive(rank)) { er = "TP=2 draft-in-verify gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (!direct) { if (!(rank == 0 ? div_graphs_ : r1_.div_graphs).at(key).launch(st, er)) { m_.tp_abort_all(); return false; } }
            else div_rows_tp2(rank, rank == 0 ? w_ : r1_.w, rows, keys);
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        return cudaGetLastError() == cudaSuccess;
    };
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    if (!ok0 || !ok1) {
        std::string re; (void) m_.tp_recover_all(2000, re);
        err = "TP=2 draft-in-verify: " + (!ok0 ? e0 : e1);
        return false;
    }
    return true;
}

bool Session::settle_job_tp2(int rank, std::string& er) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    Work& rw = rank == 0 ? w_ : r1_.w;
    const SettleJob& j = settle_job_;
    if (j.m > 0) {
        cudaMemcpyAsync(rw.io, j.io, (size_t) 2 * rw.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(mtp_io_ev_[rank][j.slot], st);
    }
    const bk::PdlScope pdl(true, true);
    return (rank == 0 ? settle_graphs_ : r1_.settle_graphs).at(j.key).launch(st, er);
}

model::Result Session::draft_begin_tp2(int32_t anchor, int64_t pos, int n) {
    // the settle's graphs go out in the drafter's hop to the ranks (BASALT_M5_TP_SETTLE_SPLIT=1: in their own, as before)
    static const bool split = [] { const char* e = std::getenv("BASALT_M5_TP_SETTLE_SPLIT"); return e && e[0] == '1'; }();
    settle_job_.armed = false;   // a job is this call's settle's alone
    settle_defer_ = !split;
    model::Result ready = draft_ready(pos, n);
    settle_defer_ = false;
    auto flush = [&]() -> bool {   // an armed settle with no drafter launch to carry it
        if (!settle_job_.armed) return true;
        settle_job_.armed = false;
        bool ok0 = false, ok1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { ok0 = settle_job_tp2(0, e0); }, [&] { ok1 = settle_job_tp2(1, e1); });
        if (ok0 && ok1) return true;
        std::string re; (void) m_.tp_recover_all(2000, re);
        return false;
    };
    if (!ready.ok() || n == 0) {
        div_ready_ = false;
        if (!flush()) return {model::Status::Error, "mistral5: TP=2 settle launch failed"};
        return ready;
    }
    // draft-in-verify: the window settled at pos made the first draft from the anchor's row (same inputs, same bits), so
    // the chain runs n - 1 steps from pos; else n steps from pos - 1 (its first writes the anchor's MTP row). Either way
    // the cache then holds every position before pos for the next window, if its first token is the anchor.
    const bool dv = div_ready_ && head_rows_ > 0 && pos == div_pos_ && anchor == div_anchor_ && mtp_next_ == pos - 1;
    div_ready_ = false;
    mtp_exact_ = pos, mtp_anchor_ = anchor;
    const int steps = dv ? n - 1 : n;
    std::string err;
    if (steps == 0 && !flush()) return {model::Status::Error, "mistral5: TP=2 settle launch failed"};
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - (dv ? 0 : 1) + j);
    ds_.io_h[kMaxDrafts] = dv ? div_tok_ : anchor;
    if (dv) ds_.io_h[kMaxDrafts + 1] = div_tok_, ds_.lp_h[0] = div_prob_;
    // Audit C3: all dynamic spare rows live on Rank 1; draft_ctx_tp2 enqueues updates on stream_[1] before launch.
    m_.draft_ctx(nullptr, 0, anchor, stream_);

    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) steps;
    enum class Mode { Replay, Direct, Capture };
    Mode mode = (ds_.graphs.count(key) && r1_.ds.graphs.count(key)) ? Mode::Replay
                : ds_nocapture_.count(key) != 0                     ? Mode::Direct
                                                                    : Mode::Capture;

    if (steps > 0 && mode == Mode::Capture) {
        if (ds_.graphs.size() >= 8) {
            bool pruned = false;
            for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();)
                if ((it->first >> 8) != (uint64_t) keys) { it = ds_.graphs.erase(it); pruned = true; } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = r1_.ds.graphs.begin(); it != r1_.ds.graphs.end();)
                        if ((it->first >> 8) != (uint64_t) keys) it = r1_.ds.graphs.erase(it); else ++it;
                });
        }
        auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            try {
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                draft_chain_tp2(rank, steps, keys);
                return gr.end(st, er);
            } catch (const std::exception& e) { er = e.what(); return false; }
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        if ((!cap0 && gr0.status() == cudaErrorMemoryAllocation) || (!cap1 && gr1.status() == cudaErrorMemoryAllocation)) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.ds.graphs.clear(); r1_.graphs.clear(); });
            ds_.graphs.clear(); graphs_.clear(); gr0 = {}; gr1 = {}; e0.clear(); e1.clear();
            m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        }
        if (cap0 && cap1) {
            ds_.graphs.emplace(key, std::move(gr0)); r1_.ds.graphs.emplace(key, std::move(gr1));
            mode = Mode::Replay;
        } else if ((!cap0 && gr0.status() == cudaErrorMemoryAllocation) ||
                   (!cap1 && gr1.status() == cudaErrorMemoryAllocation)) {
            (void) cudaGetLastError(); m_.tp_worker().run([&] { (void) cudaGetLastError(); });
            ds_nocapture_.insert(key); mode = Mode::Direct;
        } else {
            (void) flush();
            return {model::Status::Error, "mistral5: TP=2 drafter capture: " + (!cap0 ? e0 : e1)};
        }
    }

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Drafts& ds = rank == 0 ? ds_ : r1_.ds;
        if (settle_job_.armed && !settle_job_tp2(rank, er)) { m_.tp_abort_all(); return false; }   // before h_last_'s read
        cudaMemcpyAsync(ds.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, st);
        if (!dv) cudaMemcpyAsync(ds.hin, rank == 0 ? h_last_ : r1_.h_last, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
        if (!m_.tp_gate().arrive(rank)) { er = "TP=2 drafter gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) { if (!ds.graphs.at(key).launch(st, er)) { m_.tp_abort_all(); return false; } }
            else draft_chain_tp2(rank, steps, keys);
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        return cudaGetLastError() == cudaSuccess;
    };
    if (steps > 0) m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    settle_job_.armed = false;
    if (steps > 0 && (!ok0 || !ok1)) {
        std::string re; (void) m_.tp_recover_all(2000, re);
        return {model::Status::Error, "mistral5: TP=2 drafter: " + (!ok0 ? e0 : e1)};
    }
    const int d0 = dv ? 1 : 0;   // the first draft's slot when draft-in-verify made it
    if (steps > 0) {
        cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1 + d0, ds_.io + kMaxDrafts + 1, (size_t) steps * 4, cudaMemcpyDeviceToHost,
                        stream_);
        cudaMemcpyAsync(ds_.lp_h + (size_t) d0 * bk::kLogprobStride, ds_.lp, (size_t) steps * bk::kLogprobStride * 4,
                        cudaMemcpyDeviceToHost, stream_);
    }
    ds_.pending = n;
    // Overlap main-layer (0..27) expert table rebuild + copy-stream H2D completely behind the 450 us draft chain!
    if (!m_.tp_experts()->prepare_behind_draft(m_.tp_worker(), err)) {
        ds_.pending = 0;
        std::string re; (void) m_.tp_recover_all(2000, re);
        return {model::Status::Error, "mistral5: " + err};
    }
    return {};
}

model::Result Session::draft_end_tp2(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!m_.mtp(0)) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(stream_) == cudaSuccess; },
                            [&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        std::string re; (void) m_.tp_recover_all(2000, re); ds_.pending = 0;
        return {model::Status::Error, "mistral5: TP=2 drafter failed" + (re.empty() ? "" : ": " + re)};
    }
    if (std::string err; m_.tp_experts()->failed(err)) { ds_.pending = 0; return {model::Status::Error, "mistral5: TP=2 drafter: " + err}; }
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) ids[i] = ds_.io_h[kMaxDrafts + 1 + i], conf[i] = ds_.lp_h[(size_t) i * bk::kLogprobStride];
    ds_.pending = 0;
    return {};
}

model::Result Session::set_low_memory_tp2(bool low, int64_t& expert_slots) {
    std::string e;
    TpExpertStore* ex = m_.tp_experts();
    auto sync2 = [&] { m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); }); };
    sync2();
    if (!prompt_end(e) || !ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e)) return {model::Status::Error, "mistral5: " + e};
    sync2();
    if (low) ex->lend_all(m_.tp_worker());
    else { if (!ex->reclaim(m_.tp_worker(), e, true)) return {model::Status::Error, "mistral5: " + e}; ex->grow(m_.tp_worker()); }
    if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e)) return {model::Status::Error, "mistral5: " + e};
    sync2();
    expert_slots = ex->gpu_slots(-1);
    return {};
}

}  // namespace basalt::models::mistral5
