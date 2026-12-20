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

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

bool Session::mtp_history_tp2(int rank, Work& w, int rows, const int32_t* staged_io, const float* h,
                              std::string& err, int mtp_slot, const int32_t* pos, cudaStream_t on) {
    const MtpWeights& mt = *m_.mtp(rank);
    const int E = g_.n_embd;
    const cudaStream_t st = on ? on : rank == 0 ? stream_ : r1_.stream;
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
    sdsa_keys_tp2(rank, w, mt.sdsa, mc, w.xa, rows, pos ? pos : w.io + w.R, true, false, st);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("TP=2 mtp_history rank ") + std::to_string(rank) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// W11: the history settle would run for the window's accepted rows, for every row: tokens w.io[0..rows) (the window's),
// positions pos0 - 1 + i (spec_pos_d_), states h_last then the window's taps (as settle's starts_hlast case).  It forks
// to the side stream after the window's graph, so the host's wait on the rank stream does not wait for it; the rank
// streams wait for spec_done_ev_ (join_spec_tp2) before anything reuses the window's scratch.
bool Session::spec_mtp_tp2(int rank, int rows, std::string& err) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    Work& w = rank == 0 ? w_ : r1_.w;
    const float* rtap = rank == 0 ? tap_ : r1_.tap;
    const float* rh_last = rank == 0 ? h_last_ : r1_.h_last;
    const size_t E = (size_t) g_.n_embd;
    auto emit = [&](std::string& er) -> bool {
        cudaMemcpyAsync(w.hn, rh_last, E * 4, cudaMemcpyDeviceToDevice, side);
        if (rows > 1) cudaMemcpyAsync(w.hn + E, rtap, (size_t) (rows - 1) * E * 4, cudaMemcpyDeviceToDevice, side);
        return mtp_history_tp2(rank, w, rows, nullptr, w.hn, er, -1, spec_pos_d_[rank], side);
    };
    auto& graphs = rank == 0 ? spec_graphs_ : r1_.spec_graphs;
    std::set<int>& direct = rank == 0 ? spec_direct_ : r1_.spec_direct;
    if (!graphs.count(rows) && !direct.count(rows)) {
        core::CapturedGraph gr;
        std::string ce;
        bool ok = gr.begin(side, ce);
        if (ok && !emit(ce)) { std::string ig; (void) gr.end(side, ig); ok = false; }
        if (ok && gr.end(side, ce)) graphs.emplace(rows, std::move(gr));
        else { (void) cudaGetLastError(); direct.insert(rows); }
    }
    cudaEventRecord(spec_fork_ev_[rank], st);
    cudaStreamWaitEvent(side, spec_fork_ev_[rank], 0);
    const auto g = graphs.find(rows);
    const bool ok = g != graphs.end() ? g->second.launch(side, err) : emit(err);
    cudaEventRecord(spec_done_ev_[rank], side);
    if (const cudaError_t ce = cudaGetLastError(); ok && ce != cudaSuccess) {
        err = std::string("TP=2 speculative MTP history: ") + cudaGetErrorString(ce);
        return false;
    }
    return ok;
}

void Session::join_spec_tp2() {
    if (!spec_pending_) return;
    m_.tp_worker().run_pair([&] { cudaStreamWaitEvent(stream_, spec_done_ev_[0], 0); },
                            [&] { cudaStreamWaitEvent(r1_.stream, spec_done_ev_[1], 0); });
    spec_pending_ = false;
}

void Session::draft_chain_tp2(int rank, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    Drafts& ds = rank == 0 ? ds_ : r1_.ds;
    Work& w = ds.w;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev, join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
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
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w,
                                     w.lat, LT, LT, E, 1, st);
        bk::router_select(w.rlog, mt.moe.bias, 1, ra, w.ids, w.rw, st);
        cudaEventRecord(fork_ev, st);
        cudaStreamWaitEvent(side, fork_ev, 0);
        {
            const bk::PdlScope pdl(true, true);
            moe_local_tp2(rank, w, mt.moe, 1, side);
        }
        cudaEventRecord(join_ev, side);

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

model::Result Session::draft_begin_tp2(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    // Audit C3: all dynamic spare rows live on Rank 1; draft_ctx_tp2 enqueues updates on stream_[1] before launch.
    m_.draft_ctx(nullptr, 0, anchor, stream_);

    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) n;
    enum class Mode { Replay, Direct, Capture };
    Mode mode = (ds_.graphs.count(key) && r1_.ds.graphs.count(key)) ? Mode::Replay
                : ds_nocapture_.count(key) != 0                     ? Mode::Direct
                                                                    : Mode::Capture;

    if (mode == Mode::Capture) {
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
                draft_chain_tp2(rank, n, keys);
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
        } else return {model::Status::Error, "mistral5: TP=2 drafter capture: " + (!cap0 ? e0 : e1)};
    }

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Drafts& ds = rank == 0 ? ds_ : r1_.ds;
        cudaMemcpyAsync(ds.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(ds.hin, rank == 0 ? h_last_ : r1_.h_last, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
        if (!m_.tp_gate().arrive(rank)) { er = "TP=2 drafter gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) { if (!ds.graphs.at(key).launch(st, er)) { m_.tp_abort_all(); return false; } }
            else draft_chain_tp2(rank, n, keys);
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        return cudaGetLastError() == cudaSuccess;
    };
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    if (!ok0 || !ok1) {
        std::string re; (void) m_.tp_recover_all(2000, re);
        return {model::Status::Error, "mistral5: TP=2 drafter: " + (!ok0 ? e0 : e1)};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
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
    join_spec_tp2();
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
