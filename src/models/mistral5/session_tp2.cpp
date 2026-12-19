// src/models/mistral5/session_tp2.cpp - 2-GPU Tensor Parallelism session lifecycle, KV/state management, decode windows
// with CUDA graphs + lazy vocab-sharded head gather, and TP=2 MTP drafting for Mistral 5.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

std::vector<uint64_t> tp_cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

struct TpOwn {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

struct TpBump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

template <class A>
void lay_tp_own(TpOwn& o, const Geometry& g, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * kRows * cc), o.rec_conv = f((int64_t) ng * kRows * cc), o.rec_ab = f((int64_t) ng * kRows * ab);
    o.tap = f(kRows * E), o.h_last = f(E);
    o.pick = (int32_t*) a(4 * 32);
}

template <class A>
void lay_tp_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);
}

uint64_t tp_fixed_bytes(const Geometry& g, bool mtp) {
    TpBump b;
    TpOwn o;
    lay_tp_own(o, g, b);
    if (mtp) {
        Drafts d;
        lay_tp_draft_own(d, b);
    }
    return b.at;
}

}  // namespace

bool Session::init_tp2(std::string& err) {
    stream_ = m_.stream(0), side_ = m_.side(0), fork_ev_ = m_.fork_ev(0), join_ev_ = m_.join_ev(0);
    r1_.stream = m_.stream(1), r1_.side = m_.side(1), r1_.fork_ev = m_.fork_ev(1), r1_.join_ev = m_.join_ev(1);
    w_ = m_.batch(0).solo, r1_.w = m_.batch(1).solo;
    const bool mtp = m_.mtp(0) != nullptr;
    const auto sizes = tp_cell_sizes(g_, m_.kv_fmt(), mtp);
    const uint64_t fixed_b = tp_fixed_bytes(g_, mtp);
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    lp_ = m_.batch(0).lp;

    auto init_kv_fixed = [&](int rank, core::PooledKv& pk, int64_t& cs, uint8_t*& cells, std::vector<SdsaCache>& caches,
                             SdsaCache& mtp_cache, Drafts& ds, float*& gs, float*& gs_win, float*& gconv, float*& rec_in,
                             float*& rec_conv, float*& rec_ab, float*& tap, float*& h_last, int32_t*& pick,
                             cudaEvent_t (&sev)[kStage], std::string& er) -> bool {
        for (cudaEvent_t& e : sev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { er = "cannot create stage event"; return false; }
        std::vector<void*> at;
        cs = pk.add_cells(sizes, m_.context(), at, er);
        if (cs == 0) return false;
        cells = (uint8_t*) *std::min_element(at.begin(), at.end());
        caches.assign((size_t) g_.sdsa_layers(), SdsaCache{});
        for (size_t i = 0; i < caches.size(); ++i) caches[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs};
        if (mtp) mtp_cache = SdsaCache{(uint8_t*) at[2 * caches.size()], (uint8_t*) at[2 * caches.size() + 1], KvFmt::Bf16, cs};
        uint8_t* fixed = (uint8_t*) pk.add_fixed(fixed_b, er);
        if (!fixed) return false;
        TpBump b{fixed, 0};
        TpOwn o;
        lay_tp_own(o, g_, b);
        if (mtp) {
            const Drafts& d = m_.batch(rank).draft;
            ds.w = d.w, ds.hin = d.hin, ds.cat = d.cat, ds.x = d.x, ds.res = d.res, ds.logits = d.logits,
            ds.lp_scr = d.lp_scr, ds.screen = d.screen;
            lay_tp_draft_own(ds, b);
        }
        gs = o.gs, gs_win = o.gs_win, gconv = o.gconv, rec_in = o.rec_in, rec_conv = o.rec_conv, rec_ab = o.rec_ab;
        tap = o.tap, h_last = o.h_last, pick = o.pick;
        return true;
    };

    // Audit C1: Rank 0 logits_ via cudaMalloc (not VMM PooledKv) so Rank 1 P2P writes into logits_ + r0 succeed.
    if (!init_kv_fixed(0, pk_, cs_, cells_, caches_, mtp_cache_, ds_, gs_, gs_win_, gconv_, rec_in_, rec_conv_, rec_ab_,
                       tap_, h_last_, pick_, stage_ev_, err))
        return false;
    bool ok0 = true;
    logits_ = (float*) alloc((size_t) kRows * (size_t) g_.n_vocab * sizeof(float), ok0);
    keep_d_[0] = (int32_t*) alloc(sizeof(int32_t), ok0);
    for (int s = 0; s < kStage; ++s)
        ok0 = ok0 && cudaEventCreateWithFlags(&mtp_io_ev_[0][s], cudaEventDisableTiming) == cudaSuccess;
    if (!ok0) { cudaGetLastError(); err = "out of VRAM for Rank 0 TP=2 logits"; return false; }

    bool ok1 = true;
    std::string e1;
    m_.tp_worker().run([&] {
        int64_t cs1 = 0;
        ok1 = init_kv_fixed(1, r1_.pk, cs1, r1_.cells, r1_.caches, r1_.mtp_cache, r1_.ds, r1_.gs, r1_.gs_win, r1_.gconv,
                            r1_.rec_in, r1_.rec_conv, r1_.rec_ab, r1_.tap, r1_.h_last, r1_.pick, r1_.stage_ev, e1);
        if (!ok1) return;
        bool mem_ok = true;
        r1_.logits = (float*) core::device_take(r1_.bufs, (size_t) kRows * (size_t) m_.head(1).rows * sizeof(float), mem_ok);
        keep_d_[1] = (int32_t*) core::device_take(r1_.bufs, sizeof(int32_t), mem_ok);
        for (int s = 0; s < kStage; ++s)
            mem_ok = mem_ok && cudaEventCreateWithFlags(&mtp_io_ev_[1][s], cudaEventDisableTiming) == cudaSuccess;
        if (!mem_ok) { cudaGetLastError(); e1 = "out of VRAM for Rank 1 TP=2 logits"; ok1 = false; }
    });
    if (!ok1) { err = e1; return false; }

    // Audit M3: ALL shared host staging buffers use cudaHostAllocPortable.
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) (kStage * 2 * kRows + 36 + kStage * 4 * kRows) * 4, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot pin TP=2 portable staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * kRows;
    static_assert(kStage <= 4, "keep_h_ staging slots");
    keep_h_ = pick_h_ + 32;
    mtp_io_h_ = keep_h_ + 4;
    *keep_h_ = 0;

    if (mtp) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin TP=2 portable drafter staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }

    if (m_.tp_link() == bk::TpLink::Host) {
        const size_t bytes = (size_t) kRows * (size_t) m_.head(1).rows * sizeof(float);
        if (cudaHostAlloc((void**) &r1_logits_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &r1_logits_dev0_, r1_logits_host_, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate mapped host logits staging for TpLink::Host";
            return false;
        }
        pinned_.push_back(r1_logits_host_);
        bool dp1_ok = false;
        m_.tp_worker().run([&] { dp1_ok = cudaHostGetDevicePointer((void**) &r1_logits_dev1_, r1_logits_host_, 0) == cudaSuccess; });
        if (!dp1_ok) { err = "cannot get Rank 1 device pointer for host logits staging"; return false; }
    }

    draws_.init(g_.n_vocab, [this](size_t bytes) { bool k = true; return alloc(bytes, k); });
    prompt_ = &m_.prompt();
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(stream_) == cudaSuccess; },
                            [&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1) {
        err = "TP=2 session setup sync failed";
        return false;
    }
    return true;
}

void Session::destroy_tp2() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (m_.tp_worker().active()) {
        m_.tp_worker().run([this] {
            if (r1_.stream) cudaStreamSynchronize(r1_.stream);
            if (backed_ > 0) r1_.pk.trim(0, m_.kv_pool(1));
            for (cudaEvent_t& e : r1_.stage_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : mtp_io_ev_[1])
                if (e) cudaEventDestroy(e);
            r1_.graphs.clear();
            r1_.ds.graphs.clear();
            for (void* p : r1_.bufs) cudaFree(p);
            r1_.bufs.clear();
        });
    }
    if (backed_ > 0) pk_.trim(0, m_.kv_pool(0));
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t& e : mtp_io_ev_[0])
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

// Audit C5: 2-rank transaction with rollback on refusal/failure so both ranks always back identical positions.
bool Session::ensure_tp2(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        core::SharedKvPool& pool = m_.kv_pool(r);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = (r == 0 ? pk_ : r1_.pk).growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "TP=2 KV pool has no room for " + std::to_string(positions) + " positions on rank " + std::to_string(r);
            return false;
        }
    }
    TpExpertStore* const ex = m_.tp_experts();
    const uint64_t floor = ex->free_floor();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool ok0 = false, ok1 = false, short0 = false, short1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair(
            [&] { ok0 = pk_.back(positions, m_.kv_pool(0), stream_, short0, e0, floor); },
            [&] { ok1 = r1_.pk.back(positions, m_.kv_pool(1), r1_.stream, short1, e1, floor); });
        if (ok0 && ok1) break;
        // Roll back whichever rank succeeded before retrying or refusing.
        if (ok0) pk_.trim(backed_, m_.kv_pool(0));
        if (ok1) m_.tp_worker().run([&] { r1_.pk.trim(backed_, m_.kv_pool(1)); });
        if (!pk_.usable() || !r1_.pk.usable()) {
            err = "TP=2 caches cannot grow to " + std::to_string(positions) + ": " + (!ok0 ? e0 : e1);
            return false;
        }
        if (ex->frozen() || attempt == 3) {
            if (lent) {
                std::string re;
                (void) ex->reclaim(m_.tp_worker(), re, true);
                (void) ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), re);
            }
            refused = true;
            err = "TP=2 caches cannot grow to " + std::to_string(positions) + ": " + (!ok0 ? e0 : e1);
            return false;
        }
        if (!prompt_end(err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
        // Audit H2: borrow only the minimal growth bytes first (with lent=true so reclaim restores); fall back to lend_all.
        if (attempt == 0 && ex->lend(pk_.growth(positions), r1_.pk.growth(positions), m_.tp_worker())) {
            lent = true;
        } else {
            if (lent) {
                std::string re;
                (void) ex->reclaim(m_.tp_worker(), re, false);
            }
            ex->lend_all(m_.tp_worker());
            lent = true;
            attempt = 2;
        }
        if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    }
    backed_ = positions;
    if (lent) {
        std::string re;
        if (!ex->reclaim(m_.tp_worker(), re, true))
            basalt::log::warn("basalt mistral5", "TP=2 expert reclaim kept partial copies: %s", re.c_str());
        if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    }
    return true;
}

void Session::kv_trim_tp2(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    m_.tp_worker().run_pair(
        [&] { cudaStreamSynchronize(stream_); pk_.trim(positions, m_.kv_pool(0)); },
        [&] { cudaStreamSynchronize(r1_.stream); r1_.pk.trim(positions, m_.kv_pool(1)); });
    backed_ = positions;
    if (positions == 0) stale_ = false;
}

bool Session::mtp_history_tp2(int rank, Work& w, int rows, const int32_t* staged_io, const float* h,
                              std::string& err, int mtp_slot) {
    const MtpWeights& mt = *m_.mtp(rank);
    const int E = g_.n_embd;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    // Caller pre-fills portable pinned `staged_io` ([2 * w.R]: tokens at 0, positions at w.R) before run_pair.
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

bool Session::settle_tp2(int64_t pos, std::string& err) {
    if (pos == 0) {
        win_rows_ = 0; mtp_next_ = 0;
        const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
        m_.tp_worker().run_pair(
            [&] { cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_); cudaMemsetAsync(gconv_, 0, conv_b, stream_); },
            [&] { cudaMemsetAsync(r1_.gs, 0, gs_floats_ * 4, r1_.stream); cudaMemsetAsync(r1_.gconv, 0, conv_b, r1_.stream); });
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    m_.tp_experts()->settle_rows(win_row0_, n);
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;
    // Stage MTP history tokens/positions into kStage-ring portable pinned mtp_io_h_ (zero blocking host wait).
    int mslot = -1;
    int32_t *mtp_io0 = nullptr, *mtp_io1 = nullptr;
    if (m_.mtp(0) && from < to) {
        mslot = (int) (mtp_stage_n_ % kStage);
        if (mtp_stage_n_ >= (uint64_t) kStage) {
            m_.tp_worker().run_pair([&] { core::window_sync::host_sync(mtp_io_ev_[0][mslot]); },
                                    [&] { core::window_sync::host_sync(mtp_io_ev_[1][mslot]); });
        }
        ++mtp_stage_n_;
        mtp_io0 = mtp_io_h_ + (size_t) mslot * 4 * kRows;
        mtp_io1 = mtp_io0 + 2 * kRows;
        if (from == win_pos_ - 1) {
            mtp_io0[0] = win_tok_[0];
            mtp_io0[kRows] = (int32_t) from;
            for (int64_t i = from + 1; i < to; ++i) {
                const int idx = (int) (i - (from + 1));
                mtp_io1[idx] = win_tok_[(size_t) (i + 1 - win_pos_)];
                mtp_io1[kRows + idx] = (int32_t) i;
            }
        } else {
            for (int64_t i = from; i < to; ++i) {
                const int idx = (int) (i - from);
                mtp_io1[idx] = win_tok_[(size_t) (i + 1 - win_pos_)];
                mtp_io1[kRows + idx] = (int32_t) i;
            }
        }
    }
    auto settle_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        float* rgs = rank == 0 ? gs_ : r1_.gs;
        float* rgs_win = rank == 0 ? gs_win_ : r1_.gs_win;
        float* rgconv = rank == 0 ? gconv_ : r1_.gconv;
        float* rrec_in = rank == 0 ? rec_in_ : r1_.rec_in;
        float* rrec_conv = rank == 0 ? rec_conv_ : r1_.rec_conv;
        float* rrec_ab = rank == 0 ? rec_ab_ : r1_.rec_ab;
        float* rtap = rank == 0 ? tap_ : r1_.tap;
        float* rh_last = rank == 0 ? h_last_ : r1_.h_last;
        Work& rw = rank == 0 ? w_ : r1_.w;
        Drafts& rds = rank == 0 ? ds_ : r1_.ds;
        if (n == win_rows_) {
            cudaMemcpyAsync(rgs, rgs_win, gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);
        } else {
            gdp_scan_layers(rrec_conv, (int64_t) kRows * cc, rrec_ab, (int64_t) kRows * abw, abw, rgs, (int64_t) sf,
                            g_.gdp_layers(), n, gs, st);
        }
        gdp_conv_commit(rrec_in, cc, (int64_t) kRows * cc, rgconv, g_.gdp_layers(), n, gs, st);
        if (m_.mtp(rank)) {
            if (from < to) {
                const float* h = rtap + (size_t) (from - win_pos_) * g_.n_embd;
                if (from == win_pos_ - 1) {
                    cudaMemcpyAsync(rds.w.hn, rh_last, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
                    if (!mtp_history_tp2(rank, rw, 1, mtp_io0, rds.w.hn, er, mslot)) return false;
                    if (to - from > 1 && !mtp_history_tp2(rank, rw, (int) (to - from - 1), mtp_io1, rtap, er, mslot))
                        return false;
                } else if (!mtp_history_tp2(rank, rw, (int) (to - from), mtp_io1, h, er, mslot)) {
                    return false;
                }
            }
            cudaMemcpyAsync(rh_last, rtap + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
        }
        return true;
    };
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = settle_rank(0, e0); }, [&] { ok1 = settle_rank(1, e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    if (m_.mtp(0)) mtp_next_ = to;
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

void Session::gdp_tp2(int rank, Work& w, const BlockWeights& b, int rows, bool window, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    if (!xq) bk::native_quantize_q8_1(w.xa, w.xq, (int) b.gdp.in.K, rows, st);
    bk::native_mxfp8_mmvq(b.gdp.in.w, w.xq, w.proj, (int) b.gdp.in.K, (int) b.gdp.in.rows, rows, st);
    float* rrec_ab = rank == 0 ? rec_ab_ : r1_.rec_ab;
    float* ab = window ? rrec_ab + (size_t) b.state * kRows * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();
    bk::bf16_gemv_fp32_mmvf_multi(w.xa, E, b.gdp.ab.w, ab, lab, E, abw, rows, st);
    float* rgs = rank == 0 ? gs_ : r1_.gs;
    float* rgs_win = rank == 0 ? gs_win_ : r1_.gs_win;
    float* rgconv = rank == 0 ? gconv_ : r1_.gconv;
    float* st_ptr = rgs + (size_t) b.state * sf;
    float* cst = rgconv + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        float* in = (rank == 0 ? rec_in_ : r1_.rec_in) + (size_t) b.state * kRows * cc;
        float* conv = (rank == 0 ? rec_conv_ : r1_.rec_conv) + (size_t) b.state * kRows * cc;
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, st);
        gdp_scan(conv, ab, abw, st_ptr, rgs_win + (size_t) b.state * sf, rows, s, w.go, st);
    } else {
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, st);
        gdp_gram(w.conv, ab, lab, rows, s, st);
        gdp_scan_prompt(w.conv, ab, lab, st_ptr, st_ptr, rows, s, w.go, st);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, w.xq, st);
    bk::native_mxfp8_mmvq(b.gdp.out.w, w.xq, w.upd, (int) b.gdp.out.K, (int) b.gdp.out.rows, rows, st);
}

void Session::sdsa_keys_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                            const int32_t* pos, bool keys_only, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) s.qkv.K, rows, st);
    bk::native_mxfp8_mmvq(s.qkv.w, w.xq, w.proj, (int) s.qkv.K, (int) s.qkv.rows, rows, st);
    bk::bf16_gemv_fp32_mmvf_multi(x, E, s.idx_kw.w, w.kw, kwr, E, kwr, rows, st);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, st);
        bk::native_quantize_q8_1(w.xln, w.xq, (int) s.idx_q.K, rows, st);
        bk::native_mxfp8_mmvq(s.idx_q.w, w.xq, w.iq, (int) s.idx_q.K, (int) s.idx_q.rows, rows, st);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, st);
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, H, head_scale, c, w.qf, w.qw, st);
}

void Session::sdsa_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                       const int32_t* pos, int64_t keys, float* out, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    sdsa_keys_tp2(rank, w, s, c, x, rows, pos, false, xq);
    const int64_t ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
    for (int r0 = 0; r0 < rows; r0 += pass) {
        const int n = std::min(pass, rows - r0);
        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, c, keys,
                   w.scores, keys, st);
        idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, w.top_scr, st);
        sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys,
                         w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, st);
    }
    bk::native_mxfp8_mmvq(s.out.w, w.xq, out, (int) s.out.K, (int) s.out.rows, rows, st);
}

void Session::shared_expert_tp2(int rank, Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) mw.sh_up.K, rows, st);
    bk::native_mxfp8_mmvq(mw.sh_up.w, w.xq, w.ffh, (int) mw.sh_up.K, (int) mw.sh_up.rows, rows, st);
    relu2_q8_1(w.ffh, w.ffh, w.xq, (int64_t) rows * mw.sh_up.rows, g_.clamp, st);
    bk::native_mxfp8_mmvq(mw.sh_down.w, w.xq, out, (int) mw.sh_down.K, (int) mw.sh_down.rows, rows, st);
}

void Session::moe_local_tp2(int rank, Work& w, const MoeWeights& mw, int rows, cudaStream_t st) {
    const int LT = g_.n_latent, k = g_.n_used;
    TpExpertStore& ex = *m_.tp_experts();
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, st);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(rank, mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, st);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs,
                              w.exq, w.ex_scr, w.ex_rows, st);
}

void Session::body_tp2(int rank, Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const cudaStream_t side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev;
    const cudaEvent_t join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const auto& caches = rank == 0 ? caches_ : r1_.caches;
    const bk::TpSync& sync = m_.tp_dec(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used, V = g_.n_vocab;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;

    const auto& blocks = m_.blocks(rank);
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    auto block_reads = [&](size_t idx, StreamRead (&rd)[2]) -> int {
        if (only_block >= 0 && idx >= end) return 0;
        if (idx >= blocks.size()) {
            rd[0] = {m_.readout(rank), m_.output_norm(rank), w.hn, nullptr};
            return 1;
        }
        const BlockWeights& nb = blocks[idx];
        if (nb.b.kind == Kind::Mlp) { rd[0] = {nb.ffn.read, nb.ffn_norm, w.xf, w.xq}; return 1; }
        if (nb.moe.layer >= 0) {
            rd[0] = {nb.moe.read, nb.moe.norm, w.xr, nullptr};
            rd[1] = {nb.attn.read, nb.attn_norm, w.xa, w.xq};
            return 2;
        }
        rd[0] = {nb.attn.read, nb.attn_norm, w.xa, w.xq};
        return 1;
    };
    {
        StreamRead rd[2];
        const int nr = block_reads(first, rd);
        if (nr > 0) stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, rd, nr, eps, rows, E, st);
    }

    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            bk::native_mxfp8_mmvq(b.up.w, w.xq, w.ffh, (int) b.up.K, (int) b.up.rows, rows, st);
            relu2_q8_1(w.ffh, w.ffh, w.xq, (int64_t) rows * b.up.rows, g_.clamp, st);
            bk::native_mxfp8_mmvq(b.down.w, w.xq, w.upd, (int) b.down.K, (int) b.down.rows, rows, st);
            StreamRead nrd[2];
            const int nn = block_reads(bi + 1, nrd);
            tp_ar_stream_step(w.streams, w.upd, nullptr, b.ffn.write, b.ffn.retain, g_.max_forget, nrd, nn, eps, rows,
                              E, sync, st);
            continue;
        }
        if (b.moe.layer >= 0) {
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale,
            ra.gate = bk::RouterGate::Sigmoid;
            // Overlap lat_down (side) with router_bf16 (st) — both read w.xr -> ring_r0 starts ~9 us earlier/layer!
            cudaEventRecord(fork_ev, st);
            cudaStreamWaitEvent(side, fork_ev, 0);
            bk::bf16_gemv_fp32_mmvf_multi(w.xr, E, b.moe.lat_down.w, w.lat, LT, E, LT, rows, side);
            bk::router_bf16(w.xr, b.moe.router.w, b.moe.bias, rows, ra, w.rlog, w.ids, w.rw, st);
            if (rank == 0 && tp_ex->off_card()) {
                cudaEventRecord(join_ev, side);
                cudaStreamWaitEvent(st, join_ev, 0);
                tp_ex->ring_r0(b.moe.layer, rows, w.lat, w.ids, st);
            }
            cudaEventRecord(fork_ev, st);
            cudaStreamWaitEvent(side, fork_ev, 0);
            if (rank == 0 && tp_ex->off_card()) tp_ex->log_ids_r0(b.moe.layer, rows, w.ids, side);
            {
                const bk::PdlScope pdl(true, true);
                moe_local_tp2(rank, w, b.moe, rows, side);
            }
            // Record done_ev on side stream right after moe_local (off critical path: eliminates 4.8 us x 28 barrier on st!).
            if (tp_ex->off_card()) tp_ex->mark_done(rank, b.moe.layer, side);
            cudaEventRecord(join_ev, side);
        }

        if (b.b.kind == Kind::Gdp) gdp_tp2(rank, w, b, rows, window, true);
        else sdsa_tp2(rank, w, b.sdsa, caches[(size_t) b.state], w.xa, rows, pos, keys, w.upd, true);

        if (b.moe.layer < 0) {
            StreamRead nrd[2];
            const int nn = block_reads(bi + 1, nrd);
            tp_ar_stream_step(w.streams, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nrd, nn, eps, rows,
                              E, sync, st);
            continue;
        }
        const StreamRead ffn_rd{b.ffn.read, b.ffn_norm, w.xf, w.xq};
        tp_ar_stream_step(w.streams, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, &ffn_rd, 1, eps, rows,
                          E, sync, st);
        shared_expert_tp2(rank, w, b.moe, w.xf, rows, w.upd, true);
        cudaStreamWaitEvent(st, join_ev, 0);
        // Fused CPU doorbell wait + host-row merge + latent combine + P2P all-reduce + RMSNorm -> w.latn [rows][LT]
        const auto db = (rank == 0 && tp_ex->off_card()) ? tp_ex->doorbell_r0() : TpExpertStore::DoorbellR0{};
        tp_latent_merge_allreduce_norm(w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, b.moe.layer), rows, k, LT,
                                       b.moe.lat_norm, eps, w.latn,
                                       db.bell ? tp_ex->ring_tab_r0(b.moe.layer) : nullptr, db.host_rows, db.bell,
                                       db.seq, sync, st);
        // K-split lat_up [E][LT/2] reading half of w.latn (stride LT), fused with sh_down + AR + next stream_step!
        const int half_lt = LT / 2;
        bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, b.moe.lat_up.w, w.routed, E, half_lt, E, rows, st);
        StreamRead nrd[2];
        const int nn = block_reads(bi + 1, nrd);
        tp_ar_stream_step(w.streams, w.upd, w.routed, b.ffn.write, b.ffn.retain, g_.max_forget, nrd, nn, eps, rows, E,
                          sync, st);
    }

    if (only_block >= 0) return;
    float* rtap = rank == 0 ? tap_ : r1_.tap;
    if (window) cudaMemcpyAsync(rtap, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st);
    if (head > 0) {
        const float* hx = w.hn + (size_t) (rows - head) * E;
        const int r0 = (int) m_.head(0).rows;
        const int r1 = (int) m_.head(1).rows;
        bk::native_quantize_q8_1(hx, w.xq, E, head, st);
        if (rank == 0) {
            bk::native_mxfp8_mmvq_strided(m_.head(0).w, w.xq, logits_, E, r0, V, head, st);
            bk::tp_head_finish(logits_, pick_, r1_logits_dev0_, keep_d_[0], head, r0, V, sync, st);
        } else {
            bk::native_mxfp8_mmvq(m_.head(1).w, w.xq, r1_.logits, E, r1, head, st);
            float* peer_dst = m_.tp_link() == bk::TpLink::P2P ? (logits_ + r0) : r1_logits_dev1_;
            const int ld_dst = m_.tp_link() == bk::TpLink::P2P ? V : r1;
            bk::tp_head_push(r1_.logits, peer_dst, keep_d_[1], head, r0, r1, ld_dst, sync, st);
        }
    }
}

bool Session::forward_tp2(const int32_t* tokens, int rows, int64_t pos0, int head, int keep_mode, std::string& err) {
    TpExpertStore* ex = m_.tp_experts();
    if (!ex->begin_window(stream_, r1_.stream, m_.tp_worker(), err)) return false;

    const int slot = (int) (stage_n_ % kStage);
    if (stage_n_ >= (uint64_t) kStage) {
        m_.tp_worker().run_pair([&] { core::window_sync::host_sync(stage_ev_[slot]); },
                                [&] { core::window_sync::host_sync(r1_.stage_ev[slot]); });
    }
    ++stage_n_;
    int32_t* io_slot = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io_slot[i] = tokens ? tokens[i] : 0;
        io_slot[w_.R + i] = (int32_t) (pos0 + i);
    }
    keep_h_[slot] = keep_mode;

    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;

    // Eagerly capture decode windows (head > 0) so struct/conv never run uncaptured when keys buckets advance;
    // keep one-shot direct skip only for prefill tail windows (head == 0) after lazy modules are warmed.
    const bool warmed = (rows == 1) ? tp_warmed_1_ : tp_warmed_multi_;
    enum class Mode { Replay, Direct, Capture };
    Mode mode = Mode::Capture;
    if (graphs_.count(key) && r1_.graphs.count(key)) mode = Mode::Replay;
    else if (nocapture_.count(key) != 0 || (head == 0 && warmed && direct_.insert(key).second)) mode = Mode::Direct;

    // Keep VRAM bounded at 64K context: prune graphs from older keys buckets and retry once on OOM before nocapture_.
    if (mode == Mode::Capture) {
        if (graphs_.size() >= 8) {
            bool pruned = false;
            for (auto it = graphs_.begin(); it != graphs_.end();)
                if ((it->first >> 16) != (uint64_t) keys) { it = graphs_.erase(it); pruned = true; } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = r1_.graphs.begin(); it != r1_.graphs.end();)
                        if ((it->first >> 16) != (uint64_t) keys) it = r1_.graphs.erase(it); else ++it;
                });
        }
        auto try_cap = [&](core::CapturedGraph& gr0, core::CapturedGraph& gr1, bool& cap0, bool& cap1, std::string& e0,
                           std::string& e1) {
            auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
                const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
                Work& w = rank == 0 ? w_ : r1_.w;
                try {
                    const bk::PdlScope pdl(true, true);
                    if (!gr.begin(st, er)) return false;
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                    body_tp2(rank, w, rows, head, keys, true);
                    return gr.end(st, er);
                } catch (const std::exception& e) { er = e.what(); return false; }
            };
            m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        try_cap(gr0, gr1, cap0, cap1, e0, e1);
        (rows == 1 ? tp_warmed_1_ : tp_warmed_multi_) = true;
        const auto is_oom = [&] {
            return (!cap0 && gr0.status() == cudaErrorMemoryAllocation) || (!cap1 && gr1.status() == cudaErrorMemoryAllocation);
        };
        if (!(cap0 && cap1) && is_oom() && !graphs_.empty()) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.graphs.clear(); });
            graphs_.clear();
            gr0 = {}; gr1 = {}; e0.clear(); e1.clear();
            try_cap(gr0, gr1, cap0, cap1, e0, e1);
        }
        if (cap0 && cap1) {
            graphs_.emplace(key, std::move(gr0));
            r1_.graphs.emplace(key, std::move(gr1));
            mode = Mode::Replay;
        } else if (is_oom()) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.graphs.clear(); });
            graphs_.clear();
            nocapture_.insert(key);
            mode = Mode::Direct;
        } else { err = !cap0 ? e0 : e1; return false; }
    }

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& w = rank == 0 ? w_ : r1_.w;
        cudaEvent_t& sev = rank == 0 ? stage_ev_[slot] : r1_.stage_ev[slot];
        cudaMemcpyAsync(w.io, io_slot, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, st);
        if (head > 0) cudaMemcpyAsync(keep_d_[rank], keep_h_ + slot, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(sev, st);
        if (!m_.tp_gate().arrive(rank)) { er = "TP=2 launch gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) {
                auto& gmap = rank == 0 ? graphs_ : r1_.graphs;
                if (!gmap.at(key).launch(st, er)) { m_.tp_abort_all(); return false; }
            } else {
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, rows, head, keys, true);
            }
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    // Audit C4: BOTH ranks have launched before issue_copies binds Rank 1 copy stream waits to done_ev[1][l]!
    ex->issue_copies(m_.tp_worker());
    ex->end_window_r0(rows, stream_);
    if (!ok0 || !ok1) {
        std::string re;
        (void) m_.tp_recover_all(2000, re);
        err = !ok0 ? e0 : e1;
        return false;
    }

    head_full_ = (head == 0 || keep_mode == 0);
    last_tp_greedy_ = (head > 0 && keep_mode == 1);
    win_pos_ = pos0, win_rows_ = rows, win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return !ex->failed(err);
}

// Audit H4: lazily re-gather Rank 1's half of logits_ after a greedy keep_d=1 fast-path window.
bool Session::ensure_full_logits_tp2(std::string& err) {
    if (head_full_ || head_rows_ <= 0) return true;
    const int r0 = (int) m_.head(0).rows, r1 = (int) m_.head(1).rows, V = g_.n_vocab, T = head_rows_;
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] {
            if (!m_.tp_gate().arrive(0)) return;
            bk::tp_wait_logits(m_.tp_dec(0), stream_);
            if (m_.tp_link() == bk::TpLink::Host)
                cudaMemcpy2DAsync(logits_ + r0, (size_t) V * 4, r1_logits_dev0_, (size_t) r1 * 4,
                                  (size_t) r1 * 4, (size_t) T, cudaMemcpyDeviceToDevice, stream_);
            ok0 = cudaStreamSynchronize(stream_) == cudaSuccess;
        },
        [&] {
            if (!m_.tp_gate().arrive(1)) return;
            float* peer_dst = m_.tp_link() == bk::TpLink::P2P ? (logits_ + r0) : r1_logits_dev1_;
            bk::tp_push_logits_f32(r1_.logits, peer_dst, T, r1, m_.tp_link() == bk::TpLink::P2P ? V : r1,
                                   m_.tp_dec(1), r1_.stream);
            ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess;
        });
    if (!ok0 || !ok1 || m_.tp_timed_out_any()) {
        std::string re;
        (void) m_.tp_recover_all(2000, re);
        err = "TP=2 lazy logit re-gather failed" + (re.empty() ? "" : ": " + re);
        return false;
    }
    head_full_ = true;
    return true;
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
        bk::router_bf16(w.xr, mt.moe.router.w, mt.moe.bias, 1, ra, w.rlog, w.ids, w.rw, st);
        bk::bf16_gemv_fp32_mmvf_multi(w.xr, E, mt.moe.lat_down.w, w.lat, LT, E, LT, 1, st);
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

        // Rank 0 runs 2-bit screen draft head (~125 MiB freed on GPU 1!) and broadcasts the 4-byte token pick to Rank 1.
        if (rank == 0) {
            const Mx8& head = m_.draft_head(0);
            float* lp = ds.lp + (size_t) j * bk::kLogprobStride;
            bk::native_quantize_q8_1(w.hn, w.xq, E, 1, st);
            bk::mx_screen_top1(m_.head_screen(0), head.w, w.xq, E, head.rows, m_.draft_map(0), ds.screen,
                               ds.io + kMaxDrafts + 1 + j, lp, nullptr, st);
        }
        if (j + 1 < n) tp_broadcast_i32(ds.io + kMaxDrafts + 1 + j, sync, st);
    }
}

model::Result Session::draft_begin_tp2(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    // Audit C3: Rank 0 owns the draft head & screen; enqueue updates on stream_ before draft_chain launches.
    // Do NOT call tp_experts()->begin_window() here: MTP layer 28 is immutable during decode, so verify-window
    // promotion copies on copy_st[0/1] overlap 100% behind draft_chain_tp2!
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
    if (!ok0 || !ok1) { std::string re; (void) m_.tp_recover_all(2000, re); return {model::Status::Error, "mistral5: TP=2 drafter: " + (!ok0 ? e0 : e1)}; }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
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
