// src/models/deepseek41/prompt_tp2.cpp - lockstep v1 TP=2 prompt prefill for DeepSeek-V4.1.
//
// Processes prompt tokens in lockstep sub-chunks of S <= kMaxT (16) tokens across both cards, reusing the exact
// validated decode kernels for attention, compression, indexing, owner-split routed experts, shared expert, Engram,
// and two FP32 all-reduces per layer so rings, compressed caches, and compressor state match sequential decode.
#include "models/deepseek41/session_tp2.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/models/deepseek41/tp_config.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/engram_tp2.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prompt_tp2_batch.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kPosStride = 4 * kMaxT, kMaxK = 8, kMaxPairs = kMaxT * kMaxK;
constexpr int kMaxPlanBuckets = 8, kMaxRateBuckets = 32, kRecoverWaitMs = 10000, kEngramStride = 256;
constexpr int32_t kIdPending = INT32_MIN;
constexpr int kMaxV8Words = 9 * kMaxPairs + 4;
constexpr size_t kMaxV8Bytes = (size_t) kMaxV8Words * sizeof(uint32_t);

struct WindowPlanLocal {
    unsigned long long ptr[kMaxPairs];
    int32_t start[kMaxPairs + 2], ng[4], dst[kMaxPairs], tok[kMaxPairs];
};
static_assert(sizeof(WindowPlanLocal) % 4 == 0, "WindowPlanLocal must be word-aligned");
static_assert(kMaxPairs <= kWindowRowPtrs, "sub-chunk pairs fit weighted_sum_window");
static_assert(kMaxV8Words <= kPutWordsWide, "packed v8 plan fits one wide put_words launch");

constexpr size_t kPlanSlotBytes =
    ((sizeof(WindowPlanLocal) > kMaxV8Bytes ? sizeof(WindowPlanLocal) : kMaxV8Bytes) + 255) & ~(size_t) 255;

int kv_source(int il) {
    int s = -1;
    for (int b : ctxp::kSplitCuts)
        if (b <= il) s = b;
    return s;
}
IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }
std::string cuda_err(const char* what, cudaError_t e) {
    return std::string("deepseek41/tp2: ") + what + ": " + cudaGetErrorString(e);
}

struct RankBufs {
    std::vector<void*> allocs, host_allocs;
    std::shared_ptr<void> iws_hold;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr;
    float *ffn_partial = nullptr, *ffn_sum = nullptr, *sh_out = nullptr;
    float *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr, *rlogits = nullptr, *rw = nullptr;
    int32_t *ids = nullptr, *idx_ids = nullptr, *idx_idn = nullptr, *cand = nullptr, *cand_n = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *iws = nullptr;
    float *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr, *oa = nullptr, *mws = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr;
    void *sh_q1 = nullptr, *sh_q2 = nullptr;
    float *zero_row = nullptr, *ex_xf32 = nullptr, *ex_rows = nullptr, *ekv = nullptr;
    void *ex_xq = nullptr, *ex_scr = nullptr, *ex_plan = nullptr, *eq8 = nullptr;
    std::vector<float*> d_erow;
    int32_t *h_pos = nullptr, *h_ids = nullptr, *d_ids_host = nullptr;
    uint32_t *h_join = nullptr, *d_join = nullptr, join_seq = 0;
    // Rank 0 only: mapped activations and double-buffered CPU miss outputs.
    float *h_x = nullptr, *d_x_host = nullptr, *h_rows[2] = {nullptr, nullptr}, *d_rows[2] = {nullptr, nullptr};
    cudaEvent_t rows_done_ev[2] = {nullptr, nullptr};
    bool rows_ev_live[2] = {false, false};

    template <class P>
    bool dev(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(P)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        allocs.push_back(v);
        p = static_cast<P*>(v);
        return true;
    }
    bool dev_bytes(void*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        allocs.push_back(v);
        p = v;
        return true;
    }
    template <class P>
    bool host(P*& p, size_t count, unsigned flags) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, count * sizeof(P), flags) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        host_allocs.push_back(v);
        p = static_cast<P*>(v);
        return true;
    }
};

struct SubCoord {
    std::atomic<bool> failed{false};
    std::vector<std::atomic<uint8_t>> eng_ready;
    std::string err[kTpRanks];
    bool ok[kTpRanks] = {false, false};
    explicit SubCoord(size_t n_eng) : eng_ready(n_eng) {
        for (auto& f : eng_ready) f.store(0, std::memory_order_relaxed);
    }
};

class Tp2PrefillImpl final : public Tp2Prefill {
public:
    Tp2PrefillImpl(DsModel& m, const Tp2RankCtx ctx[2], int cap)
        : m_(m), g_(m.geo()), cap_(cap), fmt_(m.cache_format()) {
        ctx_[0] = ctx[0];
        ctx_[1] = ctx[1];
    }
    ~Tp2PrefillImpl() override { cleanup(); }

    bool init(std::string& err) {
        if (!m_.tp2() || !m_.tp_experts()) { err = "deepseek41/tp2: model is not loaded in tensor mode"; return false; }
        if (g_.n_layers <= 0 || g_.n_embd != kAttnEmbd || g_.n_head != kAttnHeads || g_.head_dim != kAttnHeadDim ||
            g_.n_used <= 0 || g_.n_used > kMaxK || g_.n_expert <= 0 || g_.n_expert > core::ExpertTier::kMaxK ||
            cap_ <= 0 || cap_ > kMaxT || cap_ * g_.n_used > kWindowRowPtrs) {
            err = "deepseek41/tp2: unsupported model/sub-chunk geometry for lockstep prefill"; return false;
        }
        if ((int) g_.compress_ratio.size() < g_.n_layers || (int) g_.clamp_exp.size() < g_.n_layers ||
            (int) g_.clamp_shexp.size() < g_.n_layers || (int) m_.pack().experts.size() < g_.n_layers) {
            err = "deepseek41/tp2: model per-layer metadata is incomplete"; return false;
        }
        if ((g_.n_embd & 3) != 0 || !m_.tp_dec(0).valid() || !m_.tp_dec(1).valid() ||
            m_.tp_dec(0).max_f32_elems < 4 || m_.tp_dec(1).max_f32_elems < 4) {
            err = "deepseek41/tp2: invalid TP=2 decode sync pair"; return false;
        }
        const DsTpShardInfo& sh = m_.tp_shard();
        local_heads_ = sh.split_attn ? sh.local_heads : g_.n_head;
        local_groups_ = sh.split_attn ? sh.local_groups : kAttnGroups;
        split_shexp_ = sh.split_shexp;
        local_shexp_ff_ = sh.local_shexp_ff;
        const int full_shexp = g_.n_ff_exp * std::max(g_.n_shared, 1);
        if (local_heads_ <= 0 || local_heads_ > kAttnHeads || (local_heads_ % 16) != 0 || local_groups_ <= 0 ||
            local_groups_ > kAttnGroups || local_heads_ * kAttnHeadDim != local_groups_ * kAttnGroupIn ||
            local_shexp_ff_ <= 0 || (!split_shexp_ && local_shexp_ff_ != full_shexp)) {
            err = "deepseek41/tp2: invalid attention or shared-expert shard configuration"; return false;
        }
        for (int r = 0; r < kTpRanks; ++r) {
            const Tp2RankCtx& c = ctx_[r];
            if (c.dev != m_.tp_device(r) || !c.stream || !c.ring || !c.comp_kv || !c.comp_ik || !c.st_kv || !c.st_sc ||
                !c.cws_l || !c.freq[0] || !c.freq[1] || !c.rope || !c.dpos || (int) c.ring->size() < g_.n_layers ||
                (int) c.comp_kv->size() < g_.n_layers || (int) c.comp_ik->size() < g_.n_layers ||
                (int) c.st_kv->size() < g_.n_layers || (int) c.st_sc->size() < g_.n_layers ||
                (int) c.cws_l->size() < g_.n_layers) {
                err = "deepseek41/tp2: incomplete Tp2RankCtx for rank " + std::to_string(r); return false;
            }
            for (int il = 0; il < g_.n_layers; ++il) {
                const bool need_comp = g_.compress_ratio[(size_t) il] && kv_source(il) == il;
                if (!(*c.ring)[(size_t) il] || (need_comp && (!(*c.comp_kv)[(size_t) il] ||
                    !(*c.comp_ik)[(size_t) il] || !(*c.st_kv)[(size_t) il] || !(*c.st_sc)[(size_t) il] ||
                    !(*c.cws_l)[(size_t) il]))) {
                    err = "deepseek41/tp2: missing cache state on rank " + std::to_string(r) +
                          " layer " + std::to_string(il); return false;
                }
            }
        }
        for (int il = 0; il < g_.n_layers; ++il) {
            const ExpertLayer& el = m_.pack().experts[(size_t) il];
            const bool ex = layer_is_exl3(el);
            has_exl3_ = has_exl3_ || ex;
            has_gguf_ = has_gguf_ || !ex;
            has_v8_ = has_v8_ || el.has_per_expert();
        }
        drafter_rank_ = (m_.tiers().drafter_device == m_.tp_device(1)) ? 1 : 0;
        const EngramInfo& en = m_.pack().engram;
        has_engram_ = en.present && !en.layers.empty();
        if (has_engram_) {
            if (en.hash.n_gram < 1 || en.hash.n_gram > 9 || en.hash.n_cols() <= 0 || en.row_values != kEngramStride ||
                en.row_bytes == 0) {
                err = "deepseek41/tp2: invalid Engram table metadata"; return false;
            }
            engram_at0_ = std::find(en.layers.begin(), en.layers.end(), 0) != en.layers.end();
        }
        const int64_t ctx_len = m_.context();
        if (ctx_len <= 0 || ctx_len > INT32_MAX - 1) { err = "deepseek41/tp2: invalid context length"; return false; }
        ctx_len_ = (int) ctx_len;

        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        {
            core::OnDevice here(ctx_[0].dev);
            if (cudaHostAlloc((void**) &h_emb_, C * n * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError(); err = "deepseek41/tp2: out of pinned memory for prefill embeddings"; return false;
            }
            if (has_engram_) {
                const size_t n_cols = (size_t) en.hash.n_cols(), n_eng = en.layers.size();
                eids_.resize(C * n_cols); erows_.resize(C * n_cols); eraw_.resize(n_eng);
                h_erow_.assign(n_eng, nullptr); eread_.assign(n_eng, {});
                for (size_t k = 0; k < n_eng; ++k) {
                    eraw_[k].resize(C * n_cols * (size_t) en.row_bytes);
                    if (cudaHostAlloc((void**) &h_erow_[k], C * n_cols * kEngramStride * sizeof(float),
                                      cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                        (void) cudaGetLastError(); err = "deepseek41/tp2: out of pinned memory for Engram rows"; return false;
                    }
                }
            }
        }
        for (int r = 0; r < kTpRanks; ++r) {
            lk_[r].resize((size_t) g_.n_layers);
            bool ok = false; std::string rerr;
            on_rank(r, [&] { ok = init_rank(r, rerr); });
            if (!ok) { err = rerr.empty() ? "deepseek41/tp2: failed to initialize prefill buffers" : rerr; return false; }
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
             const model::PrefillCallbacks& callbacks) override {
        if (n < 0 || pos0 < 0 || (n > 0 && !tokens)) { err = "deepseek41/tp2: invalid prefill arguments"; return false; }
        if (pos0 + n > ctx_len_) {
            err = "deepseek41/tp2: prefill exceeds context (" + std::to_string(ctx_len_) + " tokens)";
            return false;
        }
        if (pos0 == 0) hist.clear();
        if ((int64_t) hist.size() != pos0) { err = "deepseek41/tp2: positions must be consecutive from 0"; return false; }
        if (n == 0) return true;
        if (!ensure_positions_both(pos0 + n, err)) return false;
        if (pos0 == 0 && !reset_compressor_both(err)) return false;
        if (n >= tp2_batch::kFastMinTokens && tp2_batch::fast_prefill_enabled()) {
            bool fell_back = false;
            if (tp2_batch::run_fast_tp2(m_, ctx_, layer_tap, drafter_rank_, local_heads_, local_groups_, split_shexp_,
                                        local_shexp_ff_, ctx_len_, has_engram_, tokens, n, pos0, hist,
                                        callbacks, fell_back, err)) return true;
            if (!fell_back) return false;
        }

        const EngramInfo& en = m_.pack().engram;
        const size_t n_embd = (size_t) g_.n_embd;
        for (int off = 0; off < n; off += cap_) {
            if (callbacks.stop && callbacks.stop()) break;
            const int S = std::min(cap_, n - off);
            const int64_t pos = pos0 + off;
            for (int t = 0; t < S; ++t)
                if (!m_.embedding_row(tokens[off + t], h_emb_ + (size_t) t * n_embd, err)) return false;
            struct CloseEngram {
                Tp2PrefillImpl* self;
                ~CloseEngram() { self->finish_engram_reads(); }
            } close_eng{this};
            if (has_engram_) {
                const size_t n_cols = (size_t) en.hash.n_cols();
                const int np = en.hash.n_gram - 1;
                int32_t prev[8] = {0};
                for (int j = 0; j < np; ++j) {
                    const int64_t q = pos - np + j;
                    prev[j] = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
                }
                for (size_t k = 0; k < en.layers.size(); ++k) {
                    engram_hash(en.hash, (int) k, tokens + off, S, pos, pos == 0 ? nullptr : prev, eids_.data());
                    for (size_t i = 0; i < (size_t) S * n_cols; ++i) erows_[i] = (uint32_t) eids_[i];
                    eread_[k] = m_.engram_reader().issue(erows_.data(), (size_t) S * n_cols, eraw_[k].data());
                }
            }
            for (int r = 0; r < kTpRanks; ++r) stage_host_pos(r, pos, S);
            // Snapshot ownership once per layer before launching both ranks; no promote/lend/reclaim during prefill.
            for (int il = 0; il < g_.n_layers; ++il) {
                for (int r = 0; r < kTpRanks; ++r) {
                    DsTpExpertStore::LayerLookup& lk = lk_[r][(size_t) il];
                    m_.tp_experts()->snapshot_layer(r, il, lk);
                    if ((int) lk.is_local.size() < g_.n_expert || (int) lk.is_cpu.size() < g_.n_expert ||
                        (int) lk.dev_ptr.size() < g_.n_expert) {
                        err = "deepseek41/tp2: incomplete expert snapshot at layer " + std::to_string(il);
                        return false;
                    }
                }
            }
            SubCoord coord(has_engram_ ? en.layers.size() : 0);
            m_.tp_worker().run_pair([&] { coord.ok[0] = run_rank_sub(0, S, coord); },
                                    [&] { coord.ok[1] = run_rank_sub(1, S, coord); });
            if (!coord.ok[0] || !coord.ok[1]) {
                std::string rec_err;
                recover_after_error(rec_err);
                err = !coord.ok[0] && !coord.err[0].empty() ? coord.err[0]
                    : !coord.ok[1] && !coord.err[1].empty() ? coord.err[1]
                    : "deepseek41/tp2: lockstep prefill failed";
                if (!rec_err.empty()) err += " (recovery failed: " + rec_err + ")";
                return false;
            }
            hist.insert(hist.end(), tokens + off, tokens + off + S);
            if (callbacks.progress) callbacks.progress(off + S);
        }
        return true;
    }

private:
    template <class F>
    void on_rank(int r, F&& fn) const {
        if (r == 0) { core::OnDevice here(ctx_[0].dev); fn(); }
        else m_.tp_worker().run([&] { core::OnDevice here(ctx_[1].dev); fn(); });
    }
    const float* wf(int r, int il, const char* s) const {
        const DevTensor* t = m_.tp_tensor(r, il, s);
        return t ? static_cast<const float*>(t->ptr) : nullptr;
    }

    bool init_rank(int r, std::string& err) {
        RankBufs& rb = rb_[r];
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_, K = (size_t) g_.n_used, routed = C * K;
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        const size_t xq_b = std::max<size_t>(
            {kernels::native_q8_1_bytes(kAttnEmbd, cap_), attn_out_scratch_bytes(cap_, local_groups_), size_t(1) << 16});
        const size_t xq2_b = std::max<size_t>(q_path_scratch_bytes(cap_), size_t(1) << 16);
        const size_t q_elems = C * (size_t) local_heads_ * (size_t) kAttnHeadDim;
        const size_t ex_scr_b = std::max(
            kernels::native_expert_scratch_bytes((int64_t) routed, g_.n_ff_exp),
            has_exl3_ ? kernels::exl3_expert_scratch_bytes((int64_t) routed, (int64_t) n, g_.n_ff_exp) : size_t(0));
        const size_t plan_b = (size_t) (has_v8_ ? kMaxPlanBuckets : 1) * kPlanSlotBytes;
        bool ok = rb.dev(rb.x, C * kHcMult * n) && rb.dev(rb.x2, C * kHcMult * n) && rb.dev(rb.cur, C * n) &&
                  rb.dev(rb.normed, C * n) && rb.dev(rb.attn_out, C * n) && rb.dev(rb.ffn_partial, C * n) &&
                  rb.dev(rb.ffn_sum, C * n) && rb.dev(rb.coef_a, C * kHcCoef) && rb.dev(rb.coef_f[0], C * kHcCoef) &&
                  rb.dev(rb.coef_f[1], C * kHcCoef) && rb.dev(rb.hc_ws, hc_mixes_workspace_floats(cap_)) &&
                  rb.dev(rb.rlogits, C * (size_t) g_.n_expert) && rb.dev(rb.rw, routed) && rb.dev(rb.ids, routed) &&
                  rb.dev_bytes(rb.xq, xq_b) && rb.dev_bytes(rb.xq2, xq2_b) && rb.dev(rb.kvraw, C * kLatent) &&
                  rb.dev(rb.qr, C * kAttnQRank) && rb.dev(rb.q, q_elems) && rb.dev(rb.attn, q_elems) &&
                  rb.dev(rb.oa, attn_out_scratch_floats(cap_, local_groups_)) &&
                  rb.dev(rb.mws, sparse_mqa_workspace_floats(kMaxT, kTopK) + 64) &&
                  rb.dev(rb.idx_ids, C * kTopK) && rb.dev(rb.idx_idn, C) && rb.dev(rb.cand, C * kMaxCandBlocks) &&
                  rb.dev(rb.cand_n, C) && rb.dev(rb.zero_row, n) &&
                  (!has_gguf_ || rb.dev_bytes(rb.ex_xq, kernels::native_q8_1_bytes((int) n, cap_))) &&
                  (!has_exl3_ || rb.dev(rb.ex_xf32, C * n)) && rb.dev_bytes(rb.ex_scr, ex_scr_b) &&
                  rb.dev(rb.ex_rows, routed * n) && rb.dev_bytes(rb.ex_plan, plan_b);
        if (ok && (r == 0 || split_shexp_)) {
            const size_t nf = (size_t) local_shexp_ff_;
            ok = rb.dev(rb.sh_out, C * n) && rb.dev(rb.sh_g, C * nf) && rb.dev(rb.sh_u, C * nf) &&
                 rb.dev(rb.sh_h, C * nf) && rb.dev_bytes(rb.sh_q1, kernels::native_q8_1_bytes(kAttnEmbd, cap_)) &&
                 rb.dev_bytes(rb.sh_q2, kernels::native_q8_1_bytes((int) nf, cap_));
        }
        if (ok) {
            std::shared_ptr<void>& shared_iws = m_.decode_iws(r);
            if (shared_iws) { rb.iws_hold = shared_iws; rb.iws = shared_iws.get(); }
            else ok = rb.dev_bytes(rb.iws, indexer_workspace_bytes(ctx_len_ + 1));
        }
        if (ok && has_engram_) {
            const int in = m_.pack().engram.hash.n_cols() * kEngramStride;
            const size_t eq8_b = std::max<size_t>(kernels::native_q8_1_bytes(in, std::min(cap_, 8)), size_t(1) << 16);
            ok = rb.dev(rb.ekv, C * 5 * n) && rb.dev_bytes(rb.eq8, eq8_b);
            rb.d_erow.assign(h_erow_.size(), nullptr);
            for (size_t k = 0; ok && k < h_erow_.size(); ++k)
                ok = cudaHostGetDevicePointer((void**) &rb.d_erow[k], h_erow_[k], 0) == cudaSuccess;
        }
        if (ok) {
            ok = rb.host(rb.h_pos, (size_t) g_.n_layers * kPosStride, cudaHostAllocPortable) &&
                 rb.host(rb.h_ids, routed, kMapped) && rb.host(rb.h_join, 16, kMapped) &&
                 cudaHostGetDevicePointer((void**) &rb.d_ids_host, rb.h_ids, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &rb.d_join, rb.h_join, 0) == cudaSuccess;
        }
        if (ok && r == 0) {
            ok = rb.host(rb.h_x, C * n, kMapped) &&
                 cudaHostGetDevicePointer((void**) &rb.d_x_host, rb.h_x, 0) == cudaSuccess;
            for (int b = 0; ok && b < 2; ++b) {
                cudaEvent_t ev = nullptr;
                ok = rb.host(rb.h_rows[b], routed * n, kMapped) &&
                     cudaHostGetDevicePointer((void**) &rb.d_rows[b], rb.h_rows[b], 0) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                rb.rows_done_ev[b] = ok ? ev : nullptr;
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            err = "deepseek41/tp2: out of memory allocating prefill buffers on rank " + std::to_string(r);
            return false;
        }
        if (cudaMemset(rb.zero_row, 0, n * sizeof(float)) != cudaSuccess ||
            cudaMemset(rb.idx_ids, 0xff, C * kTopK * sizeof(int32_t)) != cudaSuccess) {
            err = cuda_err("initializing rank scratch", cudaGetLastError());
            return false;
        }
        std::fill(rb.h_ids, rb.h_ids + routed, kIdPending);
        *rb.h_join = 0;
        return true;
    }

    void cleanup() noexcept {
        finish_engram_reads();
        for (int r = 0; r < kTpRanks; ++r) {
            RankBufs& rb = rb_[r];
            if (rb.allocs.empty() && rb.host_allocs.empty() && !rb.iws_hold &&
                !rb.rows_done_ev[0] && !rb.rows_done_ev[1]) continue;
            on_rank(r, [&] {
                if (ctx_[r].stream) (void) cudaStreamSynchronize(ctx_[r].stream);
                for (int b = 0; b < 2; ++b) {
                    if (rb.rows_done_ev[b]) {
                        if (rb.rows_ev_live[b]) (void) cudaEventSynchronize(rb.rows_done_ev[b]);
                        (void) cudaEventDestroy(rb.rows_done_ev[b]);
                        rb.rows_done_ev[b] = nullptr;
                        rb.rows_ev_live[b] = false;
                    }
                }
                rb.iws_hold.reset();
                rb.iws = nullptr;
                for (void* p : rb.allocs) (void) cudaFree(p);
                rb.allocs.clear();
                for (void* p : rb.host_allocs) (void) cudaFreeHost(p);
                rb.host_allocs.clear();
            });
        }
        if (h_emb_ || !h_erow_.empty()) {
            core::OnDevice here(ctx_[0].dev);
            for (float*& p : h_erow_) { if (p) (void) cudaFreeHost(p); p = nullptr; }
            h_erow_.clear();
            if (h_emb_) { (void) cudaFreeHost(h_emb_); h_emb_ = nullptr; }
        }
    }

    void finish_engram_reads() noexcept {
        std::string ignored;
        for (ngram::PleReader::Ticket& t : eread_) {
            if (t.id) { (void) m_.engram_reader().collect(t, ignored); t = {}; }
        }
    }

    bool ensure_positions_both(int64_t positions, std::string& err) {
        if (ctx_[0].ensure_positions && !ctx_[0].ensure_positions(positions, err)) return false;
        bool ok1 = true;
        std::string err1;
        on_rank(1, [&] { if (ctx_[1].ensure_positions) ok1 = ctx_[1].ensure_positions(positions, err1); });
        if (!ok1) { err = err1.empty() ? "deepseek41/tp2: rank 1 ensure_positions failed" : err1; return false; }
        return true;
    }

    bool reset_compressor_both(std::string& err) {
        bool ok[kTpRanks] = {true, true};
        std::string rerr[kTpRanks];
        const auto reset_r = [&](int r) {
            for (int il = 0; il < g_.n_layers; ++il) {
                if (!g_.compress_ratio[(size_t) il] || kv_source(il) != il) continue;
                const size_t b = (size_t) g_.compress_ratio[(size_t) il] * kLatent * sizeof(float);
                cudaError_t ce = cudaMemsetAsync((*ctx_[r].st_kv)[(size_t) il], 0, b, ctx_[r].stream);
                if (ce == cudaSuccess) ce = cudaMemsetAsync((*ctx_[r].st_sc)[(size_t) il], 0, b, ctx_[r].stream);
                if (ce != cudaSuccess) { rerr[r] = cuda_err("reset compressor state", ce); ok[r] = false; return; }
            }
        };
        on_rank(0, [&] { reset_r(0); });
        on_rank(1, [&] { reset_r(1); });
        if (!ok[0] || !ok[1]) { err = !ok[0] ? rerr[0] : rerr[1]; return false; }
        return true;
    }

    void stage_host_pos(int r, int64_t pos0, int S) {
        for (int il = 0; il < g_.n_layers; ++il) {
            const int ratio = g_.compress_ratio[(size_t) il];
            int32_t* h = rb_[r].h_pos + (size_t) il * kPosStride;
            for (int t = 0; t < S; ++t) {
                const int32_t p32 = (int32_t) (pos0 + t), start = std::max<int32_t>(0, p32 - (kWindow - 1));
                h[t] = p32;
                h[kMaxT + t] = start;
                h[2 * kMaxT + t] = p32 - start + 1;
                h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
            }
        }
    }

    void abort_sub(int r, SubCoord& coord) noexcept {
        coord.failed.store(true, std::memory_order_release);
        m_.tp_gate().abort();
        kernels::tp_sync_abort(m_.tp_dec(r));
    }

    void recover_after_error(std::string& err) noexcept {
        m_.tp_gate().abort();
        kernels::tp_sync_abort(m_.tp_dec(0));
        std::string sync_err;
        if (!kernels::tp_sync_recover(&m_.tp_dec(0), kRecoverWaitMs, sync_err)) { err = sync_err; return; }
        for (int r = 0; r < kTpRanks; ++r) {
            on_rank(r, [&] {
                rb_[r].rows_ev_live[0] = rb_[r].rows_ev_live[1] = false;
                if (rb_[r].h_ids) std::fill(rb_[r].h_ids, rb_[r].h_ids + (size_t) cap_ * (size_t) g_.n_used, kIdPending);
            });
        }
        m_.tp_gate().reset();
    }

    bool run_rank_sub(int r, int S, SubCoord& coord) {
        core::OnDevice here(ctx_[r].dev);
        kernels::PdlScope no_pdl(false);
        std::string& err = coord.err[r];
        RankBufs& rb = rb_[r];
        cudaStream_t st = ctx_[r].stream;
        const size_t n = (size_t) g_.n_embd;
        const auto fail = [&](const std::string& msg) {
            if (err.empty()) err = msg;
            abort_sub(r, coord);
            return false;
        };
        if (!m_.tp_gate().arrive(r)) return fail("deepseek41/tp2: launch gate aborted");
        cudaError_t ce = cudaMemcpyAsync(ctx_[r].dpos, rb.h_pos, (size_t) g_.n_layers * kPosStride * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) return fail(cuda_err("dpos H2D", ce));
        ce = cudaMemcpyAsync(rb.cur, h_emb_, (size_t) S * n * sizeof(float), cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) return fail(cuda_err("embeddings H2D", ce));
        broadcast_streams(rb.cur, rb.x, S, (int) n, st);

        const HcArgs hca{(int) n, 1e-20f, g_.hc_eps, g_.sinkhorn_iters};
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;

        for (int il = 0; il < g_.n_layers; ++il) {
            if (coord.failed.load(std::memory_order_acquire)) return false;
            if (has_engram_ && !run_engram(r, il, S, coord, st, err)) return fail(err);
            if (layer_tap && r == drafter_rank_) layer_tap(il, rb.x, S, st);

            const float* pre_prev = il > 0 ? rb.coef_f[(il - 1) & 1] : nullptr;
            float* coef_f = rb.coef_f[il & 1];
            const float *ha_fn = wf(r, il, "hc_attn_fn.weight"), *ha_sc = wf(r, il, "hc_attn_scale.weight"),
                        *ha_bs = wf(r, il, "hc_attn_base.weight"), *anorm = wf(r, il, "attn_norm.weight"),
                        *hf_fn = wf(r, il, "hc_ffn_fn.weight"), *hf_sc = wf(r, il, "hc_ffn_scale.weight"),
                        *hf_bs = wf(r, il, "hc_ffn_base.weight"), *fnorm = wf(r, il, "ffn_norm.weight");
            const DevTensor* r_w = m_.tp_tensor(r, il, "ffn_gate_inp.weight");
            if (!ha_fn || !ha_sc || !ha_bs || !anorm || !hf_fn || !hf_sc || !hf_bs || !fnorm || !r_w)
                return fail("deepseek41/tp2: missing layer " + std::to_string(il) + " norm/mHC/router weights");

            hc_mixes(rb.x, ha_fn, ha_sc, ha_bs, S, hca, rb.hc_ws, rb.coef_a, st);
            if (pre_prev) {
                hc_pre_rms_norm(rb.x, pre_prev, kHcCoef, anorm, S, (int) n, g_.rms_eps, rb.cur, rb.normed, st);
            } else {
                if (engram_at0_) {
                    ce = cudaMemcpy2DAsync(rb.cur, n * sizeof(float), rb.x, kHcMult * n * sizeof(float),
                                           n * sizeof(float), (size_t) S, cudaMemcpyDeviceToDevice, st);
                    if (ce != cudaSuccess) return fail(cuda_err("layer 0 engram stream-0 copy", ce));
                }
                rms_norm(rb.cur, anorm, S, (int) n, g_.rms_eps, rb.normed, st);
            }
            if (!run_attention(r, il, S, st, err)) return fail(err);
            kernels::tp_allreduce_f32(rb.attn_out, rb.attn_out, S * (int) n, m_.tp_dec(r), st);
            { kernels::PdlScope p(false); hc_post(rb.attn_out, rb.x, rb.coef_a, kHcCoef, S, (int) n, rb.x2, st); }

            hc_mixes(rb.x2, hf_fn, hf_sc, hf_bs, S, hca, rb.hc_ws, coef_f, st);
            hc_pre_rms_norm(rb.x2, rb.coef_a, kHcCoef, fnorm, S, (int) n, g_.rms_eps, rb.cur, rb.normed, st);
            route_rows(*r_w, rb.normed, wf(r, il, "exp_probs_b.bias"), S, ra, rb.rlogits, rb.ids, rb.rw, st);
            if (!run_ffn(r, il, S, coord, st, err)) return fail(err);
            kernels::tp_allreduce_f32(rb.ffn_partial, rb.ffn_sum, S * (int) n, m_.tp_dec(r), st);
            { kernels::PdlScope p(false); hc_post(rb.ffn_sum, rb.x2, coef_f, kHcCoef, S, (int) n, rb.x, st); }
        }
        ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) return fail(cuda_err("sub-chunk stream sync", ce));
        ce = cudaGetLastError();
        if (ce != cudaSuccess) return fail(cuda_err("sub-chunk CUDA error", ce));
        if (kernels::tp_sync_timed_out(m_.tp_dec(r))) return fail("deepseek41/tp2: all-reduce timed out or aborted");
        return true;
    }

    bool run_engram(int r, int il, int S, SubCoord& coord, cudaStream_t st, std::string& err) {
        const EngramInfo& en = m_.pack().engram;
        const size_t n = (size_t) g_.n_embd;
        const int n_cols = en.hash.n_cols(), in = n_cols * kEngramStride;
        RankBufs& rb = rb_[r];
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            if (r == 0) {
                if (eread_[k].id && !m_.engram_reader().collect(eread_[k], err)) return false;
                eread_[k] = {};
                const size_t nr = (size_t) S * (size_t) n_cols;
                for (size_t i = 0; i < nr; ++i)
                    engram_row_f32(en.type, en.row_values, eraw_[k].data() + i * (size_t) en.row_bytes,
                                   h_erow_[k] + i * kEngramStride);
                coord.eng_ready[k].store(1, std::memory_order_release);
            } else {
                for (uint32_t spins = 0; coord.eng_ready[k].load(std::memory_order_acquire) == 0; ++spins) {
                    if (coord.failed.load(std::memory_order_acquire)) {
                        err = "deepseek41/tp2: aborted waiting for Engram rows";
                        return false;
                    }
                    platform::cpu_relax();
                    if ((spins & 4095u) == 4095u) std::this_thread::yield();
                }
            }
            const DevTensor* kvw = m_.tp_tensor(r, il, "engram_kv.weight");
            const DevTensor* gw = m_.tp_tensor(r, il, "engram_gate.weight");
            if (!kvw || !gw) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks Engram tensors"; return false; }
            for (int t0 = 0; t0 < S; t0 += 8)
                if (!tp2_engram_dense(*kvw, r, rb.d_erow[k] + (size_t) t0 * (size_t) in, rb.eq8, rb.ekv + (size_t) t0 * 5 * n,
                                      in, (int) (5 * n), std::min(8, S - t0), st, err)) return false;
            if (!tp2_engram_join(m_, r, *kvw, rb.ekv, (int) (5 * n), S, st, err)) return false;
            engram_apply(rb.ekv, static_cast<const float*>(gw->ptr), nullptr, S, EngramArgs{(int) n, 1e-20f}, rb.x, st);
        }
        return true;
    }

    bool run_attention(int r, int il, int S, cudaStream_t st, std::string& err) {
        RankBufs& rb = rb_[r];
        const Tp2RankCtx& ctx = ctx_[r];
        const int ratio = g_.compress_ratio[(size_t) il], kind = ratio ? 1 : 0;
        const int32_t* dp = ctx.dpos + (size_t) il * kPosStride;
        const auto W = [&](const char* s) { return m_.tp_tensor(r, il, s); };
        const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                        *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"),
                        *oa = W("attn_output_a.weight"), *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
        if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
            err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        kernels::native_quantize_q8_1(rb.normed, rb.xq, kAttnEmbd, S, st);
        kernels::native_mmvq(wkv->type, wkv->ptr, rb.xq, rb.kvraw, kAttnEmbd, kLatent, S, st);
        kv_window(rb.kvraw, static_cast<const float*>(kvn->ptr), dp, S, g_.rms_eps, ctx.freq[kind], nullptr,
                  (*ctx.ring)[(size_t) il], fmt_, st);

        const int ks = ratio ? kv_source(il) : -1;
        const bool indexing = ratio && index_source(il) == il;
        IndexerArgs ia;
        if (ratio && ks == il) {
            const DevTensor *wc = W("attn_compressor_kv.weight"), *cn = W("attn_compressor_norm.weight"),
                            *wg = ratio == 2 ? W("attn_compressor_gate.weight") : nullptr,
                            *ik = W("indexer.attn_k.weight"), *ikn = W("indexer.k_norm.weight");
            if (!wc || !cn || (ratio == 2 && !wg)) {
                err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            CompressArgs ca;
            ca.ratio = ratio; ca.format = fmt_; ca.rms_eps = g_.rms_eps; ca.n_embd = kAttnEmbd;
            ca.w_kv = static_cast<const uint16_t*>(wc->ptr);
            ca.w_gate = wg ? static_cast<const uint16_t*>(wg->ptr) : nullptr;
            ca.norm_w = static_cast<const float*>(cn->ptr);
            ca.w_idx_k = ik ? static_cast<const uint16_t*>(ik->ptr) : nullptr;
            ca.idx_k_norm_w = ikn ? static_cast<const float*>(ikn->ptr) : nullptr;
            ca.rope_freq = ctx.freq[1];
            ca.state_kv = (*ctx.st_kv)[(size_t) il]; ca.state_score = (*ctx.st_sc)[(size_t) il];
            ca.comp_kv = (*ctx.comp_kv)[(size_t) il]; ca.comp_ik = (*ctx.comp_ik)[(size_t) il];
            compress_window(ca, rb.normed, dp, S, (*ctx.cws_l)[(size_t) il], st);
            compress_window_commit(ca, dp, S, (*ctx.cws_l)[(size_t) il], st);
        }
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks indexer tensors"; return false; }
            ia.mode = index_mode(il); ia.ratio = ratio; ia.format = fmt_; ia.n_embd = kAttnEmbd;
            ia.n_comp = ctx_len_ / ratio + 1;
            ia.w_q = static_cast<const uint16_t*>(iqb->ptr); ia.w_proj = static_cast<const uint16_t*>(ipj->ptr);
            ia.rope_freq = ctx.freq[1]; ia.comp_ik = (*ctx.comp_ik)[(size_t) ks];
            ia.cand_ids = rb.cand; ia.cand_n = rb.cand_n; ia.out_ids = rb.idx_ids; ia.out_n = rb.idx_idn;
            indexer_weights(ia, rb.normed, S, rb.iws, st);
        }
        const QPathWeights qw{qa->ptr, qa->type, static_cast<const float*>(qan->ptr), qb->ptr, qb->type, g_.rms_eps};
        q_latent(rb.xq, qw, S, rb.qr, rb.xq2, st);
        if (indexing) indexer_rank(ia, rb.qr, dp, S, rb.iws, st);
        q_heads(qw, S, dp, ctx.rope[kind], rb.xq2, rb.q, st, local_heads_);

        MqaArgs a;
        a.n_tokens = S; a.q = rb.q; a.win = (*ctx.ring)[(size_t) il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots; a.win_start = dp + kMaxT; a.win_n = dp + 2 * kMaxT;
        if (ratio) {
            a.comp = (*ctx.comp_kv)[(size_t) ks];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = rb.idx_ids; a.n_sel = kTopK; a.comp_limit = dp + 3 * kMaxT;
        }
        a.sinks = static_cast<const float*>(sk->ptr); a.pos = dp; a.rope = ctx.rope[kind];
        a.out = rb.attn; a.n_heads = local_heads_;
        sparse_mqa(a, rb.mws, st);
        attn_out(rb.attn, AttnOutWeights{oa->ptr, oa->type, ob->ptr, ob->type}, S, rb.xq, rb.oa, rb.attn_out, st,
                 local_groups_);
        return true;
    }

    bool run_shared(int r, int il, int S, cudaStream_t st, std::string& err) {
        RankBufs& rb = rb_[r];
        const DevTensor *gt = m_.tp_tensor(r, il, "ffn_gate_shexp.weight"),
                        *up = m_.tp_tensor(r, il, "ffn_up_shexp.weight"),
                        *dn = m_.tp_tensor(r, il, "ffn_down_shexp.weight");
        if (!gt || !up || !dn) {
            err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks shared expert tensors";
            return false;
        }
        const int nf = local_shexp_ff_;
        kernels::native_quantize_q8_1(rb.normed, rb.sh_q1, kAttnEmbd, S, st);
        if (gt->type == 46 && up->type == 46) {
            kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, rb.sh_q1, rb.sh_g, rb.sh_u, kAttnEmbd, nf, S, st);
        } else {
            kernels::native_mmvq(gt->type, gt->ptr, rb.sh_q1, rb.sh_g, kAttnEmbd, nf, S, st);
            kernels::native_mmvq(up->type, up->ptr, rb.sh_q1, rb.sh_u, kAttnEmbd, nf, S, st);
        }
        kernels::swiglu_clamped(rb.sh_g, rb.sh_u, g_.clamp_shexp[(size_t) il], rb.sh_h, 1, (int64_t) nf * S,
                                (int64_t) nf * S, st);
        kernels::native_quantize_q8_1(rb.sh_h, rb.sh_q2, nf, S, st);
        kernels::native_mmvq(dn->type, dn->ptr, rb.sh_q2, rb.sh_out, nf, kAttnEmbd, S, st);
        return true;
    }

    bool await_ids(int r, cudaStream_t st, int n_ids, const SubCoord& coord, std::string& err) {
        RankBufs& rb = rb_[r];
        (void) cudaStreamQuery(st);
        const volatile int32_t* ids = rb.h_ids;
        {
            core::window_sync::HostSpin spin;
            for (int s = 0; s < (1 << 22); ++s) {
                if (coord.failed.load(std::memory_order_acquire)) {
                    err = "deepseek41/tp2: aborted while waiting for router ids";
                    return false;
                }
                bool all = true;
                for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
                if (all) { std::atomic_thread_fence(std::memory_order_acquire); return true; }
                platform::cpu_relax();
            }
        }
        const cudaError_t ce = core::window_sync::host_sync(st);
        if (ce != cudaSuccess) { err = cuda_err("await_ids stream sync", ce); return false; }
        if (coord.failed.load(std::memory_order_acquire)) {
            err = "deepseek41/tp2: aborted while waiting for router ids";
            return false;
        }
        for (int k = 0; k < n_ids; ++k)
            if (rb.h_ids[k] == kIdPending) { err = "deepseek41/tp2: router ids were not published"; return false; }
        return true;
    }

    bool dispatch_exl3_v8(int r, int il, const ExpertLayer& el, const DsTpExpertStore::LayerLookup& lk,
                          const int32_t* uniq, int nu, const int32_t* start, const int32_t* tok,
                          const int32_t* row, cudaStream_t st, std::string& err) {
        RankBufs& rb = rb_[r];
        const int n = g_.n_embd;
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        unsigned long long ptr[kMaxPairs];
        int32_t gstart[kMaxPairs + 1], dst[kMaxPairs], tok_i[kMaxPairs], gu_t[kMaxPairs], d_t[kMaxPairs];
        uint32_t vec_off[kMaxPairs], dn_off[kMaxPairs];
        size_t up_off[kMaxPairs];
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            const int32_t e = uniq[i];
            if (e < 0 || !lk.is_local[(size_t) e]) continue;
            if (!lk.dev_ptr[(size_t) e]) {
                err = "deepseek41/tp2: missing local expert on rank " + std::to_string(r) +
                      " layer " + std::to_string(il) + " expert " + std::to_string(e);
                return false;
            }
            const int gt = el.gu_type_of(e), dt = el.d_type_of(e);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev_ptr[(size_t) e];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t[ng] = gt; d_t[ng] = dt; up_off[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) { dst[ne] = row[j]; tok_i[ne] = tok[j]; ++ne; }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[kMaxPairs], d_idx[kMaxPairs];
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[kMaxPairs] = {}, ddone[kMaxPairs] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) { err = "deepseek41/tp2: too many STQ gate/up rates"; return false; }
                const int t = gu_t[g0], off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) { err = "deepseek41/tp2: too many STQ down rates"; return false; }
                const int t = d_t[g0], off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        uint32_t words[kMaxV8Words];
        const int o_st = 2 * ng, o_ng = o_st + ng + 1, o_dst = o_ng + 1, o_tok = o_dst + ne;
        const int o_vec = o_tok + ne, o_dn = o_vec + ng, o_gui = o_dn + ng, o_di = o_gui + ng, tot = o_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + o_st, gstart, (size_t) (ng + 1) * 4);
        words[o_ng] = (uint32_t) ng;
        std::memcpy(words + o_dst, dst, (size_t) ne * 4);
        std::memcpy(words + o_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + o_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + o_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + o_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + o_di, d_idx, (size_t) ng * 4);
        put_words(words, rb.ex_plan, tot, st);
        auto* dp = static_cast<uint32_t*>(rb.ex_plan);
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, reinterpret_cast<const unsigned long long*>(dp),
                                        reinterpret_cast<const int32_t*>(dp + o_st),
                                        reinterpret_cast<const int32_t*>(dp + o_ng),
                                        reinterpret_cast<const int32_t*>(dp + o_dst),
                                        reinterpret_cast<const int32_t*>(dp + o_tok), dp + o_vec, dp + o_dn,
                                        reinterpret_cast<const int32_t*>(dp + o_gui), gu_b, n_gu,
                                        reinterpret_cast<const int32_t*>(dp + o_di), d_b, n_d,
                                        ne, rb.ex_xf32, rb.ex_scr, rb.ex_rows, st, g_.clamp_exp[(size_t) il]);
        return true;
    }

    bool dispatch_native_local(int r, int il, const ExpertLayer& el, const DsTpExpertStore::LayerLookup& lk,
                               const int32_t* uniq, int nu, const int32_t* start, const int32_t* tok,
                               const int32_t* row, cudaStream_t st, std::string& err) {
        RankBufs& rb = rb_[r];
        const int n = g_.n_embd;
        const void* act_buf = layer_is_exl3(el) ? static_cast<const void*>(rb.ex_xf32) : rb.ex_xq;
        const auto run_plan = [&](const kernels::NativeExpertLayout& lay, const WindowPlanLocal& pl, void* slot,
                                  int ng, int ne) {
            put_words(&pl, slot, (int) (sizeof(WindowPlanLocal) / 4), st);
            auto* dp = static_cast<WindowPlanLocal*>(slot);
            kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                   dp->dst, dp->tok, ng, ne, act_buf, rb.ex_scr, rb.ex_rows, st);
        };
        const auto fill_bucket = [&](int i0, int gu_t, int d_t, bool match_types, bool* done,
                                     WindowPlanLocal& pl, int& ng, int& ne) -> bool {
            ng = 0; ne = 0;
            for (int i = i0; i < nu; ++i) {
                const int32_t e = uniq[i];
                if ((done && done[i]) || e < 0 || !lk.is_local[(size_t) e]) continue;
                if (match_types && (el.gu_type_of(e) != gu_t || el.d_type_of(e) != d_t)) continue;
                if (!lk.dev_ptr[(size_t) e]) {
                    err = "deepseek41/tp2: missing local expert on rank " + std::to_string(r) +
                          " layer " + std::to_string(il) + " expert " + std::to_string(e);
                    return false;
                }
                if (done) done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev_ptr[(size_t) e];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) { pl.dst[ne] = row[j]; pl.tok[ne] = tok[j]; ++ne; }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            return true;
        };
        if (el.has_per_expert()) {
            bool done[kMaxPairs] = {};
            int bucket = 0;
            for (int i0 = 0; i0 < nu; ++i0) {
                const int32_t e0 = uniq[i0];
                if (done[i0] || e0 < 0 || !lk.is_local[(size_t) e0]) continue;
                const int gu_t = el.gu_type_of(e0), d_t = el.d_type_of(e0);
                WindowPlanLocal pl{};
                int ng = 0, ne = 0;
                if (!fill_bucket(i0, gu_t, d_t, true, done, pl, ng, ne)) return false;
                if (bucket > 0 && bucket % kMaxPlanBuckets == 0) {
                    const cudaError_t ce = cudaStreamSynchronize(st);
                    if (ce != cudaSuccess) { err = cuda_err("native bucket plan sync", ce); return false; }
                }
                void* slot = static_cast<uint8_t*>(rb.ex_plan) +
                             (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
                run_plan(kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp), pl, slot, ng, ne);
                ++bucket;
            }
            return true;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41/tp2: layer " + std::to_string(il) + " expert blob size mismatch";
            return false;
        }
        WindowPlanLocal pl{};
        int ng = 0, ne = 0;
        if (!fill_bucket(0, 0, 0, false, nullptr, pl, ng, ne)) return false;
        if (ng > 0) run_plan(L, pl, rb.ex_plan, ng, ne);
        return true;
    }

    bool run_ffn(int r, int il, int S, const SubCoord& coord, cudaStream_t st, std::string& err) {
        RankBufs& rb = rb_[r];
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int n = g_.n_embd, K = g_.n_used, n_ids = S * K;
        const bool is_exl3 = layer_is_exl3(el), do_shared = (r == 0 || split_shexp_);

        if (r == 0) copy_rows(rb.normed, rb.d_x_host, S * n, st);
        copy_words(rb.ids, rb.d_ids_host, n_ids, st);
        if (is_exl3) kernels::exl3_copy_rows(rb.normed, rb.ex_xf32, (int64_t) S * n, st);
        else kernels::quantize_q8_1_rows(rb.normed, S, n, rb.ex_xq, st);
        if (do_shared && !run_shared(r, il, S, st, err)) return false;
        if (!await_ids(r, st, n_ids, coord, err)) return false;

        int32_t uniq[kMaxPairs], uidx[kMaxPairs], start[kMaxPairs + 1] = {}, tok[kMaxPairs], row[kMaxPairs];
        int nu = 0;
        for (int p = 0; p < n_ids; ++p) {
            const int32_t e = rb.h_ids[p];
            if (e < -1 || e >= g_.n_expert) {
                err = "deepseek41/tp2: invalid routed expert id " + std::to_string(e) +
                      " at layer " + std::to_string(il);
                return false;
            }
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[p] = u;
            if (e >= 0) ++start[u + 1];
        }
        for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
        {
            int32_t fill[kMaxPairs];
            std::copy(start, start + nu, fill);
            for (int p = 0; p < n_ids; ++p) {
                if (rb.h_ids[p] < 0) continue;
                const int j = fill[uidx[p]]++;
                tok[j] = p / K; row[j] = p;
            }
        }
        const DsTpExpertStore::LayerLookup& lk = lk_[r][(size_t) il];
        const bool ok_gpu = (el.has_per_expert() && is_exl3)
                                ? dispatch_exl3_v8(r, il, el, lk, uniq, nu, start, tok, row, st, err)
                                : dispatch_native_local(r, il, el, lk, uniq, nu, start, tok, row, st, err);
        if (!ok_gpu) return false;

        bool has_cpu = false;
        if (r == 0)
            for (int i = 0; i < nu; ++i)
                if (uniq[i] >= 0 && lk.is_cpu[(size_t) uniq[i]]) { has_cpu = true; break; }
        const int buf = il & 1;
        WindowRowPtrs rp{};
        for (int p = 0; p < n_ids; ++p) {
            const int32_t e = rb.h_ids[p];
            if (e >= 0 && lk.is_local[(size_t) e]) rp.p[p] = rb.ex_rows + (size_t) p * (size_t) n;
            else if (r == 0 && e >= 0 && lk.is_cpu[(size_t) e]) rp.p[p] = rb.d_rows[buf] + (size_t) p * (size_t) n;
            else rp.p[p] = rb.zero_row;
        }
        const float* add_ptr = do_shared ? rb.sh_out : nullptr;
        if (has_cpu) {
            if (rb.rows_ev_live[buf]) {
                const cudaError_t ce = cudaEventSynchronize(rb.rows_done_ev[buf]);
                rb.rows_ev_live[buf] = false;
                if (ce != cudaSuccess) { err = cuda_err("rows_done_ev sync", ce); return false; }
            }
            core::JoinWord jw{rb.h_join, ++rb.join_seq, true};
            kernels::wait_word(rb.d_join, jw.value, st);
            weighted_sum_window(rp, rb.rw, S, K, n, rb.ffn_partial, st, add_ptr);
            const cudaError_t ev_ce = cudaEventRecord(rb.rows_done_ev[buf], st);
            if (ev_ce != cudaSuccess) { err = cuda_err("rows_done_ev record", ev_ce); return false; }
            rb.rows_ev_live[buf] = true;
            const bool cpu_ok = m_.tp_experts()->run_cpu_misses(il, rb.h_x, rb.h_ids, S, rb.h_rows[buf], err);
            jw.raise();
            if (!cpu_ok) return false;
        } else {
            weighted_sum_window(rp, rb.rw, S, K, n, rb.ffn_partial, st, add_ptr);
        }
        std::fill(rb.h_ids, rb.h_ids + n_ids, kIdPending);
        return true;
    }

    DsModel& m_;
    const Geometry& g_;
    Tp2RankCtx ctx_[kTpRanks];
    int cap_ = kMaxT, ctx_len_ = 0;
    CacheFormat fmt_ = CacheFormat::Fp8;
    int local_heads_ = kTpHeads, local_groups_ = kTpGroups, local_shexp_ff_ = kTpDefaultShexpFf, drafter_rank_ = 0;
    bool split_shexp_ = false, has_exl3_ = false, has_gguf_ = false, has_v8_ = false;
    bool has_engram_ = false, engram_at0_ = false;
    RankBufs rb_[kTpRanks];
    std::vector<DsTpExpertStore::LayerLookup> lk_[kTpRanks];
    float* h_emb_ = nullptr;
    std::vector<int32_t> eids_;
    std::vector<uint32_t> erows_;
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<float*> h_erow_;
    std::vector<ngram::PleReader::Ticket> eread_;
};

}  // namespace

std::unique_ptr<Tp2Prefill> make_tp2_prefill(DsModel& model, const Tp2RankCtx ctx[2], int max_chunk, std::string& err) {
    const int cap = std::clamp(max_chunk > 0 ? max_chunk : kMaxT, 1, kMaxT);
    auto p = std::make_unique<Tp2PrefillImpl>(model, ctx, cap);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
