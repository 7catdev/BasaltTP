// src/models/deepseek41/session_tp2_state.cpp - DeepSeek-V4.1 TP=2 helpers: KV pool, checkpoints, elastic lending,
// routed/shared expert dispatch, sampling prep, telemetry, and lockstep prefill dispatch.
#include "models/deepseek41/session_tp2.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMaxK = 8;
constexpr int kTpLookupK = kMaxT * kMaxK;
constexpr int kTp2PosStride = 4 * kMaxT;
constexpr int kHistoryCap = 4096;
constexpr int kMaxRateBuckets = 32;
constexpr int kMaxPlanBuckets = 8;

struct TpWindowPlan {
    unsigned long long ptr[kTpLookupK];
    int32_t start[kTpLookupK + 2];
    int32_t ng[4];
    int32_t dst[kTpLookupK];
    int32_t tok[kTpLookupK];
};
constexpr size_t kMaxV8Words = 9 * kTpLookupK + 4;
constexpr size_t kPlanSlotBytes = (std::max(sizeof(TpWindowPlan), kMaxV8Words * 4) + 255) & ~(size_t) 255;

inline uint64_t align256(uint64_t b) { return (b + 255) & ~(uint64_t) 255; }

template <class F>
void on_tp_rank(DsModel& m, int rank, F&& fn) {
    if (rank == 0) { const core::OnDevice here(m.tp_device(0)); fn(); }
    else m.tp_worker().run(std::forward<F>(fn));
}

int64_t rows_of_layer(const Geometry& g, int il, int64_t positions) {
    return (int64_t) ctxp::cache_rows(positions, g.compress_ratio[(size_t) il]);
}

bool sync_both_streams(DsModel& m, cudaStream_t st0, cudaStream_t st1, std::string& err) {
    cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
    m.tp_worker().run_pair(
        [&] { const core::OnDevice here(m.tp_device(0)); if (st0) e0 = cudaStreamSynchronize(st0); },
        [&] { if (st1) e1 = cudaStreamSynchronize(st1); });
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("deepseek41/tp2: stream sync failed: ") + cudaGetErrorString(e0 != cudaSuccess ? e0 : e1);
        return false;
    }
    return true;
}

}  // namespace

size_t tp2_plan_buffer_bytes(bool has_v8) { return (size_t) (has_v8 ? kMaxPlanBuckets : 1) * kPlanSlotBytes; }
size_t tp2_drawn_pack_bytes() { return (size_t) kDsparkBlock * (sizeof(int32_t) + (size_t) kDsparkQMax * 8); }
int tp2_kv_source(int il) { int s = -1; for (int b : ctxp::kSplitCuts) if (b <= il) s = b; return s; }
IndexMode tp2_index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

bool tp2_init_rank_streams(int rank, int dev, bool need_feat, cudaStream_t& stream, cudaStream_t& mix_st,
                           cudaStream_t& row_st, cudaStream_t& eng_st, cudaStream_t br[2], cudaEvent_t mix_ev[4],
                           cudaEvent_t row_ev[2], cudaEvent_t br_ev[6], cudaEvent_t rows_done_ev[2],
                           cudaEvent_t& eng_go, cudaEvent_t& feat_ev, std::string& err) {
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&stream, cudaStreamDefault, greatest < least ? greatest + 1 : greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&mix_st, cudaStreamNonBlocking, least) != cudaSuccess ||
        cudaStreamCreateWithFlags(&row_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&eng_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&br[0], cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&br[1], cudaStreamNonBlocking, greatest) != cudaSuccess) {
        (void) cudaGetLastError(); err = "deepseek41/tp2: cannot create streams on GPU " + std::to_string(dev); return false;
    }
    const auto mk = [](cudaEvent_t& e) { return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    bool ok = mk(eng_go) && mk(row_ev[0]) && mk(row_ev[1]);
    for (int i = 0; i < 4; ++i) ok = ok && mk(mix_ev[i]);
    for (int i = 0; i < 6; ++i) ok = ok && mk(br_ev[i]);
    if (rank == 0) ok = ok && mk(rows_done_ev[0]) && mk(rows_done_ev[1]);
    if (need_feat) ok = ok && mk(feat_ev);
    if (!ok) { (void) cudaGetLastError(); err = "deepseek41/tp2: cannot create events on GPU " + std::to_string(dev); return false; }
    return true;
}

CompressArgs tp2_compress_args(const DsModel& m, int rank, int il, const float* freq_comp,
                               const std::vector<float*>& st_kv, const std::vector<float*>& st_sc,
                               const std::vector<uint8_t*>& comp_kv, const std::vector<uint8_t*>& comp_ik) {
    const Geometry& g = m.geo();
    const int ratio = g.compress_ratio[(size_t) il];
    auto W = [&](const char* s) { return m.tp_tensor(rank, il, s); };
    const DevTensor *wc = W("attn_compressor_kv.weight"), *cn = W("attn_compressor_norm.weight");
    const DevTensor* wg = ratio == 2 ? W("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = W("indexer.attn_k.weight"), *ikn = W("indexer.k_norm.weight");
    CompressArgs ca{};
    ca.ratio = ratio; ca.format = m.cache_format(); ca.rms_eps = g.rms_eps; ca.n_embd = kAttnEmbd;
    ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
    ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
    ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
    ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
    ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
    ca.rope_freq = freq_comp;
    ca.state_kv = st_kv[(size_t) il]; ca.state_score = st_sc[(size_t) il];
    ca.comp_kv = comp_kv[(size_t) il]; ca.comp_ik = comp_ik[(size_t) il];
    return ca;
}

bool tp2_run_attention(const DsModel& m, int rank, int il, int T, int ctx, CacheFormat fmt, int local_heads,
                       int local_groups, const int32_t* dpos, const float* normed, void* xq, void* xq2,
                       float* kvraw, float* qr, float* q, float* attn, float* oa, float* mws, void* iws, void* cws,
                       const std::vector<void*>& cws_l, const std::vector<uint8_t*>& ring,
                       const std::vector<uint8_t*>& comp_kv, const std::vector<uint8_t*>& comp_ik,
                       const std::vector<float*>& st_kv, const std::vector<float*>& st_sc,
                       const float* const freq[2], const RopeTable rope[2], int32_t* idx_ids, int32_t* idx_n,
                       int32_t* cand, int32_t* cand_n, float* attn_out_buf, cudaStream_t br[2], cudaEvent_t br_ev[6],
                       cudaStream_t st, std::string& err) {
    const auto after = [](cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
    };
    const Geometry& g = m.geo();
    const int ratio = g.compress_ratio[(size_t) il], kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m.tp_tensor(rank, il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa_w = W("attn_output_a.weight"),
                    *ob_w = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !oa_w || !ob_w || !sk) {
        err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks attention tensors"; return false;
    }
    const int32_t* dp = dpos + (size_t) il * (size_t) kTp2PosStride;
    kernels::native_quantize_q8_1(normed, xq, kAttnEmbd, T, st);
    if (!after(st, br[0], br_ev[0])) { err = "deepseek41/tp2: attn branch event failed"; return false; }
    kernels::native_mmvq(wkv->type, wkv->ptr, xq, kvraw, kAttnEmbd, kLatent, T, br[0]);
    kv_window(kvraw, (const float*) kvn->ptr, dp, T, g.rms_eps, freq[kind], nullptr, ring[(size_t) il], fmt, br[0]);
    const int ks = ratio ? tp2_kv_source(il) : -1;
    const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
    if ((compressing || indexing) && !after(st, br[1], br_ev[1])) { err = "deepseek41/tp2: attn branch event failed"; return false; }
    if (compressing) {
        if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") || (ratio == 2 && !W("attn_compressor_gate.weight"))) {
            err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks compressor tensors"; return false;
        }
        const CompressArgs ca = tp2_compress_args(m, rank, il, freq[1], st_kv, st_sc, comp_kv, comp_ik);
        if (T > 1) compress_window(ca, normed, dp, T, cws_l[(size_t) il], br[1]);
        else compress(ca, normed, dp, 1, cws, br[1]);
    }
    IndexerArgs ia{};
    if (indexing) {
        const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
        if (!iqb || !ipj) { err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks indexer tensors"; return false; }
        ia = {tp2_index_mode(il), ratio, kAttnEmbd, ctx / ratio + 1, 8, kMaxCandBlocks,
              (const uint16_t*) iqb->ptr, (const uint16_t*) ipj->ptr, freq[1], fmt,
              comp_ik[(size_t) ks], cand, cand_n, idx_ids, idx_n};
        indexer_weights(ia, normed, T, iws, br[1]);
    }
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g.rms_eps};
    q_latent(xq, qw, T, qr, xq2, st);
    if (indexing) {
        if (!after(st, br[1], br_ev[2])) { err = "deepseek41/tp2: attn branch event failed"; return false; }
        indexer_rank(ia, qr, dp, T, iws, br[1]);
    }
    q_heads(qw, T, dp, rope[kind], xq2, q, st, local_heads);
    if (!after(br[0], st, br_ev[4]) || ((compressing || indexing) && !after(br[1], st, br_ev[5]))) {
        err = "deepseek41/tp2: attn join event failed"; return false;
    }
    MqaArgs a{};
    a.n_tokens = T; a.q = q; a.win = ring[(size_t) il];
    a.win_type = fmt == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
    a.win_cap = kWindowSlots; a.win_start = dp + kMaxT; a.win_n = dp + 2 * kMaxT;
    if (ratio) {
        a.comp = comp_kv[(size_t) ks]; a.comp_type = fmt == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
        a.sel = idx_ids; a.n_sel = kTopK; a.comp_limit = dp + 3 * kMaxT;
    }
    a.sinks = (const float*) sk->ptr; a.pos = dp; a.rope = rope[kind]; a.out = attn; a.n_heads = local_heads;
    sparse_mqa(a, mws, st);
    attn_out(attn, AttnOutWeights{oa_w->ptr, oa_w->type, ob_w->ptr, ob_w->type}, T, xq, oa, attn_out_buf, st, local_groups);
    return true;
}

model::Result tp2_resample_row(int dev0, cudaStream_t st0, core::HeadDraws& draws, const float* logits,
                               const int32_t* d_hist, int hist_len, const kernels::SamplerParams& sampling,
                               int row, const uint32_t* allow_mask, const float* bias,
                               int32_t* am_dev, int32_t* h_next, int32_t& token) {
    const core::OnDevice d(dev0);
    kernels::SamplerParams sp = sampling;
    sp.n_drawn = 0; sp.drafts = nullptr; sp.q_ids = nullptr; sp.q_p = nullptr; sp.q_n = 0;
    std::string e;
    if (!draws.redraw({logits, st0, d_hist, hist_len}, row, sp, allow_mask, bias, false, am_dev, h_next, e))
        return {model::Status::Error, e};
    token = *h_next; return {};
}

model::Result tp2_row_logprobs(int dev0, cudaStream_t st0, core::HeadDraws& draws, const float* logits,
                               const int32_t* d_hist, int hist_len, int n_vocab, float* lp_buf,
                               int row0, int n, const int32_t* picks, int top, float* out) {
    const core::OnDevice d(dev0);
    float* d_out = lp_buf + kernels::row_logprobs_scratch_floats(kMaxT, n_vocab);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kMaxT * kernels::kLogprobStride);
    switch (draws.logprobs({logits, st0, d_hist, hist_len}, row0, n, picks, top, lp_buf, d_out, d_picks, out)) {
        case core::HeadDraws::Logprobs::picks: return {model::Status::Error, "row_logprobs: picks copy failed"};
        case core::HeadDraws::Logprobs::rows: return {model::Status::Error, "row_logprobs: kernel failed"};
        case core::HeadDraws::Logprobs::ok: break;
    }
    return {};
}

model::Result tp2_copy_logits(int dev0, cudaStream_t st0, const float* logits, int n_vocab, int row, float* out) {
    const core::OnDevice d(dev0);
    cudaStreamSynchronize(st0);
    return core::device_copy(out, logits + (size_t) row * (size_t) n_vocab, (size_t) n_vocab * sizeof(float),
                             cudaMemcpyDeviceToHost) == cudaSuccess
        ? model::Result{} : model::Result{model::Status::Error, "deepseek41/tp2: head logits copy failed"};
}

uint64_t tp2_fixed_bytes(const DsModel& m) {
    const Geometry& g = m.geo();
    uint64_t b = align256((uint64_t) g.n_layers * (uint64_t) kTp2PosStride * 4ull);
    for (int il = 0; il < g.n_layers; ++il) {
        b += align256((uint64_t) kWindowSlots * (uint64_t) win_row_bytes(m.cache_format()));
        const int ratio = g.compress_ratio[(size_t) il];
        if (ratio && tp2_kv_source(il) == il)
            b += 2 * align256((uint64_t) ratio * (uint64_t) kLatent * 4ull) + align256(compress_workspace_bytes());
    }
    return b;
}

void tp2_fill_pos_table(const Geometry& g, int64_t pos, int T, int32_t* h_pos) {
    for (int il = 0; il < g.n_layers; ++il) {
        const int ratio = g.compress_ratio[(size_t) il];
        int32_t* h = h_pos + (size_t) il * (size_t) kTp2PosStride;
        for (int t = 0; t < T; ++t) {
            const int32_t p32 = (int32_t) (pos + t);
            const int32_t start = std::max<int32_t>(0, p32 - (kWindow - 1));
            h[t] = p32;
            h[kMaxT + t] = start;
            h[2 * kMaxT + t] = p32 - start + 1;
            h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
        }
    }
}

bool tp2_init_rope_and_iws(DsModel& m, int rank, int dev, int ctx, float* freq[2], RopeTable rope[2],
                           std::shared_ptr<void>& iws_hold, void*& iws, std::string& err) {
    const Geometry& g = m.geo();
    float tab[kRopePairs];
    rope_freq_table(RopeParams{}, tab);
    if (core::device_copy(freq[0], tab, sizeof(tab), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "deepseek41/tp2: cannot upload window rope table";
        return false;
    }
    rope_freq_table(RopeParams{g.comp_rope_base, 1.f / g.yarn_factor, 1.f, g.yarn_beta_fast, g.yarn_beta_slow,
                               g.yarn_orig_ctx}, tab);
    if (core::device_copy(freq[1], tab, sizeof(tab), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "deepseek41/tp2: cannot upload compressed rope table";
        return false;
    }
    rope[0] = rope_table_window();
    rope[1] = rope_table_compressed(g.comp_rope_base, g.yarn_factor, g.yarn_beta_fast, g.yarn_beta_slow,
                                    g.yarn_orig_ctx);
    std::shared_ptr<void>& iw = m.decode_iws(rank);
    if (!iw) {
        const size_t bytes = indexer_workspace_bytes((int) ((size_t) ctx + 1));
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess || cudaMemset(v, 0, bytes) != cudaSuccess) {
            if (v) cudaFree(v);
            (void) cudaGetLastError();
            err = "deepseek41/tp2: out of VRAM for indexer workspace on GPU " + std::to_string(dev);
            return false;
        }
        iw = std::shared_ptr<void>(v, [dev](void* p) { core::OnDevice d(dev); cudaFree(p); });
    }
    iws_hold = iw;
    iws = iw.get();
    return true;
}

void tp2_engram_finish(DsModel& m, ngram::PleReader::Ticket& t) {
    if (!t.id) return;
    std::string e;
    m.engram_reader().collect(t, e);
    t = {};
}

void tp2_engram_issue(DsModel& m, const std::vector<int32_t>& hist, const int32_t* tokens, int n, int64_t pos,
                      int from, int slot, bool first, size_t efirst, std::vector<int32_t>& eids,
                      std::vector<uint32_t>& erows, std::vector<std::vector<uint8_t>>& eraw,
                      std::vector<std::array<ngram::PleReader::Ticket, 2>>& eread, const int32_t* prev_in) {
    const EngramInfo& en = m.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols();
    int32_t prev[8] = {0};
    if (prev_in) {
        std::copy(prev_in, prev_in + en.hash.n_gram - 1, prev);
    } else {
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
    }
    for (size_t k = 0; k < en.layers.size(); ++k) {
        if ((k == efirst) != first) continue;
        ngram::PleReader::Ticket& t = eread[k][(size_t) slot];
        tp2_engram_finish(m, t);
        engram_hash(en.hash, (int) k, tokens, n, pos, pos == 0 ? nullptr : prev, eids.data());
        std::copy(eids.begin(), eids.begin() + (ptrdiff_t) (cols * (size_t) n), erows.begin());
        t = m.engram_reader().issue(erows.data(), cols * (size_t) n,
                                    eraw[k].data() + (size_t) from * cols * en.row_bytes);
    }
}

bool tp2_engram_rows(DsModel& m, size_t k, int T, std::vector<std::vector<uint8_t>>& eraw,
                     std::vector<std::array<ngram::PleReader::Ticket, 2>>& eread,
                     std::vector<float*>& erow_h, std::string& err) {
    const EngramInfo& en = m.pack().engram;
    for (ngram::PleReader::Ticket& t : eread[k]) {
        if (t.id && !m.engram_reader().collect(t, err)) return false;
        t = {};
    }
    for (int r = 0; r < en.hash.n_cols() * T; ++r)
        engram_row_f32(en.type, en.row_values, eraw[k].data() + (size_t) r * en.row_bytes,
                       erow_h[k] + (size_t) r * 256);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

bool tp2_launch_shared_expert(const DsModel& m, int rank, int il, int T, bool split_shexp, int nf_local, int nf_full,
                              const float* normed, void* sh_q1, void* sh_q2, float* sh_g, float* sh_u, float* sh_h,
                              float* sh_out, cudaStream_t st, std::string& err) {
    if (rank == 1 && !split_shexp) return true;
    auto W = [&](const char* s) { return m.tp_tensor(rank, il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"),
                    *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41/tp2: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = split_shexp ? nf_local : nf_full;
    kernels::native_quantize_q8_1(normed, sh_q1, kAttnEmbd, T, st);
    if (gt->type == 46 && up->type == 46)
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1, sh_g, sh_u, kAttnEmbd, nf, T, st);
    else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1, sh_g, kAttnEmbd, nf, T, st);
        kernels::native_mmvq(up->type, up->ptr, sh_q1, sh_u, kAttnEmbd, nf, T, st);
    }
    kernels::swiglu_clamped_q8_1(sh_g, sh_u, m.geo().clamp_shexp[(size_t) il], sh_q2, (int64_t) nf * T, st);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2, sh_out, nf, kAttnEmbd, T, st);
    return true;
}

bool tp2_dispatch_routed_local(const DsModel& m, int il, int T, const int32_t* layer_ids,
                               const DsTpExpertStore::LayerLookup& lk, const void* ex_xq, const void* ex_xf32,
                               void* ex_scr, void* ex_plan, float* ex_rows, cudaStream_t st, std::string& err) {
    const Geometry& g = m.geo();
    const ExpertLayer& el = m.pack().experts[(size_t) il];
    const int K = g.n_used, n = g.n_embd, n_ids = T * K;
    const bool is_exl3 = layer_is_exl3(el);
    const void* act_buf = is_exl3 ? ex_xf32 : ex_xq;

    int32_t uniq[kTpLookupK], uidx[kTpLookupK], start[kTpLookupK + 1] = {}, tok[kTpLookupK], row[kTpLookupK];
    int nu = 0;
    for (int r = 0; r < n_ids; ++r) {
        const int32_t e = layer_ids[r];
        if (e == -1) { uidx[r] = -1; continue; }
        if (e < 0 || e >= g.n_expert) {
            err = "deepseek41/tp2: router picked invalid expert " + std::to_string(e) + " at layer " + std::to_string(il);
            return false;
        }
        if (!lk.is_local[(size_t) e] || !lk.dev_ptr[(size_t) e]) { uidx[r] = -1; continue; }
        int u = 0;
        while (u < nu && uniq[u] != e) ++u;
        if (u == nu) uniq[nu++] = e;
        uidx[r] = u;
        ++start[u + 1];
    }
    if (nu == 0) return true;
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    int fill[kTpLookupK];
    std::copy(start, start + nu, fill);
    for (int r = 0; r < n_ids; ++r) {
        if (uidx[r] < 0) continue;
        const int j = fill[uidx[r]]++;
        tok[j] = r / K; row[j] = r;
    }

    if (is_exl3) {
        unsigned long long ptr[kTpLookupK];
        int32_t gstart[kTpLookupK + 1], dst[kTpLookupK], tok_i[kTpLookupK];
        uint32_t vec_off[kTpLookupK], dn_off[kTpLookupK];
        int gu_t_of[kTpLookupK], d_t_of[kTpLookupK];
        size_t up_off_of[kTpLookupK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            const int e = uniq[i], gt = el.gu_type_of(e), dt = el.d_type_of(e);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev_ptr[(size_t) e];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt; d_t_of[ng] = dt; up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) { dst[ne] = row[j]; tok_i[ne] = tok[j]; ++ne; }
            ++ng;
        }
        gstart[ng] = ne;
        int32_t gu_idx[kTpLookupK], d_idx[kTpLookupK];
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[kTpLookupK] = {}, ddone[kTpLookupK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) { err = "deepseek41/tp2: too many STQ gate/up rates"; return false; }
                const int t = gu_t_of[g0], off = gpos;
                for (int gi = g0; gi < ng; ++gi)
                    if (!gdone[gi] && gu_t_of[gi] == t) { gdone[gi] = true; gu_idx[gpos++] = gi; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) { err = "deepseek41/tp2: too many STQ down rates"; return false; }
                const int t = d_t_of[g0], off = dpos;
                for (int gi = g0; gi < ng; ++gi)
                    if (!ddone[gi] && d_t_of[gi] == t) { ddone[gi] = true; d_idx[dpos++] = gi; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        uint32_t words[kMaxV8Words];
        const int o_st = 2 * ng, o_ng = o_st + ng + 1, o_dst = o_ng + 1, o_tok = o_dst + ne;
        const int o_vec = o_tok + ne, o_dn = o_vec + ng, o_gui = o_dn + ng, o_di = o_gui + ng, total = o_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + o_st, gstart, (size_t) (ng + 1) * 4);
        words[o_ng] = (uint32_t) ng;
        std::memcpy(words + o_dst, dst, (size_t) ne * 4);
        std::memcpy(words + o_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + o_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + o_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + o_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + o_di, d_idx, (size_t) ng * 4);
        put_words(words, ex_plan, total, st);
        auto* dp = static_cast<uint32_t*>(ex_plan);
        kernels::exl3_expert_grouped_v8(n, g.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + o_st), (const int32_t*) (dp + o_ng),
                                        (const int32_t*) (dp + o_dst), (const int32_t*) (dp + o_tok),
                                        dp + o_vec, dp + o_dn, (const int32_t*) (dp + o_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + o_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr, ex_rows, st, g.clamp_exp[(size_t) il]);
        return true;
    }

    bool done[kTpLookupK] = {};
    int bucket = 0;
    for (int i0 = 0; i0 < nu; ++i0) {
        if (done[i0]) continue;
        const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
        TpWindowPlan pl{};
        int ng = 0, ne = 0;
        for (int i = i0; i < nu; ++i) {
            if (done[i] || el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
            done[i] = true;
            pl.ptr[ng] = (unsigned long long) lk.dev_ptr[(size_t) uniq[i]];
            pl.start[ng] = ne;
            for (int j = start[i]; j < start[i + 1]; ++j) { pl.dst[ne] = row[j]; pl.tok[ne] = tok[j]; ++ne; }
            ++ng;
        }
        pl.start[ng] = ne; pl.ng[0] = ng;
        if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
        void* slot_dev = static_cast<uint8_t*>(ex_plan) + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
        const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g.n_ff_exp);
        if (lb.bytes != el.blob_size(uniq[i0])) {
            err = "deepseek41/tp2: layer " + std::to_string(il) + " expert blob size does not match layout";
            return false;
        }
        put_words(&pl, slot_dev, (int) (sizeof(TpWindowPlan) / 4), st);
        auto* dp = static_cast<TpWindowPlan*>(slot_dev);
        kernels::native_expert_grouped_clamped(lb, g.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                               dp->tok, ng, ne, act_buf, ex_scr, ex_rows, st);
        ++bucket;
    }
    return true;
}

bool tp2_ensure_positions_rank(DsModel& m, int rank, core::PooledKv& fixed, std::vector<core::PooledKv>& pk,
                               int64_t& backed_pos, bool& pool_short, int64_t positions, std::string& err) {
    pool_short = false;
    if (positions <= backed_pos) return true;
    const Geometry& g = m.geo();
    if (positions > m.context()) {
        err = "deepseek41/tp2: the position exceeds the context (" + std::to_string(m.context()) + " tokens)";
        return false;
    }
    bool ok = false, short_hit = false;
    std::string local_err;
    on_tp_rank(m, rank, [&] {
        core::SharedKvPool& pool = m.kv_pool(rank);
        uint64_t need = fixed.growth(1);
        for (int il = 0; il < g.n_layers; ++il)
            if (!pk[(size_t) il].empty()) need += pk[(size_t) il].growth(rows_of_layer(g, il, positions));
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            if (need > pool.pool.free()) {
                short_hit = true;
                local_err = "deepseek41/tp2: GPU " + std::to_string(m.tp_device(rank)) +
                            " KV pool has no room for " + std::to_string(positions) + " positions (" +
                            std::to_string(pool.pool.free() >> 20) + " MiB free, " +
                            std::to_string(need >> 20) + " MiB needed)";
                return;
            }
        }
        const uint64_t keep = (uint64_t) std::max(m.tiers().vram_reserve_mib, 0) << 20;
        bool step_ok = true;
        if (fixed.backed() < 1) { bool refused = false; step_ok = fixed.back(1, pool, nullptr, refused, local_err, keep); }
        for (int il = 0; il < g.n_layers && step_ok; ++il) {
            if (pk[(size_t) il].empty()) continue;
            bool refused = false;
            step_ok = pk[(size_t) il].back(rows_of_layer(g, il, positions), pool, nullptr, refused, local_err, keep);
        }
        if (step_ok) { backed_pos = positions; ok = true; }
        else if (local_err.empty()) local_err = "deepseek41/tp2: cannot back KV on GPU " + std::to_string(m.tp_device(rank));
    });
    pool_short = short_hit;
    if (!ok) err = local_err;
    return ok;
}

void tp2_trim_to_rank(DsModel& m, int rank, core::PooledKv& fixed, std::vector<core::PooledKv>& pk,
                      int64_t& backed_pos, int64_t keep) {
    if (keep >= backed_pos) return;
    const Geometry& g = m.geo();
    on_tp_rank(m, rank, [&] {
        for (int il = 0; il < g.n_layers; ++il)
            if (!pk[(size_t) il].empty())
                pk[(size_t) il].trim(keep > 0 ? rows_of_layer(g, il, keep) : 0, m.kv_pool(rank));
        if (keep <= 0) fixed.trim(0, m.kv_pool(rank));
        backed_pos = keep;
    });
}

uint64_t tp2_kv_backing(const core::PooledKv& fixed, const std::vector<core::PooledKv>& pk) {
    uint64_t n = fixed.backing();
    for (const core::PooledKv& p : pk) n += p.backing();
    return n;
}

size_t tp2_cells_bytes(const DsModel& m, const std::vector<core::PooledKv>& pk0, int64_t positions) {
    const Geometry& g = m.geo();
    const uint64_t lat_b = ctxp::latent_row_bytes(m.cache_format()), idx_b = ctxp::index_row_bytes(m.cache_format());
    size_t total = 0;
    for (int il = 0; il < g.n_layers; ++il)
        if (!pk0[(size_t) il].empty())
            total += (size_t) (ctxp::cache_rows(positions, g.compress_ratio[(size_t) il]) * (lat_b + idx_b));
    return total;
}

model::Result tp2_save_cells(DsModel& m, cudaStream_t st0, const std::vector<core::PooledKv>& pk0,
                             const std::vector<uint8_t*>& comp_kv0, const std::vector<uint8_t*>& comp_ik0,
                             int64_t positions, std::vector<core::ConversationKv>& kv) {
    const Geometry& g = m.geo();
    const CacheFormat fmt = m.cache_format();
    const uint64_t lat_b = ctxp::latent_row_bytes(fmt), idx_b = ctxp::index_row_bytes(fmt);
    core::OnDevice here(m.tp_device(0));
    if (st0) cudaStreamSynchronize(st0);
    kv.clear();
    for (int il = 0; il < g.n_layers; ++il) {
        if (pk0[(size_t) il].empty()) continue;
        const int64_t ratio = g.compress_ratio[(size_t) il];
        if (lat_b % (uint64_t) ratio || idx_b % (uint64_t) ratio)
            return {model::Status::Error, "deepseek41/tp2: compress ratio does not divide a cache row"};
        const uint64_t rows = ctxp::cache_rows(positions, (int) ratio);
        core::ConversationKv k;
        k.format = ctxp::cell_format(fmt); k.page_size = ratio; k.cells = (int64_t) rows * ratio;
        k.k.resize_for_overwrite(rows * lat_b); k.v.resize_for_overwrite(rows * idx_b);
        const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        if (!down(comp_kv0[(size_t) il], k.k) || !down(comp_ik0[(size_t) il], k.v))
            return {model::Status::Error, "deepseek41/tp2: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result tp2_restore_cells(DsModel& m, cudaStream_t st0, cudaStream_t st1,
                                const std::vector<core::PooledKv>* const pk[2],
                                const std::vector<uint8_t*>* const comp_kv[2],
                                const std::vector<uint8_t*>* const comp_ik[2],
                                const std::vector<core::ConversationKv>& kv) {
    const Geometry& g = m.geo();
    const CacheFormat fmt = m.cache_format();
    std::string sync_err;
    if (!sync_both_streams(m, st0, st1, sync_err)) return {model::Status::Error, sync_err};
    bool ok[2] = {true, true};
    std::string errs[2];
    const auto restore_one = [&](int r) {
        size_t i = 0;
        for (int il = 0; il < g.n_layers; ++il) {
            if ((*pk[r])[(size_t) il].empty()) continue;
            if (i >= kv.size() || kv[i].page_size != g.compress_ratio[(size_t) il] ||
                kv[i].format != ctxp::cell_format(fmt)) {
                errs[r] = "deepseek41/tp2: a parked conversation has other caches"; ok[r] = false; return;
            }
            const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from) {
                return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    return core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            };
            if (!up((*comp_kv[r])[(size_t) il], kv[i].k) || !up((*comp_ik[r])[(size_t) il], kv[i].v)) {
                errs[r] = "deepseek41/tp2: writing a cache back failed on GPU " + std::to_string(m.tp_device(r));
                ok[r] = false; return;
            }
            ++i;
        }
    };
    m.tp_worker().run_pair([&] { const core::OnDevice here(m.tp_device(0)); restore_one(0); },
                           [&] { restore_one(1); });
    if (!ok[0] || !ok[1]) return {model::Status::Error, !ok[0] ? errs[0] : errs[1]};
    return {};
}

size_t tp2_turn_bytes(const DsModel& m, const std::vector<uint8_t*>& ring0, const std::vector<float*>& st_kv0) {
    const Geometry& g = m.geo();
    const size_t ring_b = (size_t) kWindowSlots * (size_t) win_row_bytes(m.cache_format());
    size_t total = 0;
    for (size_t il = 0; il < ring0.size(); ++il) {
        if (ring0[il]) total += ring_b;
        if (st_kv0[il]) total += 2 * (size_t) g.compress_ratio[il] * (size_t) kLatent * 4;
    }
    return total;
}

void tp2_turn_regions(const DsModel& m, const std::vector<uint8_t*>& ring, const std::vector<float*>& st_kv,
                      const std::vector<float*>& st_sc, std::vector<core::DeviceRegion>& out) {
    const Geometry& g = m.geo();
    const size_t ring_b = (size_t) kWindowSlots * (size_t) win_row_bytes(m.cache_format());
    for (size_t il = 0; il < ring.size(); ++il) {
        if (ring[il]) out.push_back({ring[il], ring_b});
        if (st_kv[il]) {
            const size_t n = (size_t) g.compress_ratio[il] * (size_t) kLatent * 4;
            out.push_back({st_kv[il], n}); out.push_back({st_sc[il], n});
        }
    }
}

void tp2_reset_state_rank(DsModel& m, int rank, const core::PooledKv& fixed,
                          const std::vector<float*>& st_kv, const std::vector<float*>& st_sc) {
    if (fixed.backed() < 1) return;
    const Geometry& g = m.geo();
    on_tp_rank(m, rank, [&] {
        for (size_t il = 0; il < st_kv.size(); ++il) {
            if (!st_kv[il]) continue;
            const size_t n = (size_t) g.compress_ratio[il] * (size_t) kLatent * 4;
            cudaMemset(st_kv[il], 0, n); cudaMemset(st_sc[il], 0, n);
        }
    });
}

void tp2_commit_window_rank(DsModel& m, int rank, int64_t win_pos0, int win_n, int64_t next_pos,
                            const int32_t* dpos, const std::vector<float*>& st_kv,
                            const std::vector<float*>& st_sc, const std::vector<uint8_t*>& comp_kv,
                            const std::vector<uint8_t*>& comp_ik, const std::vector<void*>& cws_l,
                            const float* freq_comp, cudaStream_t st) {
    if (win_n <= 0) return;
    const Geometry& g = m.geo();
    const int q = (int) std::clamp<int64_t>(next_pos - win_pos0, 0, win_n);
    if (q <= 0) return;
    on_tp_rank(m, rank, [&] {
        for (int il = 0; il < g.n_layers; ++il) {
            if (!g.compress_ratio[(size_t) il] || tp2_kv_source(il) != il) continue;
            const CompressArgs ca = tp2_compress_args(m, rank, il, freq_comp, st_kv, st_sc, comp_kv, comp_ik);
            compress_window_commit(ca, dpos + (size_t) il * (size_t) kTp2PosStride, q, cws_l[(size_t) il], st);
        }
    });
}

model::Result tp2_set_low_memory(DsModel& m, cudaStream_t st0, cudaStream_t st1, bool low, int64_t& expert_slots) {
    DsTpExpertStore* ex = m.tp_experts();
    if (!ex) return {model::Status::Error, "deepseek41/tp2: expert store is not initialized"};
    std::string err;
    if (!sync_both_streams(m, st0, st1, err)) return {model::Status::Error, err};
    const cudaStream_t sts[2] = {st0, st1};
    for (int r = 0; r < kTpRanks; ++r) {
        // all but the experts that have no RAM copy
        if (low ? !ex->lend(r, ex->lendable_bytes(r), sts[r], m.tp_worker(), err) : !ex->reclaim(r, sts[r], m.tp_worker(), err))
            return {model::Status::Error, err};
        if (low && ex->total_bytes(r) > 0)
            basalt::log::info("basalt deepseek41", "low memory: GPU %d keeps %lld MiB of experts that have no RAM copy",
                              m.tp_device(r), (long long) (ex->total_bytes(r) >> 20));
    }
    expert_slots = ex->resident_count(0) + ex->resident_count(1);
    return {};
}

model::Result tp2_set_vram_reserve(DsModel& m, cudaStream_t st0, cudaStream_t st1, int64_t mib, int64_t& expert_slots) {
    DsTpExpertStore* ex = m.tp_experts();
    if (!ex) return {model::Status::Error, "deepseek41/tp2: expert store is not initialized"};
    std::string err;
    if (!sync_both_streams(m, st0, st1, err)) return {model::Status::Error, err};
    const uint64_t want = (uint64_t) std::max<int64_t>(mib < 0 ? (int64_t) m.tiers().vram_reserve_mib : mib, 0) << 20;
    const cudaStream_t sts[2] = {st0, st1};
    bool less[2] = {false, false};
    uint64_t need[2] = {0, 0};   // of both cards before either changes: a request the experts cannot meet changes nothing
    for (int r = 0; r < kTpRanks; ++r) {
        size_t free_b = 0, total_b = 0;
        cudaError_t ce = cudaSuccess;
        on_tp_rank(m, r, [&] { ce = core::gpu_mem_info(&free_b, &total_b); });
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "deepseek41/tp2: cannot query free VRAM on GPU " + std::to_string(m.tp_device(r))};
        }
        if ((less[r] = free_b < want)) need[r] = std::min(want - free_b, (uint64_t) std::max<int64_t>(ex->total_bytes(r), 0));
        if (const uint64_t most = ex->lendable_bytes(r); need[r] > most)
            return {model::Status::Error, "deepseek41/tp2: GPU " + std::to_string(m.tp_device(r)) + " can free " + std::to_string(most >> 20) +
                                              " MiB of experts, the reserve needs " + std::to_string(need[r] >> 20) +
                                              " MiB: the others have no RAM copy"};
    }
    for (int r = 0; r < kTpRanks; ++r) {
        if (less[r]) {
            if (!ex->lend(r, need[r], sts[r], m.tp_worker(), err)) return {model::Status::Error, err};
        } else if (ex->lent_bytes(r) > 0 && !ex->reclaim(r, sts[r], m.tp_worker(), err)) {
            return {model::Status::Error, err};
        }
    }
    expert_slots = ex->resident_count(0) + ex->resident_count(1);
    return {};
}

bool tp2_prepare_draw(DsModel& m, const model::DecodeRequest& r, cudaStream_t st0, std::vector<void*>& allocs0,
                      const core::HeadDraws& draws, kernels::SamplerParams& sp, bool& has_sampling,
                      bool& draw_kernel, int& history_len, int32_t*& d_hist, void*& h_drawn_raw,
                      void*& d_drawn_raw, DsparkDraft& last_drawn, std::string& err) {
    const int V = m.geo().n_vocab;
    const size_t pack_bytes = tp2_drawn_pack_bytes();
    history_len = 0; draw_kernel = false;
    sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sp.greedy = true;
    has_sampling = true;
    sp.n_drawn = 0; sp.drafts = nullptr; sp.q_ids = nullptr; sp.q_p = nullptr; sp.q_n = 0;
    sp.logit_bias = draws.bias();
    const int src_len = r.history && r.history_len > 0 ? r.history_len : 0;
    history_len = std::min(src_len, kHistoryCap);
    draw_kernel = !sp.greedy || draws.bias_on() || history_len > 0;
    const core::OnDevice d(m.tp_device(0));
    const bool narrow = kernels::sampler_list_len(sp.top_k, V) <= kernels::kSamplerNarrowMax;
    if (!sp.greedy && !narrow && !kernels::sampler_wide_reserve(V, st0)) {
        err = "deepseek41/tp2: out of VRAM for sampler"; return false;
    }
    int drawn_n = 0;
    const bool have_drawn = last_drawn.drawn && r.tokens && last_drawn.pos == r.pos && last_drawn.anchor == r.tokens[0];
    last_drawn.drawn = false;
    if (r.drawn_drafts && r.row_tokens && r.n_tokens > 1 && !sp.greedy && sp.temperature > 0.0f && sp.draw_drafts && have_drawn) {
        const int lim = std::min(r.n_tokens - 1, std::min(last_drawn.n, kDsparkBlock));
        while (drawn_n < lim && last_drawn.token[drawn_n] == r.tokens[1 + drawn_n]) ++drawn_n;
    }
    if (drawn_n > 0) {
        if (!h_drawn_raw) {
            if (cudaHostAlloc(&h_drawn_raw, pack_bytes, cudaHostAllocPortable) != cudaSuccess) {
                err = "deepseek41/tp2: out of pinned memory for drawn drafts"; return false;
            }
            std::memset(h_drawn_raw, 0, pack_bytes);
        }
        if (!d_drawn_raw) {
            if (cudaMalloc(&d_drawn_raw, pack_bytes) != cudaSuccess) {
                err = "deepseek41/tp2: out of VRAM for drawn drafts"; return false;
            }
            allocs0.push_back(d_drawn_raw);
        }
        auto* h_ids = static_cast<int32_t*>(h_drawn_raw);
        auto* h_qids = h_ids + kDsparkBlock;
        auto* h_qp = reinterpret_cast<float*>(h_qids + (size_t) kDsparkBlock * kDsparkQMax);
        auto* d_ids = static_cast<int32_t*>(d_drawn_raw);
        auto* d_qids = d_ids + kDsparkBlock;
        auto* d_qp = reinterpret_cast<float*>(d_qids + (size_t) kDsparkBlock * kDsparkQMax);
        for (int i = 0; i < drawn_n; ++i) {
            h_ids[i] = last_drawn.token[i];
            std::memcpy(h_qids + (size_t) i * kDsparkQMax, last_drawn.q_ids[i], (size_t) kDsparkQMax * sizeof(int32_t));
            std::memcpy(h_qp + (size_t) i * kDsparkQMax, last_drawn.q_p[i], (size_t) kDsparkQMax * sizeof(float));
        }
        sp.drafts = d_ids; sp.q_ids = d_qids; sp.q_p = d_qp; sp.q_n = kDsparkQMax; sp.n_drawn = drawn_n;
    }
    if (history_len > 0) {
        const int n_rows = r.row_tokens ? r.n_tokens : 1;
        const int first_row = r.row_tokens ? 0 : std::max(0, r.n_tokens - 1);
        if (n_rows < 1 || n_rows > kMaxT) { err = "deepseek41/tp2: penalty history rows out of range"; return false; }
        if (!d_hist) {
            void* v = nullptr;
            if (cudaMalloc(&v, (size_t) kHistoryCap * kMaxT * sizeof(int32_t)) != cudaSuccess) {
                err = "deepseek41/tp2: out of VRAM for penalties"; return false;
            }
            allocs0.push_back(v);
            d_hist = static_cast<int32_t*>(v);
        }
        const int32_t* src = r.history + (size_t) first_row * (size_t) src_len + (size_t) (src_len - history_len);
        const size_t rb = (size_t) history_len * sizeof(int32_t);
        const cudaError_t ce = src_len == history_len
            ? cudaMemcpyAsync(d_hist, src, (size_t) n_rows * rb, cudaMemcpyHostToDevice, st0)
            : cudaMemcpy2DAsync(d_hist, rb, src, (size_t) src_len * sizeof(int32_t), rb, (size_t) n_rows,
                                cudaMemcpyHostToDevice, st0);
        if (ce != cudaSuccess) { err = "deepseek41/tp2: penalty history upload failed"; return false; }
    }
    return true;
}

std::vector<model::ModelSession::CardExperts> tp2_experts_by_card(const DsModel& m) {
    const DsTpExpertStore* ex = m.tp_experts();
    if (!ex) return {};
    return {
        {m.tp_device(0), ex->resident_count(0), (uint64_t) std::max<int64_t>(ex->total_bytes(0), 0)},
        {m.tp_device(1), ex->resident_count(1), (uint64_t) std::max<int64_t>(ex->total_bytes(1), 0)},
    };
}

double tp2_off_card_expert_share(const DsModel& m) {
    const DsTpExpertStore* ex = m.tp_experts();
    const int64_t total = (int64_t) m.geo().n_layers * (int64_t) m.geo().n_expert;
    if (!ex || total <= 0) return 0.0;
    return std::clamp((double) (total - (ex->resident_count(0) + ex->resident_count(1))) / (double) total, 0.0, 1.0);
}

bool tp2_expert_map(const DsModel& m, core::ExpertMapTally& tally, int64_t& total,
                    std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const DsTpExpertStore* ex = m.tp_experts();
    if (!ex) return false;
    const Geometry& g = m.geo();
    if (!tally.is_open()) tally.open(g.n_layers, g.n_expert);
    total = (int64_t) g.n_layers * (int64_t) g.n_expert;
    std::vector<uint8_t> pair_home((size_t) total, (uint8_t) core::ExpertHome::Ram);
    for (int l = 0; l < g.n_layers; ++l)
        for (int e = 0; e < g.n_expert; ++e) {
            const uint8_t own = ex->owner(l, e);
            pair_home[(size_t) l * (size_t) g.n_expert + (size_t) e] =
                own == kDsOwnerR0 ? (uint8_t) core::ExpertHome::Vram
                : own == kDsOwnerR1 ? (uint8_t) core::ExpertHome::Peer : (uint8_t) core::ExpertHome::Ram;
        }
    std::vector<uint32_t> lookups;
    tally.take(lookups);
    core::expert_map_build(pair_home, lookups, homes, routed);
    return true;
}

std::string tp2_info_words(const DsModel& m) {
    const std::string kv = m.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
    const DsTpExpertStore* ex = m.tp_experts();
    std::string words = ex ? ("expert_slots=" + std::to_string(ex->resident_count(0) + ex->resident_count(1)) +
                              " expert_slots_primary=" + std::to_string(ex->resident_count(0)) + " " + kv) : kv;
    if (m.context_room() > 0)
        words += " " + core::kv_room_word(core::LoadProgress::cuda(0), m.context_room(), m.context());
    return words;
}

std::string tp2_kv_pool_line(const DsModel& m, const std::vector<model::ModelSession::CardKv>& kv_cards) {
    char line[256];
    const core::KvPool &p0 = m.kv_pool(0).pool, &p1 = m.kv_pool(1).pool;
    const uint64_t b0 = !kv_cards.empty() ? kv_cards[0].bytes : 0;
    const uint64_t b1 = kv_cards.size() > 1 ? kv_cards[1].bytes : 0;
    std::snprintf(line, sizeof line,
                  "KV pool GPU%d %.0f/%.0f MiB free (backs %.0f MiB), GPU%d %.0f/%.0f MiB free (backs %.0f MiB)",
                  m.tp_device(0), (double) p0.free() / 1048576.0, (double) p0.budget() / 1048576.0,
                  (double) b0 / 1048576.0, m.tp_device(1), (double) p1.free() / 1048576.0,
                  (double) p1.budget() / 1048576.0, (double) b1 / 1048576.0);
    return line;
}

std::vector<model::ModelSession::CardKv> tp2_kv_unmapped_by_card(const DsModel& m) {
    std::vector<model::ModelSession::CardKv> out;
    for (int r = 0; r < kTpRanks; ++r)
        if (const uint64_t held = m.kv_pool(r).reservoir.free_bytes(); held > 0)
            out.push_back({m.tp_device(r), held});
    return out;
}

model::Result tp2_prefill_chunk(DsModel& m, const model::PrefillRequest& r, const Tp2RankCtx ctx[2],
                                std::unique_ptr<Tp2Prefill>& prefill, std::vector<int32_t>& hist,
                                int64_t& kv_valid, int64_t whole_from, DsparkDrafter* drafter,
                                int feat_first, float* dfeat_drafter, int& tap_rows,
                                int64_t& feat_pos0, int& feat_n, bool& staged,
                                const std::function<void(int64_t)>& sync_rewind,
                                const std::function<bool(int64_t, std::string&)>& flush_features,
                                const std::function<bool(int64_t, std::string&)>& ensure_all_positions,
                                const std::function<bool(const int32_t*, int, int64_t,
                                                         const std::function<void(int)>&,
                                                         const std::function<bool()>&, std::string&)>& step_prompt) {
    if (!prefillp::may_resume(r.pos, (int64_t) hist.size(), whole_from))
        return {model::Status::Error, "deepseek41/tp2: cannot resume inside short prefill rows"};
    sync_rewind(r.pos);
    std::string err;
    if (!flush_features(r.pos, err)) return {model::Status::Error, err};
    if (r.n_tokens <= 0) return {};
    if (r.n_tokens == 1 || r.n_tokens <= prefillp::kStepPrompt) {
        if (prefill && !r.more) {
            std::string se;
            (void) sync_both_streams(m, ctx[0].stream, ctx[1].stream, se);
            prefill.reset();
        }
        return step_prompt(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)
            ? model::Result{} : model::Result{model::Status::Error, err};
    }
    if (!ensure_all_positions(r.pos + r.n_tokens, err)) return {model::Status::Error, err};
    if (!prefill) {
        prefill = make_tp2_prefill(m, ctx, prefillp::kGridChunk, err);
        if (!prefill) return {model::Status::Error, err.empty() ? "deepseek41/tp2: cannot open lockstep prefill" : err};
    }
    if (drafter && dfeat_drafter) {
        const int n_embd = m.geo().n_embd, ff = drafter->feature_floats();
        // run() reads the call in sub-chunks: the rows of its last kDsparkWindow tokens land side by side in dfeat_drafter.
        // `row0` is the running sub-chunk's first token in the call, `next` the one after it
        const int tail = std::max(r.n_tokens - kDsparkWindow, 0);
        prefill->layer_tap = [drafter, feat_first, dfeat_drafter, n_embd, ff, tail, &tap_rows, row0 = 0, next = 0](
                                 int il, const float* x, int T, void* st) mutable {
            if (il == feat_first) {
                drafter->after_staging(st);
                row0 = next;
                next += T;
            }
            const int slot = drafter->feature_slot(il);
            if (slot < 0 || next <= tail) return;
            const int skip = std::max(tail - row0, 0), at = row0 + skip - tail;
            tap_rows = next - tail;
            dspark_hc_mean(x + (size_t) skip * (size_t) kHcMult * (size_t) n_embd, T - skip, n_embd,
                           dfeat_drafter + (size_t) at * (size_t) ff + (size_t) slot * (size_t) n_embd, ff, st);
        };
    } else {
        prefill->layer_tap = nullptr;
    }
    tap_rows = 0;
    if (!prefill->run(r.tokens, r.n_tokens, r.pos, hist, err, r)) {
        std::string se;
        (void) sync_both_streams(m, ctx[0].stream, ctx[1].stream, se);
        prefill.reset();
        tap_rows = 0;
        return {model::Status::Error, err.empty() ? "deepseek41/tp2: lockstep prefill failed" : err};
    }
    kv_valid = (int64_t) hist.size();
    if (drafter && tap_rows > 0) {
        staged = false; feat_pos0 = kv_valid - tap_rows; feat_n = tap_rows; tap_rows = 0;
        if (!flush_features(kv_valid, err)) return {model::Status::Error, err};
    }
    if (!r.more) {
        std::string se;
        (void) sync_both_streams(m, ctx[0].stream, ctx[1].stream, se);
        prefill.reset();
    }
    return {};
}

}  // namespace basalt::models::deepseek41
