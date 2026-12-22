// src/models/deepseek41/prompt_tp2_batch.hpp - Batched TP=2 long-prompt prefill for DeepSeek-V4.1 STQ/EXL3 packs.
//
// Reuses AttnBatch (TP=2 sharded, sparse_mqa_tc kBlockHeads=16), hc_mixes_prompt (tiled cp.async), MMQ shared expert
// and Engram projections, and a balanced 50/50 split of CPU-owned STQ/EXL3 experts streamed from pinned RAM onto both
// cards in parallel (exl3_expert_grouped_v8 for resident small experts, fused exl3_expert_grouped for streamed small
// experts, and double-buffered FP16 dequant + cuBLAS GEMM for large experts). Workspace is allocated per run (borrowing
// temporarily via DsTpExpertStore::lend when needed for large chunks) and freed/reclaimed on exit.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/models/deepseek41/tp_config.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "models/deepseek41/engram_tp2.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/session_tp2.hpp"
#include "models/deepseek41/tp2_host_plan.hpp"
#include "models/deepseek41/tp_experts.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41::tp2_batch {

constexpr int kFastChunkRows = 1024, kFastSharedRows = 512, kFastFusedRows = 24, kFastRateBuckets = 32;
constexpr int kFastEngramStride = 256, kFastEngramTile = 256, kFastRecoverWaitMs = 10000;
constexpr uint64_t kFastIdxBudgetTight = 32ull << 20, kFastIdxBudgetWide = 48ull << 20;
constexpr uint64_t kFastSafetyBytes = 256ull << 20;
constexpr uint64_t kFastMinArenaKeep = 256ull << 20, kFastSegBytes = 32ull << 20;

inline bool fast_prefill_enabled() {
    const char* s = std::getenv("BASALT_TP2_FAST_PREFILL");
    if (!s || s[0] == '\0') return true;
    return std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0 && std::strcmp(s, "off") != 0;
}
inline std::string cuda_err(const char* what, cudaError_t e) {
    return std::string("deepseek41/tp2 fast prefill: ") + what + ": " + cudaGetErrorString(e);
}
inline uint64_t align256(uint64_t b) { return (b + 255) & ~uint64_t(255); }
inline uint64_t round_up_seg(uint64_t b) { return (b + kFastSegBytes - 1) / kFastSegBytes * kFastSegBytes; }
inline int pick_attn_sub(int s, int max_sub) { return std::clamp(((std::min(s, max_sub) + 15) / 16) * 16, 16, max_sub); }

struct alignas(32) FusedPlan {
    unsigned long long ptr = 0;
    int32_t start[2] = {0, 0};
    int32_t ng = 0;
};

/// The F32 values of the widest BF16 router gate (0: every gate is F32). A long chunk's scores come from f32_rows_dot, whose
/// bits bf16_rows_dot (tf32 tensor cores) does not give, so a BF16 gate widens to a layer's scratch first.
inline size_t bf16_gate_floats(const DsModel& m) {
    const Geometry& g = m.geo();
    for (int il = 0; il < g.n_layers; ++il)
        if (const DevTensor* t = m.tp_tensor(0, il, "ffn_gate_inp.weight"); t && t->type == 30) return (size_t) g.n_expert * (size_t) g.n_embd;
    return 0;
}

struct FastPlan {
    int chunk_s = 0, attn_sub = 0, sh_rows = 0, eng_tile = 0, ident_len = 0;
    size_t idx_budget = 0, x_f16_chunk_bytes = 0, h_f16_chunk_bytes = 0, gu_bytes = 0, ex_rows_bytes = 0, v8_plan_words = 0;
    uint64_t max_blob_bytes = 0, total_bytes = 0, lend[kTpRanks] = {0, 0};
};

inline FastPlan build_dims(const DsModel& m, int s, int attn_sub, size_t idx_budget, int local_shexp_ff,
                           uint64_t max_blob_bytes, int local_heads, int local_groups) {
    namespace mmq = basalt::prefill::mmq;
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd, ff = (size_t) g.n_ff_exp, nf = (size_t) local_shexp_ff;
    FastPlan p;
    p.chunk_s = s; p.attn_sub = attn_sub; p.idx_budget = idx_budget;
    p.sh_rows = std::min(kFastSharedRows, s);
    p.max_blob_bytes = align256(max_blob_bytes);
    const EngramInfo& en = m.pack().engram;
    const int n_cols = en.present && !en.layers.empty() ? en.hash.n_cols() : 0;
    const int eng_in = n_cols * kFastEngramStride;
    p.ex_rows_bytes = (size_t) kFastChunkRows * n * sizeof(float);
    size_t eng_q8_min = 0;
    if (n_cols > 0) {
        const int max_by_rows = (int) (p.ex_rows_bytes / ((size_t) n_cols * kFastEngramStride * sizeof(float)));
        p.eng_tile = std::max(1, std::min({kFastEngramTile, s, prefillp::kEngramRows / 2, max_by_rows}));
        eng_q8_min = std::max(mmq::q8_bytes(1, eng_in), kernels::native_q8_1_bytes(eng_in, 8));
    }
    p.x_f16_chunk_bytes = std::max<size_t>({(size_t) kFastChunkRows * n * sizeof(uint16_t), mmq::q8_bytes(p.sh_rows, (int) n), eng_q8_min});
    while (n_cols > 0 && p.eng_tile > 1 && mmq::q8_bytes(p.eng_tile, eng_in) > p.x_f16_chunk_bytes) p.eng_tile /= 2;
    p.h_f16_chunk_bytes = std::max<size_t>((size_t) kFastChunkRows * ff * sizeof(uint16_t), mmq::q8_bytes(p.sh_rows, (int) nf));
    p.gu_bytes = std::max<size_t>((size_t) kFastChunkRows * 2 * ff * sizeof(float), 2 * (size_t) p.sh_rows * nf * sizeof(float));
    p.ident_len = std::max({kFastChunkRows, p.sh_rows, p.eng_tile});
    p.v8_plan_words = (12 * (size_t) g.n_expert + 16) & ~size_t(1);
    Tp2AttnBatchCfg atp{0, local_heads, local_groups, attn_sub, idx_budget};
    const uint64_t attn_fixed = attn_batch_fixed_bytes(m.cache_format(), atp);
    const uint64_t dq_bytes = 2ull * (2 * ff * n + n * ff) * sizeof(uint16_t);
    const uint64_t fused_scr = kernels::exl3_expert_scratch_bytes(kFastFusedRows, g.n_embd, g.n_ff_exp);
    const uint64_t ffn_misc = (uint64_t) p.ident_len * 4 + (uint64_t) kFastChunkRows * 4 + (uint64_t) s * (uint64_t) g.n_used * 4 +
                              bf16_gate_floats(m) * sizeof(float) + 32 + 2ull * (uint64_t) p.v8_plan_words * 4 + 2ull * (uint64_t) g.n_expert * sizeof(FusedPlan);
    const uint64_t ffn_fixed = dq_bytes + 2ull * p.max_blob_bytes + p.x_f16_chunk_bytes + p.h_f16_chunk_bytes +
                               p.gu_bytes + p.ex_rows_bytes + fused_scr + ffn_misc;
    const uint64_t S = (uint64_t) s;
    const uint64_t act_tok = S * (11ull * n * sizeof(float) + n * sizeof(uint16_t) +
                                  (3ull * kHcCoef + (uint64_t) g.n_expert + 2ull * (uint64_t) g.n_used) * 4 +
                                  (uint64_t) kHcSplits * (kHcCoef + 1) * 4 + attn_batch_token_bytes());
    p.total_bytes = attn_fixed + ffn_fixed + act_tok;
    return p;
}

inline bool pick_plan(DsModel& m, const uint64_t free_b[kTpRanks], const uint64_t arena_b[kTpRanks], int n,
                      int local_shexp_ff, uint64_t max_blob_bytes, int local_heads, int local_groups,
                      FastPlan& out, std::string& reason) {
    const uint64_t free_min = std::min(free_b[0], free_b[1]);
    const std::vector<int> cands = fast_chunk_sizes(n);
    if (cands.empty()) { reason = "chunk shorter than minimum fast prefill size"; return false; }
    FastPlan best_nolend;
    for (int s : cands) {
        const int subs[2] = {pick_attn_sub(s, 512), pick_attn_sub(s, 256)};
        for (int i = 0; i < (subs[1] < subs[0] ? 2 : 1); ++i) {
            const FastPlan p = build_dims(m, s, subs[i], kFastIdxBudgetTight, local_shexp_ff, max_blob_bytes, local_heads, local_groups);
            if (p.total_bytes + kFastSafetyBytes <= free_min) { best_nolend = p; break; }
        }
        if (best_nolend.chunk_s > 0) break;
    }
    if (n >= fast_lend_min_tokens() && best_nolend.chunk_s < cands.front()) {
        const uint64_t max_lend = tp2_lend_bytes();
        const uint64_t lendable[kTpRanks] = {m.tp_experts()->lendable_bytes(0), m.tp_experts()->lendable_bytes(1)};
        for (int s : cands) {
            if (s <= best_nolend.chunk_s) break;
            const FastPlan p = build_dims(m, s, pick_attn_sub(s, 512), kFastIdxBudgetWide, local_shexp_ff,
                                          max_blob_bytes, local_heads, local_groups);
            const uint64_t need = p.total_bytes + kFastSafetyBytes;
            uint64_t lend[kTpRanks] = {0, 0};
            bool ok = true;
            for (int r = 0; r < kTpRanks; ++r) {
                if (need <= free_b[r]) continue;
                lend[r] = round_up_seg(need - free_b[r]);
                if (lend[r] > max_lend || arena_b[r] < lend[r] + kFastMinArenaKeep || lend[r] > lendable[r]) { ok = false; break; }
            }
            if (ok) { out = p; out.lend[0] = lend[0]; out.lend[1] = lend[1]; return true; }
        }
    }
    if (best_nolend.chunk_s > 0) { out = best_nolend; return true; }
    const FastPlan least = build_dims(m, kFastMinTokens, pick_attn_sub(kFastMinTokens, 256), kFastIdxBudgetTight,
                                      local_shexp_ff, max_blob_bytes, local_heads, local_groups);
    reason = "need " + std::to_string((least.total_bytes + kFastSafetyBytes) >> 20) + " MiB free per card, have " +
             std::to_string(free_min >> 20) + " MiB";
    return false;
}

inline bool check_pack_supported(const DsModel& m, int local_shexp_ff, std::string& reason) {
    namespace mmq = basalt::prefill::mmq;
    const Geometry& g = m.geo();
    for (int il = 0; il < g.n_layers; ++il) {
        if (!layer_is_exl3(m.pack().experts[(size_t) il])) {
            reason = "layer " + std::to_string(il) + " is non-STQ/EXL3";
            return false;
        }
        const DevTensor* gt = m.tp_tensor(0, il, "ffn_gate_shexp.weight");
        const DevTensor* up = m.tp_tensor(0, il, "ffn_up_shexp.weight");
        const DevTensor* dn = m.tp_tensor(0, il, "ffn_down_shexp.weight");
        if (!gt || !up || !dn) { reason = "layer " + std::to_string(il) + " lacks shared expert tensors"; return false; }
        if (!mmq::fits(gt->type, local_shexp_ff) || !mmq::fits(up->type, local_shexp_ff) || !mmq::fits(dn->type, g.n_embd)) {
            reason = "layer " + std::to_string(il) + " shared expert format unsupported by MMQ";
            return false;
        }
    }
    return true;
}

struct FastRank {
    std::vector<void*> dev_allocs, host_allocs;
    std::unique_ptr<AttnBatch> attn;
    std::unique_ptr<basalt::prefill::mmq::Context> mmq_ctx;   // made in init: its block plan lives on the card current then
    cublasHandle_t blas = nullptr;
    cudaStream_t copy_st = nullptr, dq_st = nullptr, ids_st = nullptr;
    cudaEvent_t blob_copied[2] = {}, blob_done[2] = {}, dq_done[2] = {}, dq_free[2] = {};
    cudaEvent_t ids_ev_in = nullptr, ids_ev_out = nullptr, wave_ev[2] = {}, layer_ev[2] = {}, eng_ev[2] = {};
    bool wave_live[2] = {}, layer_live[2] = {}, eng_live[2] = {};
    uint64_t blob_seq = 0, dq_seq = 0;
    int64_t v8_max_rows = 0;
    float *x = nullptr, *kv_dev = nullptr, *x2 = nullptr, *attn_out = nullptr, *moe = nullptr;
    float *cur = nullptr, *sh_out = nullptr, *normed = nullptr, *coef_a = nullptr, *coef_f[2] = {};
    float *hc_ws = nullptr, *rlogits = nullptr, *gate_f32 = nullptr, *rw = nullptr, *gu_chunk = nullptr, *ex_rows = nullptr;
    uint16_t *x_f16_all = nullptr, *dq_gu[2] = {}, *dq_dn[2] = {};
    uint8_t* blob_stage[2] = {};
    void *x_f16_chunk = nullptr, *h_f16_chunk = nullptr, *fused_scr = nullptr;
    int32_t *ids = nullptr, *d_ident = nullptr, *d_tok_wave = nullptr, *d_map = nullptr, *d_sbnd = nullptr;
    uint32_t *d_v8_plan[2] = {}, *h_v8_plan[2] = {};
    FusedPlan *d_fused_plan[2] = {}, *h_fused_plan[2] = {};
    int32_t *h_map[2] = {}, *h_tok[2] = {}, *h_ids_local = nullptr;

    template <class P> bool dev(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(P)) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        dev_allocs.push_back(v); p = static_cast<P*>(v); return true;
    }
    bool dev_bytes(void*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        dev_allocs.push_back(v); p = v; return true;
    }
    template <class P> bool pin(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, count * sizeof(P), cudaHostAllocPortable) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        host_allocs.push_back(v); p = static_cast<P*>(v); return true;
    }
    void destroy(cudaStream_t main_st) noexcept {
        for (cudaStream_t s : {main_st, copy_st, dq_st, ids_st}) if (s) (void) cudaStreamSynchronize(s);
        attn.reset();
        mmq_ctx.reset();
        auto del_ev = [](cudaEvent_t& e) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } };
        for (int i = 0; i < 2; ++i) {
            del_ev(blob_copied[i]); del_ev(blob_done[i]); del_ev(dq_done[i]); del_ev(dq_free[i]);
            del_ev(wave_ev[i]); del_ev(layer_ev[i]); del_ev(eng_ev[i]);
            wave_live[i] = layer_live[i] = eng_live[i] = false;
        }
        del_ev(ids_ev_in); del_ev(ids_ev_out);
        for (cudaStream_t* s : {&copy_st, &dq_st, &ids_st}) if (*s) { (void) cudaStreamDestroy(*s); *s = nullptr; }
        if (blas) { (void) cublasDestroy(blas); blas = nullptr; }
        for (void* p : dev_allocs) (void) cudaFree(p);
        dev_allocs.clear();
        for (void* p : host_allocs) (void) cudaFreeHost(p);
        host_allocs.clear();
    }
    bool init(const DsModel& m, const Tp2RankCtx& ctx, int rank, const FastPlan& p, int local_heads,
              int local_groups, int ctx_len, std::string& err) {
        const Geometry& g = m.geo();
        const size_t n = (size_t) g.n_embd, ff = (size_t) g.n_ff_exp, S = (size_t) p.chunk_s;
        const size_t K = (size_t) g.n_used, SK = S * K, NE = (size_t) g.n_expert;
        AttnCaches ac{m.cache_format(), ctx.ring, ctx.comp_kv, ctx.comp_ik, ctx.st_kv, ctx.st_sc, {ctx.freq[0], ctx.freq[1]}, ctx.rope};
        Tp2AttnBatchCfg atp{rank, local_heads, local_groups, p.attn_sub, p.idx_budget};
        attn = make_attn_batch(m, ac, p.chunk_s, ctx_len, err, atp);
        if (!attn) return false;
        mmq_ctx = std::make_unique<basalt::prefill::mmq::Context>();
        const size_t fused_scr_b = kernels::exl3_expert_scratch_bytes(kFastFusedRows, g.n_embd, g.n_ff_exp);
        bool ok = dev(x, S * kHcMult * n) && dev(kv_dev, S * 5 * n) && dev(cur, S * n) && dev(normed, S * n) &&
                  dev(coef_a, S * kHcCoef) && dev(coef_f[0], S * kHcCoef) && dev(coef_f[1], S * kHcCoef) &&
                  dev(hc_ws, hc_mixes_workspace_floats(p.chunk_s)) && dev(rlogits, S * NE) && dev(rw, SK) && dev(ids, SK) &&
                  dev(x_f16_all, S * n) && dev_bytes(x_f16_chunk, p.x_f16_chunk_bytes) &&
                  dev_bytes(h_f16_chunk, p.h_f16_chunk_bytes) && dev(gu_chunk, p.gu_bytes / sizeof(float)) &&
                  dev(ex_rows, p.ex_rows_bytes / sizeof(float)) && dev_bytes(fused_scr, fused_scr_b) &&
                  dev(d_ident, (size_t) p.ident_len) && dev(d_tok_wave, (size_t) kFastChunkRows) &&
                  dev(d_map, SK) && dev(d_sbnd, 8) && pin(h_ids_local, SK);
        if (const size_t gate = bf16_gate_floats(m); ok && gate > 0) ok = dev(gate_f32, gate);
        if (ok) { x2 = kv_dev; attn_out = moe = kv_dev + S * 4 * n; sh_out = cur; }
        for (int i = 0; ok && i < 2; ++i) {
            ok = dev(dq_gu[i], 2 * ff * n) && dev(dq_dn[i], n * ff) && dev(blob_stage[i], (size_t) p.max_blob_bytes) &&
                 dev(d_v8_plan[i], p.v8_plan_words) && pin(h_v8_plan[i], p.v8_plan_words) &&
                 dev(d_fused_plan[i], NE) && pin(h_fused_plan[i], NE) && pin(h_map[i], SK) && pin(h_tok[i], (size_t) kFastChunkRows) &&
                 cudaEventCreateWithFlags(&blob_copied[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&blob_done[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_done[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&dq_free[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&wave_ev[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&layer_ev[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&eng_ev[i], cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaEventCreateWithFlags(&ids_ev_in, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_out, cudaEventDisableTiming) == cudaSuccess &&
             cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&dq_st, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&ids_st, cudaStreamNonBlocking) == cudaSuccess &&
             cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS;
        if (!ok) { (void) cudaGetLastError(); err = "out of memory allocating batched prefill buffers on rank " + std::to_string(rank); return false; }
        int64_t lo = 0, hi = std::min<int64_t>((int64_t) kFastChunkRows, 65535);
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g.n_embd, g.n_ff_exp) <= p.gu_bytes) lo = mid; else hi = mid - 1;
        }
        v8_max_rows = lo;
        basalt::prefill::mmq::iota(d_ident, (int64_t) p.ident_len, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { err = cuda_err("init iota sync", cudaGetLastError()); return false; }
        return true;
    }
};

struct FastCoord {
    std::atomic<bool> failed{false};
    std::atomic<int> ids_seq{0}, eng_ready{0}, eng_done[2];
    std::vector<int32_t> shared_ids;
    std::string err[kTpRanks];
    bool ok[kTpRanks] = {false, false};
    explicit FastCoord(size_t max_ids) : shared_ids(max_ids, 0) {
        eng_done[0].store(0, std::memory_order_relaxed);
        eng_done[1].store(0, std::memory_order_relaxed);
    }
};

inline void dense_mmq(basalt::prefill::mmq::Context& ctx, const DevTensor& w, int rows, int cols,
                      const void* xq, int nc, const int32_t* sbnd, const int32_t* ident, float* dst, cudaStream_t st, int ld_dst = 0) {
    namespace mmq = basalt::prefill::mmq;
    mmq::Product pr{w.ptr, w.type, rows, cols, mmq::matrix_bytes(w.type, rows, cols), 1, xq, sbnd, ident, nc, nc, dst, ld_dst > 0 ? ld_dst : rows, 0, nullptr};
    ctx.run(pr, st);
}

inline bool run_engram_batch(DsModel& m, int r, int il, int S, const FastPlan& plan, FastRank& rb, FastCoord& coord,
                             std::vector<uint8_t*>& eng_raw_ptr, std::vector<ngram::PleReader::Ticket>& eread,
                             int& eng_seq_io, cudaStream_t st, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const EngramInfo& en = m.pack().engram;
    const int n = m.geo().n_embd, n_cols = en.hash.n_cols(), in = n_cols * kFastEngramStride;
    PromptHost& host = m.prompt_host();
    const size_t tile_floats = (size_t) plan.eng_tile * (size_t) n_cols * kFastEngramStride;
    for (size_t k = 0; k < en.layers.size(); ++k) {
        if (en.layers[k] != il) continue;
        if (r == 0 && eread[k].id) { if (!m.engram_reader().collect(eread[k], err)) return false; eread[k] = {}; }
        const DevTensor *kvw = m.tp_tensor(r, il, "engram_kv.weight"), *gw = m.tp_tensor(r, il, "engram_gate.weight");
        if (!kvw || !gw) { err = "deepseek41/tp2 fast prefill: layer " + std::to_string(il) + " lacks Engram tensors"; return false; }
        const bool half = tp2_engram_half(*kvw, 5 * n);   // rank r: rows [r * kv_rows, (r + 1) * kv_rows)
        const int kv_rows = half ? 5 * n / 2 : 5 * n;
        const bool use_mmq = mmq::fits(kvw->type, kv_rows);
        for (int t0 = 0; t0 < S; t0 += plan.eng_tile) {
            const int nt = std::min(plan.eng_tile, S - t0), seq = ++eng_seq_io, slot = (seq - 1) & 1;
            float* const h_slot = host.engram_rows + (size_t) slot * tile_floats;
            if (r == 0) {
                for (uint32_t spins = 0; seq >= 3 && coord.eng_done[1].load(std::memory_order_acquire) < seq - 1; ++spins) {
                    if (coord.failed.load(std::memory_order_acquire)) { err = "deepseek41/tp2 fast prefill: Engram abort"; return false; }
                    platform::cpu_relax();
                    if ((spins & 4095u) == 4095u) std::this_thread::yield();
                }
                const size_t nr = (size_t) nt * (size_t) n_cols, step = nr / 4 + 1;
                const uint8_t* raw = eng_raw_ptr[k] + (size_t) t0 * (size_t) n_cols * en.row_bytes;
                auto deq = [&](size_t a, size_t b) {
                    for (size_t i = a; i < b; ++i) engram_row_f32(en.type, en.row_values, raw + i * en.row_bytes, h_slot + i * kFastEngramStride);
                };
                std::vector<std::thread> th;
                for (size_t a = step; a < nr; a += step) th.emplace_back(deq, a, std::min(nr, a + step));
                deq(0, std::min(nr, step));
                for (std::thread& t : th) t.join();
                coord.eng_ready.store(seq, std::memory_order_release);
            } else {
                for (uint32_t spins = 0; coord.eng_ready.load(std::memory_order_acquire) < seq; ++spins) {
                    if (coord.failed.load(std::memory_order_acquire)) { err = "deepseek41/tp2 fast prefill: Engram abort"; return false; }
                    platform::cpu_relax();
                    if ((spins & 4095u) == 4095u) std::this_thread::yield();
                }
            }
            if (rb.eng_live[slot]) {
                const cudaError_t ce = cudaEventSynchronize(rb.eng_ev[slot]);
                rb.eng_live[slot] = false;
                if (ce != cudaSuccess) { err = cuda_err("eng_ev sync", ce); return false; }
            }
            const size_t bytes = (size_t) nt * (size_t) n_cols * kFastEngramStride * sizeof(float);
            cudaError_t ce = cudaMemcpyAsync(rb.ex_rows, h_slot, bytes, cudaMemcpyHostToDevice, st);
            if (ce == cudaSuccess) ce = cudaEventRecord(rb.eng_ev[slot], st);
            if (ce == cudaSuccess) { rb.eng_live[slot] = true; ce = cudaEventSynchronize(rb.eng_ev[slot]); rb.eng_live[slot] = false; }
            if (ce != cudaSuccess) { err = cuda_err("engram H2D/sync", ce); return false; }
            coord.eng_done[r].store(seq, std::memory_order_release);
            float* ekv_tile = rb.kv_dev + (size_t) t0 * 5 * (size_t) n;
            if (use_mmq) {
                const int32_t b[2] = {0, nt};
                put_words(b, rb.d_sbnd, 2, st);
                mmq::quantize(rb.ex_rows, nullptr, rb.x_f16_chunk, kvw->type, in, in, nt, st);
                if (half && !tp2_engram_zero_peer(r, ekv_tile, 5 * n, nt, st, err)) return false;
                dense_mmq(*rb.mmq_ctx, *kvw, kv_rows, in, rb.x_f16_chunk, nt, rb.d_sbnd, rb.d_ident,
                          ekv_tile + (half ? (size_t) r * (size_t) kv_rows : 0), st, 5 * n);
            } else {
                for (int u0 = 0; u0 < nt; u0 += 8)
                    if (!tp2_engram_dense(*kvw, r, rb.ex_rows + (size_t) u0 * (size_t) in, rb.x_f16_chunk,
                                          ekv_tile + (size_t) u0 * 5 * (size_t) n, in, 5 * n, std::min(8, nt - u0), st, err)) return false;
            }
            if (!tp2_engram_join(m, r, *kvw, ekv_tile, 5 * n, nt, st, err)) return false;
            engram_apply(ekv_tile, static_cast<const float*>(gw->ptr), nullptr, nt, EngramArgs{n, 1e-20f},
                         rb.x + (size_t) t0 * kHcMult * (size_t) n, st);
        }
    }
    return true;
}

inline bool run_shared_batch(const DsModel& m, int r, int il, int S, int local_shexp_ff, const FastPlan& plan,
                             FastRank& rb, cudaStream_t st, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const DevTensor *gt = m.tp_tensor(r, il, "ffn_gate_shexp.weight"),
                    *up = m.tp_tensor(r, il, "ffn_up_shexp.weight"),
                    *dn = m.tp_tensor(r, il, "ffn_down_shexp.weight");
    if (!gt || !up || !dn) { err = "deepseek41/tp2 fast prefill: missing shared expert tensors"; return false; }
    const int n = m.geo().n_embd, nf = local_shexp_ff;
    float *const sg = rb.gu_chunk, *const su = rb.gu_chunk + (size_t) plan.sh_rows * (size_t) nf;
    for (int t0 = 0; t0 < S; t0 += plan.sh_rows) {
        const int nc = std::min(plan.sh_rows, S - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, rb.d_sbnd, 2, st);
        mmq::quantize(rb.normed + (size_t) t0 * (size_t) n, nullptr, rb.x_f16_chunk, gt->type, n, n, nc, st);
        dense_mmq(*rb.mmq_ctx, *gt, nf, n, rb.x_f16_chunk, nc, rb.d_sbnd, rb.d_ident, sg, st);
        if (up->type != gt->type) mmq::quantize(rb.normed + (size_t) t0 * (size_t) n, nullptr, rb.x_f16_chunk, up->type, n, n, nc, st);
        dense_mmq(*rb.mmq_ctx, *up, nf, n, rb.x_f16_chunk, nc, rb.d_sbnd, rb.d_ident, su, st);
        mmq::swiglu_clamped_quantize(sg, su, rb.h_f16_chunk, dn->type, nc, nf, m.geo().clamp_shexp[(size_t) il], st);
        dense_mmq(*rb.mmq_ctx, *dn, n, nf, rb.h_f16_chunk, nc, rb.d_sbnd, rb.d_ident, rb.sh_out + (size_t) t0 * (size_t) n, st);
    }
    return true;
}

inline bool run_ffn_stq_batch(DsModel& m, int r, int il, int S, bool do_shared, int local_shexp_ff, int ids_tag,
                              const DsTpExpertStore::LayerLookup& lk0, const DsTpExpertStore::LayerLookup& lk1,
                              const FastPlan& plan, FastRank& rb, FastCoord& coord, cudaStream_t st, std::string& err) {
    const Geometry& g = m.geo();
    const ExpertLayer& el = m.pack().experts[(size_t) il];
    const int n = g.n_embd, ff = g.n_ff_exp, K = g.n_used, NE = g.n_expert, n_ids = S * K;
    const float limit = g.clamp_exp[(size_t) il], one = 1.0f, zero = 0.0f;
    if (r == 0 && (cudaEventRecord(rb.ids_ev_in, st) != cudaSuccess || cudaStreamWaitEvent(rb.ids_st, rb.ids_ev_in, 0) != cudaSuccess ||
                   cudaMemcpyAsync(rb.h_ids_local, rb.ids, (size_t) n_ids * 4, cudaMemcpyDeviceToHost, rb.ids_st) != cudaSuccess ||
                   cudaEventRecord(rb.ids_ev_out, rb.ids_st) != cudaSuccess)) {
        err = cuda_err("ids D2H schedule", cudaGetLastError()); return false;
    }
    cast_f32_to_f16(rb.normed, rb.x_f16_all, (int64_t) S * (int64_t) n, st);
    if (do_shared && !run_shared_batch(m, r, il, S, local_shexp_ff, plan, rb, st, err)) return false;
    if (r == 0) {
        if (const cudaError_t ce = cudaEventSynchronize(rb.ids_ev_out); ce != cudaSuccess) { err = cuda_err("ids D2H sync", ce); return false; }
        std::copy(rb.h_ids_local, rb.h_ids_local + n_ids, coord.shared_ids.begin());
        coord.ids_seq.store(ids_tag, std::memory_order_release);
    } else {
        for (uint32_t spins = 0; coord.ids_seq.load(std::memory_order_acquire) < ids_tag; ++spins) {
            if (coord.failed.load(std::memory_order_acquire)) { err = "deepseek41/tp2 fast prefill: aborted waiting for ids"; return false; }
            platform::cpu_relax();
            if ((spins & 4095u) == 4095u) std::this_thread::yield();
        }
    }
    const int32_t* const all_ids = coord.shared_ids.data();
    std::vector<std::vector<int32_t>> by((size_t) NE);
    for (int p = 0; p < n_ids; ++p) {
        const int32_t e = all_ids[p];
        if (e < 0 || e >= NE) { err = "deepseek41/tp2 fast prefill: bad routed expert id " + std::to_string(e); return false; }
        by[(size_t) e].push_back(p);
    }
    struct Active {
        int e = 0; int64_t ne = 0; kernels::NativeExpertLayout L{};
        const uint8_t *dev_ptr = nullptr, *host_ptr = nullptr; uint64_t ebytes = 0;
    };
    auto exp_work = [](int64_t ne) { return ne > kFastFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne); };
    double load[kTpRanks] = {0.0, 0.0};
    std::vector<int> cpu_active;
    std::vector<uint8_t> assign((size_t) NE, 255);
    for (int e = 0; e < NE; ++e) {
        if (by[(size_t) e].empty()) continue;
        const int64_t ne = (int64_t) by[(size_t) e].size();
        if (lk0.is_local[(size_t) e]) { assign[(size_t) e] = 0; load[0] += exp_work(ne); }
        else if (lk1.is_local[(size_t) e]) { assign[(size_t) e] = 1; load[1] += exp_work(ne); }
        else cpu_active.push_back(e);
    }
    std::sort(cpu_active.begin(), cpu_active.end(), [&](int a, int b) {
        return by[(size_t) a].size() != by[(size_t) b].size() ? by[(size_t) a].size() > by[(size_t) b].size() : a < b;
    });
    for (int e : cpu_active) {
        const int pick = (load[0] < load[1]) ? 0 : (load[1] < load[0]) ? 1 : ((e ^ il) & 1);
        assign[(size_t) e] = (uint8_t) pick;
        load[pick] += exp_work((int64_t) by[(size_t) e].size());
    }
    const DsTpExpertStore::LayerLookup& lk = (r == 0) ? lk0 : lk1;
    std::vector<Active> res_small, other_res, other_ram;
    for (int e = 0; e < NE; ++e) {
        if (assign[(size_t) e] != (uint8_t) r) continue;
        Active ae{e, (int64_t) by[(size_t) e].size(), kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff),
                  nullptr, nullptr, el.blob_size(e)};
        if (ae.L.bytes != ae.ebytes || ae.ebytes > plan.max_blob_bytes) {
            err = "deepseek41/tp2 fast prefill: blob size mismatch at layer " + std::to_string(il) + " expert " + std::to_string(e);
            return false;
        }
        if (lk.is_local[(size_t) e]) {
            ae.dev_ptr = lk.dev_ptr[(size_t) e];
            if (!ae.dev_ptr) { err = "deepseek41/tp2 fast prefill: missing local expert " + std::to_string(e); return false; }
            if (ae.ne <= kFastFusedRows && rb.v8_max_rows >= ae.ne) res_small.push_back(ae); else other_res.push_back(ae);
        } else {
            ae.host_ptr = m.tp_experts()->host_blob(il, e);
            if (!ae.host_ptr) { err = "deepseek41/tp2 fast prefill: missing RAM expert " + std::to_string(e); return false; }
            other_ram.push_back(ae);
        }
    }
    std::vector<Active> other;
    other.reserve(other_res.size() + other_ram.size());
    other.insert(other.end(), other_res.begin(), other_res.end());
    other.insert(other.end(), other_ram.begin(), other_ram.end());

    const int pbuf = il & 1;
    if (rb.layer_live[pbuf]) {
        const cudaError_t ce = cudaEventSynchronize(rb.layer_ev[pbuf]); rb.layer_live[pbuf] = false;
        if (ce != cudaSuccess) { err = cuda_err("layer_ev sync", ce); return false; }
    }
    if (cublasSetStream(rb.blas, st) != CUBLAS_STATUS_SUCCESS) { err = "deepseek41/tp2 fast prefill: cublasSetStream failed"; return false; }
    int wbuf = 0, wave_pos = 0; bool first_wave = true;
    auto prepare_wbuf = [&]() -> bool {
        if (rb.wave_live[wbuf]) {
            const cudaError_t ce = cudaEventSynchronize(rb.wave_ev[wbuf]); rb.wave_live[wbuf] = false;
            if (ce != cudaSuccess) { err = cuda_err("wave_ev sync", ce); return false; }
        }
        std::fill_n(rb.h_map[wbuf], n_ids, -1); return true;
    };
    if (!prepare_wbuf()) return false;
    auto flush_wave = [&]() -> bool {
        cudaError_t ce = cudaMemcpyAsync(rb.d_map, rb.h_map[wbuf], (size_t) n_ids * 4, cudaMemcpyHostToDevice, st);
        if (ce != cudaSuccess) { err = cuda_err("wave map H2D", ce); return false; }
        weighted_sum_tokens(rb.ex_rows, rb.d_map, rb.rw, S, K, n, rb.moe, st, first_wave ? (do_shared ? rb.sh_out : nullptr) : rb.moe);
        if ((ce = cudaEventRecord(rb.wave_ev[wbuf], st)) != cudaSuccess) { err = cuda_err("wave_ev record", ce); return false; }
        rb.wave_live[wbuf] = true; first_wave = false; wave_pos = 0; wbuf ^= 1;
        return prepare_wbuf();
    };
    // Phase 1: resident small experts batched through exl3_expert_grouped_v8 using gu_chunk as scratch.
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            if (wave_pos + res_small[b0].ne > kFastChunkRows && !flush_wave()) return false;
            size_t b1 = b0; int64_t batch_rows = 0; int gu_seen[kFastRateBuckets], d_seen[kFastRateBuckets], n_gu = 0, n_d = 0;
            while (b1 < res_small.size()) {
                const Active& ae = res_small[b1];
                if (b1 > b0 && (batch_rows + ae.ne > rb.v8_max_rows || batch_rows + ae.ne > kFastChunkRows - wave_pos)) break;
                bool gf = false, df = false;
                for (int i = 0; i < n_gu; ++i) gf = gf || (gu_seen[i] == ae.L.gu_type);
                for (int i = 0; i < n_d; ++i) df = df || (d_seen[i] == ae.L.d_type);
                if ((!gf && n_gu >= kFastRateBuckets) || (!df && n_d >= kFastRateBuckets)) break;
                if (!gf) gu_seen[n_gu++] = ae.L.gu_type;
                if (!df) d_seen[n_d++] = ae.L.d_type;
                batch_rows += ae.ne; ++b1;
            }
            const int ng = (int) (b1 - b0), batch_pos = wave_pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1), gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                const Active& ae = res_small[b0 + (size_t) g0];
                ptr[(size_t) g0] = (unsigned long long) ae.dev_ptr; gstart[(size_t) g0] = row_cur;
                vec_off[(size_t) g0] = (uint32_t) (ae.L.bytes - vec_bytes); dn_off[(size_t) g0] = (uint32_t) ae.L.down_off;
                for (int32_t pr : by[(size_t) ae.e]) { rb.h_map[wbuf][pr] = batch_pos + row_cur; rb.h_tok[wbuf][batch_pos + row_cur] = pr / K; ++row_cur; }
            }
            gstart[(size_t) ng] = row_cur;
            kernels::Exl3RateBucket gu_b[kFastRateBuckets], d_b[kFastRateBuckets];
            int nb_gu = 0, nb_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    const int t = res_small[b0 + (size_t) g0].L.gu_type, off = gpos;
                    for (int gi = g0; gi < ng; ++gi) if (!gdone[(size_t) gi] && res_small[b0 + (size_t) gi].L.gu_type == t) { gdone[(size_t) gi] = 1; gu_idx[gpos++] = gi; }
                    gu_b[nb_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    const int t = res_small[b0 + (size_t) g0].L.d_type, off = dpos;
                    for (int gi = g0; gi < ng; ++gi) if (!ddone[(size_t) gi] && res_small[b0 + (size_t) gi].L.d_type == t) { ddone[(size_t) gi] = 1; d_idx[dpos++] = gi; }
                    d_b[nb_d++] = {t, off, dpos - off, 0};
                }
            }
            const size_t o_start = 2 * (size_t) ng, o_ng = o_start + (size_t) ng + 1, o_vec = o_ng + 1;
            const size_t o_dn = o_vec + (size_t) ng, o_gui = o_dn + (size_t) ng, o_di = o_gui + (size_t) ng, tot_w = o_di + (size_t) ng;
            if (plan_off + tot_w > plan.v8_plan_words) { err = "deepseek41/tp2 fast prefill: v8 plan overflow"; return false; }
            uint32_t *const hp = rb.h_v8_plan[pbuf] + plan_off, *const dp = rb.d_v8_plan[pbuf] + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + o_start, gstart.data(), ((size_t) ng + 1) * 4);
            hp[o_ng] = (uint32_t) ng;
            std::memcpy(hp + o_vec, vec_off.data(), (size_t) ng * 4);
            std::memcpy(hp + o_dn, dn_off.data(), (size_t) ng * 4);
            std::memcpy(hp + o_gui, gu_idx.data(), (size_t) ng * 4);
            std::memcpy(hp + o_di, d_idx.data(), (size_t) ng * 4);
            cudaError_t ce = cudaMemcpyAsync(dp, hp, tot_w * 4, cudaMemcpyHostToDevice, st);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(rb.d_tok_wave + batch_pos, rb.h_tok[wbuf] + batch_pos, (size_t) row_cur * 4, cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) { err = cuda_err("v8 plan/tok H2D", ce); return false; }
            kernels::exl3_expert_grouped_v8(n, ff, reinterpret_cast<const unsigned long long*>(dp),
                                            reinterpret_cast<const int32_t*>(dp + o_start), reinterpret_cast<const int32_t*>(dp + o_ng),
                                            rb.d_ident + batch_pos, rb.d_tok_wave + batch_pos, dp + o_vec, dp + o_dn,
                                            reinterpret_cast<const int32_t*>(dp + o_gui), gu_b, nb_gu,
                                            reinterpret_cast<const int32_t*>(dp + o_di), d_b, nb_d,
                                            row_cur, rb.normed, rb.gu_chunk, rb.ex_rows, st, limit);
            plan_off = (plan_off + tot_w + 1) & ~size_t(1); wave_pos += row_cur; b0 = b1;
        }
    }
    // Phase 2: streamed small experts (fused) and large experts (double-buffered FP16 dequant + cuBLAS GEMM).
    for (size_t i = 0; i < other.size(); ++i) {
        const Active& ae = other[i];
        const void* blob_dev = ae.dev_ptr;
        int bslot = -1;
        if (!blob_dev) {
            bslot = (int) (rb.blob_seq++ & 1);
            cudaStreamWaitEvent(rb.copy_st, rb.blob_done[bslot], 0);
            if (const cudaError_t ce = cudaMemcpyAsync(rb.blob_stage[bslot], ae.host_ptr, (size_t) ae.ebytes, cudaMemcpyHostToDevice, rb.copy_st);
                ce != cudaSuccess) { err = cuda_err("expert blob H2D", ce); return false; }
            cudaEventRecord(rb.blob_copied[bslot], rb.copy_st);
            blob_dev = rb.blob_stage[bslot];
        }
        const auto& pairs = by[(size_t) ae.e];
        if (ae.ne <= kFastFusedRows) {
            if (wave_pos + ae.ne > kFastChunkRows && !flush_wave()) return false;
            if (bslot >= 0) cudaStreamWaitEvent(st, rb.blob_copied[bslot], 0);
            const int batch_pos = wave_pos;
            for (int j = 0; j < (int) ae.ne; ++j) { rb.h_map[wbuf][pairs[(size_t) j]] = batch_pos + j; rb.h_tok[wbuf][batch_pos + j] = pairs[(size_t) j] / K; }
            FusedPlan& hp = rb.h_fused_plan[pbuf][i];
            hp.ptr = (unsigned long long) blob_dev; hp.start[0] = 0; hp.start[1] = (int32_t) ae.ne; hp.ng = 1;
            FusedPlan* dp = rb.d_fused_plan[pbuf] + i;
            cudaError_t ce = cudaMemcpyAsync(dp, &hp, sizeof(FusedPlan), cudaMemcpyHostToDevice, st);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(rb.d_tok_wave + batch_pos, rb.h_tok[wbuf] + batch_pos, (size_t) ae.ne * 4, cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) { err = cuda_err("fused plan/tok H2D", ce); return false; }
            kernels::exl3_expert_grouped(ae.L, &dp->ptr, dp->start, &dp->ng, rb.d_ident + batch_pos, rb.d_tok_wave + batch_pos,
                                         1, ae.ne, rb.normed, rb.fused_scr, rb.ex_rows, st, 1, limit);
            if (bslot >= 0) cudaEventRecord(rb.blob_done[bslot], st);
            wave_pos += (int) ae.ne;
            continue;
        }
        const int d = (int) (rb.dq_seq++ & 1);
        if (bslot >= 0) cudaStreamWaitEvent(rb.dq_st, rb.blob_copied[bslot], 0);
        cudaStreamWaitEvent(rb.dq_st, rb.dq_free[d], 0);
        kernels::exl3_dequant_gu_f16(ae.L, blob_dev, rb.dq_gu[d], rb.dq_st);
        kernels::exl3_dequant_down_f16(ae.L, blob_dev, rb.dq_dn[d], rb.dq_st);
        cudaEventRecord(rb.dq_done[d], rb.dq_st);
        if (bslot >= 0) cudaEventRecord(rb.blob_done[bslot], rb.dq_st);
        cudaStreamWaitEvent(st, rb.dq_done[d], 0);
        for (int64_t r0 = 0; r0 < ae.ne;) {
            if (wave_pos == kFastChunkRows && !flush_wave()) return false;
            const int nc = (int) std::min<int64_t>(ae.ne - r0, kFastChunkRows - wave_pos), batch_pos = wave_pos;
            for (int j = 0; j < nc; ++j) { const int32_t pr = pairs[(size_t) (r0 + j)]; rb.h_map[wbuf][pr] = batch_pos + j; rb.h_tok[wbuf][batch_pos + j] = pr / K; }
            if (const cudaError_t ce = cudaMemcpyAsync(rb.d_tok_wave + batch_pos, rb.h_tok[wbuf] + batch_pos, (size_t) nc * 4, cudaMemcpyHostToDevice, st);
                ce != cudaSuccess) { err = cuda_err("large tok H2D", ce); return false; }
            gather_f16(rb.x_f16_all, rb.d_tok_wave + batch_pos, static_cast<uint16_t*>(rb.x_f16_chunk), nc, n, st);
            if (cublasGemmEx(rb.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, rb.dq_gu[d], CUDA_R_16F, n, rb.x_f16_chunk, CUDA_R_16F, n,
                             &zero, rb.gu_chunk, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41/tp2 fast prefill: gate/up GEMM failed"; return false;
            }
            swiglu_interleaved_clamped_f16(rb.gu_chunk, static_cast<uint16_t*>(rb.h_f16_chunk), nc, ff, limit, st);
            if (cublasGemmEx(rb.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, rb.dq_dn[d], CUDA_R_16F, ff, rb.h_f16_chunk, CUDA_R_16F, ff,
                             &zero, rb.ex_rows + (size_t) batch_pos * (size_t) n, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                err = "deepseek41/tp2 fast prefill: down GEMM failed"; return false;
            }
            wave_pos += nc; r0 += nc;
        }
        cudaEventRecord(rb.dq_free[d], st);
    }
    if ((wave_pos > 0 || first_wave) && !flush_wave()) return false;
    if (const cudaError_t ce = cudaEventRecord(rb.layer_ev[pbuf], st); ce != cudaSuccess) { err = cuda_err("layer_ev record", ce); return false; }
    rb.layer_live[pbuf] = true;
    return true;
}

inline void recover_pair(DsModel& m, std::string& err) noexcept {
    m.tp_gate().abort();
    kernels::tp_sync_abort(m.tp_dec(0));
    std::string sync_err;
    if (!kernels::tp_sync_recover(&m.tp_dec(0), kFastRecoverWaitMs, sync_err)) { err = sync_err; return; }
    m.tp_gate().reset();
}

/// Attempts batched TP=2 prefill for tokens[0..n) at pos0. On false with `fell_back == true`, zero prompt/cache state
/// was modified and the caller should fall back to the lockstep S <= 16 path.
inline bool run_fast_tp2(DsModel& m, const Tp2RankCtx ctx[2],
                         const std::function<void(int, const float*, int, void*)>& layer_tap,
                         int drafter_rank, int local_heads, int local_groups, bool split_shexp,
                         int local_shexp_ff, int ctx_len, bool has_engram,
                         const int32_t* tokens, int n, int64_t pos0, std::vector<int32_t>& hist,
                         const model::PrefillCallbacks& callbacks, bool& fell_back, std::string& err) {
    fell_back = false;
    if (n < kFastMinTokens || !fast_prefill_enabled()) { fell_back = true; return false; }
    std::string why;
    if (!check_pack_supported(m, local_shexp_ff, why)) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            basalt::log::info("basalt deepseek41", "tp2 fast prefill unavailable (%s); using lockstep path", why.c_str());
        fell_back = true; return false;
    }
    const Geometry& g = m.geo();
    uint64_t max_blob = 0;
    for (int il = 0; il < g.n_layers; ++il)
        for (int e = 0; e < g.n_expert; ++e) max_blob = std::max<uint64_t>(max_blob, m.pack().experts[(size_t) il].blob_size(e));
    uint64_t free_b[kTpRanks] = {}, arena_b[kTpRanks] = {};
    bool mem_ok = true;
    auto query_r = [&](int r) {
        size_t f = 0, t = 0;
        if (core::gpu_mem_info(&f, &t) != cudaSuccess) { (void) cudaGetLastError(); mem_ok = false; return; }
        free_b[r] = (uint64_t) f; arena_b[r] = (uint64_t) m.tp_experts()->total_bytes(r);
    };
    { core::OnDevice d0(ctx[0].dev); query_r(0); }
    m.tp_worker().run([&] { core::OnDevice d1(ctx[1].dev); query_r(1); });
    if (!mem_ok) { basalt::log::warn("basalt deepseek41", "tp2 fast prefill: gpu_mem_info failed; using lockstep path"); fell_back = true; return false; }
    FastPlan plan;
    if (!pick_plan(m, free_b, arena_b, n, local_shexp_ff, max_blob, local_heads, local_groups, plan, why)) {
        basalt::log::warn("basalt deepseek41", "tp2 fast prefill does not fit (%s); using lockstep path", why.c_str());
        fell_back = true; return false;
    }
    FastRank rb[kTpRanks];
    bool lent_any = false;
    auto cleanup_and_reclaim = [&](std::string& rec_err) noexcept {
        { core::OnDevice d0(ctx[0].dev); rb[0].destroy(ctx[0].stream); }
        m.tp_worker().run([&] { core::OnDevice d1(ctx[1].dev); rb[1].destroy(ctx[1].stream); });
        if (lent_any) {
            for (int r = 0; r < kTpRanks; ++r) {
                std::string re;
                if (!m.tp_experts()->reclaim(r, ctx[r].stream, m.tp_worker(), re) && rec_err.empty()) rec_err = re;
            }
            lent_any = false;
        }
    };
    for (int r = 0; r < kTpRanks; ++r) {
        if (plan.lend[r] == 0) continue;
        std::string le;
        if (!m.tp_experts()->lend(r, plan.lend[r], ctx[r].stream, m.tp_worker(), le)) {
            basalt::log::warn("basalt deepseek41", "tp2 fast prefill: lend failed on rank %d (%s); using lockstep path", r, le.c_str());
            std::string re; cleanup_and_reclaim(re);
            if (!re.empty()) basalt::log::warn("basalt deepseek41", "tp2 fast prefill: reclaim warning: %s", re.c_str());
            fell_back = true; return false;
        }
        lent_any = true;
    }
    bool init_ok[kTpRanks] = {false, false};
    std::string init_err[kTpRanks];
    { core::OnDevice d0(ctx[0].dev); init_ok[0] = rb[0].init(m, ctx[0], 0, plan, local_heads, local_groups, ctx_len, init_err[0]); }
    m.tp_worker().run([&] { core::OnDevice d1(ctx[1].dev); init_ok[1] = rb[1].init(m, ctx[1], 1, plan, local_heads, local_groups, ctx_len, init_err[1]); });
    if (!init_ok[0] || !init_ok[1]) {
        basalt::log::warn("basalt deepseek41", "tp2 fast prefill init failed (%s); using lockstep path", (!init_ok[0] ? init_err[0] : init_err[1]).c_str());
        std::string re; cleanup_and_reclaim(re);
        if (!re.empty()) { err = "deepseek41/tp2 fast prefill reclaim failed: " + re; return false; }
        fell_back = true; return false;
    }
    basalt::log::info("basalt deepseek41", "tp2 fast prefill: %d tokens (sub=%d, attn_sub=%d, idx=%zu MiB, ws=%.0f MiB/card, lend=%llu/%llu MiB)",
                      n, plan.chunk_s, plan.attn_sub, plan.idx_budget >> 20, (double) plan.total_bytes / (1024.0 * 1024.0),
                      (unsigned long long) (plan.lend[0] >> 20), (unsigned long long) (plan.lend[1] >> 20));
    PromptHost& host = m.prompt_host();
    const EngramInfo& en = m.pack().engram;
    const size_t n_embd = (size_t) g.n_embd;
    std::vector<ngram::PleReader::Ticket> eread(has_engram ? en.layers.size() : 0);
    std::vector<uint8_t*> eng_raw_ptr(has_engram ? en.layers.size() : 0, nullptr);
    std::vector<int32_t> eids; std::vector<uint32_t> erows;
    auto finish_eread = [&]() noexcept {
        std::string ignored;
        for (ngram::PleReader::Ticket& t : eread) if (t.id) { (void) m.engram_reader().collect(t, ignored); t = {}; }
    };
    struct Guard { std::function<void()> fn; ~Guard() { if (fn) fn(); } } cleanup_guard{
        [&] { finish_eread(); std::string re; cleanup_and_reclaim(re); if (!re.empty() && err.empty()) err = re; }};
    std::vector<DsTpExpertStore::LayerLookup> lk[kTpRanks];
    lk[0].resize((size_t) g.n_layers); lk[1].resize((size_t) g.n_layers);
    const HcArgs hca{(int) n_embd, 1e-20f, g.hc_eps, g.sinkhorn_iters};
    RouterArgs ra; ra.n_expert = g.n_expert; ra.n_embd = (int) n_embd; ra.k = g.n_used; ra.weight_scale = g.weight_scale;

    for (int off = 0; off < n; off += plan.chunk_s) {
        if (callbacks.stop && callbacks.stop()) break;
        const int S = std::min(plan.chunk_s, n - off);
        const int64_t pos = pos0 + off;
        for (int t0 = 0; t0 < S; t0 += prefillp::kEmbedRows) {
            const int nt = std::min(prefillp::kEmbedRows, S - t0);
            for (int i = 0; i < nt; ++i)
                if (!m.embedding_row(tokens[off + t0 + i], host.embed.data() + (size_t) i * n_embd, err)) return false;
            cudaError_t ce[kTpRanks] = {cudaSuccess, cudaSuccess};
            auto up = [&](int r) {
                ce[r] = cudaMemcpyAsync(rb[r].cur, host.embed.data(), (size_t) nt * n_embd * sizeof(float), cudaMemcpyHostToDevice, ctx[r].stream);
                if (ce[r] == cudaSuccess) {
                    broadcast_streams(rb[r].cur, rb[r].x + (size_t) t0 * kHcMult * n_embd, nt, (int) n_embd, ctx[r].stream);
                    ce[r] = cudaStreamSynchronize(ctx[r].stream);
                }
            };
            m.tp_worker().run_pair([&] { core::OnDevice d0(ctx[0].dev); up(0); }, [&] { core::OnDevice d1(ctx[1].dev); up(1); });
            if (ce[0] != cudaSuccess || ce[1] != cudaSuccess) { err = cuda_err("embedding H2D", ce[0] != cudaSuccess ? ce[0] : ce[1]); return false; }
        }
        if (has_engram) {
            const size_t n_cols = (size_t) en.hash.n_cols();
            const int np = en.hash.n_gram - 1;
            int32_t prev[8] = {0};
            for (int j = 0; j < np; ++j) { const int64_t q = pos - np + j; prev[j] = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0; }
            eids.resize((size_t) S * n_cols); erows.resize((size_t) S * n_cols);
            for (size_t k = 0; k < en.layers.size(); ++k) {
                eng_raw_ptr[k] = host.engram_raw[0].data() + k * host.engram_layer;
                engram_hash(en.hash, (int) k, tokens + off, S, pos, pos == 0 ? nullptr : prev, eids.data());
                for (size_t i = 0; i < (size_t) S * n_cols; ++i) erows[i] = (uint32_t) eids[i];
                eread[k] = m.engram_reader().issue(erows.data(), (size_t) S * n_cols, eng_raw_ptr[k]);
            }
        }
        for (int il = 0; il < g.n_layers; ++il)
            for (int r = 0; r < kTpRanks; ++r) m.tp_experts()->snapshot_layer(r, il, lk[r][(size_t) il]);
        FastCoord coord((size_t) S * (size_t) g.n_used);
        auto run_r = [&](int r) -> bool {
            core::OnDevice here(ctx[r].dev);
            kernels::PdlScope no_pdl(false);
            FastRank& rr = rb[r]; cudaStream_t st = ctx[r].stream; std::string& rerr = coord.err[r]; int eng_seq = 0;
            const auto fail = [&](const std::string& msg) {
                if (rerr.empty()) rerr = msg;
                coord.failed.store(true, std::memory_order_release);
                m.tp_gate().abort(); kernels::tp_sync_abort(m.tp_dec(r)); return false;
            };
            const auto wf = [&](int il, const char* s) -> const float* { const DevTensor* t = m.tp_tensor(r, il, s); return t ? static_cast<const float*>(t->ptr) : nullptr; };
            for (int il = 0; il < g.n_layers; ++il) {
                if (coord.failed.load(std::memory_order_acquire)) return false;
                if (has_engram && !run_engram_batch(m, r, il, S, plan, rr, coord, eng_raw_ptr, eread, eng_seq, st, rerr)) return fail(rerr);
                if (layer_tap && r == drafter_rank) layer_tap(il, rr.x, S, st);
                const float* pre_prev = il > 0 ? rr.coef_f[(il - 1) & 1] : nullptr;
                float* coef_f = rr.coef_f[il & 1];
                const float *ha_fn = wf(il, "hc_attn_fn.weight"), *ha_sc = wf(il, "hc_attn_scale.weight"), *ha_bs = wf(il, "hc_attn_base.weight"),
                            *anorm = wf(il, "attn_norm.weight"), *hf_fn = wf(il, "hc_ffn_fn.weight"), *hf_sc = wf(il, "hc_ffn_scale.weight"),
                            *hf_bs = wf(il, "hc_ffn_base.weight"), *fnorm = wf(il, "ffn_norm.weight");
                const DevTensor* r_w = m.tp_tensor(r, il, "ffn_gate_inp.weight");
                if (!ha_fn || !ha_sc || !ha_bs || !anorm || !hf_fn || !hf_sc || !hf_bs || !fnorm || !r_w)
                    return fail("deepseek41/tp2 fast prefill: missing norm/mHC/router weights at layer " + std::to_string(il));
                hc_mixes_prompt(rr.x, ha_fn, ha_sc, ha_bs, S, hca, rr.hc_ws, rr.coef_a, st);
                if (pre_prev) hc_pre_rms_norm(rr.x, pre_prev, kHcCoef, anorm, S, (int) n_embd, g.rms_eps, rr.cur, rr.normed, st);
                else {
                    // cur holds only the last embedding tiles (each one lands at row 0): take every row from stream 0 of x
                    if (cudaMemcpy2DAsync(rr.cur, n_embd * 4, rr.x, kHcMult * n_embd * 4, n_embd * 4, (size_t) S, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                        return fail(cuda_err("layer 0 stream-0 copy", cudaGetLastError()));
                    rms_norm(rr.cur, anorm, S, (int) n_embd, g.rms_eps, rr.normed, st);
                }
                if (!rr.attn->run(il, pos, S, rr.normed, rr.attn_out, st, rerr)) return fail(rerr);
                if (!m.tp_gate().arrive(r)) return fail("deepseek41/tp2 fast prefill: gate aborted before attn AR");
                kernels::tp_allreduce_f32(rr.attn_out, rr.attn_out, S * (int) n_embd, m.tp_dec(r), st);
                { kernels::PdlScope p(false); hc_post(rr.attn_out, rr.x, rr.coef_a, kHcCoef, S, (int) n_embd, rr.x2, st); }
                hc_mixes_prompt(rr.x2, hf_fn, hf_sc, hf_bs, S, hca, rr.hc_ws, coef_f, st);
                hc_pre_rms_norm(rr.x2, rr.coef_a, kHcCoef, fnorm, S, (int) n_embd, g.rms_eps, rr.cur, rr.normed, st);
                const float* bias = wf(il, "exp_probs_b.bias");
                if (S >= 256 && (n_embd % 32) == 0) {
                    const float* gate = static_cast<const float*>(r_w->ptr);
                    if (r_w->type == 30) kernels::to_f32(static_cast<const uint16_t*>(r_w->ptr), rr.gate_f32, (int64_t) g.n_expert * n_embd, st), gate = rr.gate_f32;
                    kernels::f32_rows_dot(rr.normed, gate, rr.rlogits, S, g.n_expert, (int64_t) n_embd, st);
                    router_select(rr.rlogits, bias, S, ra, rr.ids, rr.rw, st);
                } else route_rows(*r_w, rr.normed, bias, S, ra, rr.rlogits, rr.ids, rr.rw, st);
                if (!run_ffn_stq_batch(m, r, il, S, r == 0 || split_shexp, local_shexp_ff, il + 1, lk[0][(size_t) il], lk[1][(size_t) il], plan, rr, coord, st, rerr))
                    return fail(rerr);
                // Drain each rank's FFN work before meeting at the gate so tp_allreduce_f32's 1s spin timeout never trips on uneven layer latency.
                if (const cudaError_t se = cudaStreamSynchronize(st); se != cudaSuccess) return fail(cuda_err("pre-FFN-AR sync", se));
                if (!m.tp_gate().arrive(r)) return fail("deepseek41/tp2 fast prefill: gate aborted before FFN AR");
                kernels::tp_allreduce_f32(rr.moe, rr.moe, S * (int) n_embd, m.tp_dec(r), st);
                { kernels::PdlScope p(false); hc_post(rr.moe, rr.x2, coef_f, kHcCoef, S, (int) n_embd, rr.x, st); }
            }
            cudaError_t ce = cudaStreamSynchronize(st);
            if (ce != cudaSuccess) return fail(cuda_err("sub-chunk sync", ce));
            if ((ce = cudaGetLastError()) != cudaSuccess) return fail(cuda_err("sub-chunk CUDA error", ce));
            if (kernels::tp_sync_timed_out(m.tp_dec(r))) return fail("deepseek41/tp2 fast prefill: all-reduce timed out or aborted");
            return true;
        };
        m.tp_worker().run_pair([&] { coord.ok[0] = run_r(0); }, [&] { coord.ok[1] = run_r(1); });
        finish_eread();
        if (!coord.ok[0] || !coord.ok[1]) {
            std::string rec_err; recover_pair(m, rec_err);
            err = !coord.ok[0] && !coord.err[0].empty() ? coord.err[0]
                : !coord.ok[1] && !coord.err[1].empty() ? coord.err[1] : "deepseek41/tp2 fast prefill failed";
            if (!rec_err.empty()) err += " (recovery failed: " + rec_err + ")";
            return false;
        }
        hist.insert(hist.end(), tokens + off, tokens + off + S);
        if (callbacks.progress) callbacks.progress(off + S);
    }
    finish_eread();
    cleanup_guard.fn = nullptr;
    std::string re; cleanup_and_reclaim(re);
    if (!re.empty()) { err = "deepseek41/tp2 fast prefill reclaim failed: " + re; return false; }
    return true;
}

}  // namespace basalt::models::deepseek41::tp2_batch
