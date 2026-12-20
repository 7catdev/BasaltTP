// src/models/mistral5/prompt_tp2_helpers.hpp - arena layout, per-rank GEMM/staging helpers, and sliced AR bridge for
// Mistral 5 TP=2 prefill (included only by prompt_tp2.cpp).
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5::tp_pf {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

constexpr uint64_t kBlasWorkspace = 32ull << 20;
constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 64 * kMiB;
constexpr int kTpMaxChunk = 16384;

inline bool pf_bf16_streams_env() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_M5_TP_PF_BF16_STREAMS");
        return e && e[0] == '1';
    }();
    return v;
}

/// BASALT_M5_TP_PF_1PASS_ROUTE=1|0 picks the one-pass (BF16 hi) or two-pass (hi + lo) router; unset, `dflt`.
inline bool pf_one_pass_route(bool dflt) {
    const char* e = std::getenv("BASALT_M5_TP_PF_1PASS_ROUTE");
    if (e && (e[0] == '0' || e[0] == '1')) return e[0] == '1';
    return dflt;
}

/// BASALT_M5_TP_PF_W4A4=1: the routed experts' W_up reads MXFP4 latent planes on the SM120 mxf4nvf4 W4A4 tensor cores
/// (W_down stays W4A8). Opt-in: the latent is rounded to E2M1 instead of E4M3.
inline bool pf_w4a4_env() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_M5_TP_PF_W4A4");
        return e && e[0] == '1';
    }();
    return v;
}

inline void* stream_row_ptr(void* base, int64_t r0, int64_t E, bool bf16_streams) {
    const size_t off = (size_t) r0 * (size_t) kStreams * (size_t) E;
    return bf16_streams ? static_cast<void*>(static_cast<uint16_t*>(base) + off)
                        : static_cast<void*>(static_cast<float*>(base) + off);
}

inline void pf_embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, void* streams,
                             bool bf16_streams, cudaStream_t st) {
    if (bf16_streams) embed_streams_bf16(table, tokens, rows, width, static_cast<uint16_t*>(streams), st);
    else embed_streams(table, tokens, rows, width, static_cast<float*>(streams), st);
}

inline void pf_stream_step(void* streams, const float* update, const float* update2, const float* write,
                           const float* retain, float max_forget, const PfStreamRead* reads, int n_reads, float eps,
                           int rows, int width, bool bf16_streams, cudaStream_t st) {
    if (bf16_streams)
        stream_step_bf16_streams(static_cast<uint16_t*>(streams), update, update2, write, retain, max_forget, reads,
                                 n_reads, eps, rows, width, st);
    else
        stream_step_pf(static_cast<float*>(streams), update, update2, write, retain, max_forget, reads, n_reads, eps,
                       rows, width, st);
}

struct TpStaged {
    int k = 0;
    const uint8_t* host = nullptr;
    uint64_t bytes = 0;
    bool batch = false;
};

struct TpRankPf {
    Work w;
    ExpertBufs eb;
    cudaStream_t copy = nullptr, moe_st = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {}, staged = nullptr, mtp_staged = nullptr, fork_ev = nullptr, moe_done = nullptr;
    void* blas = nullptr;
    void* blas_ws = nullptr;
    std::vector<void*> bufs;
    int32_t *bounds1 = nullptr, *blk1 = nullptr;
    int plan_rows = 0;
    void* xq = nullptr;
    uint16_t* xb = nullptr;
    uint16_t* xb_slice = nullptr;   // 1-slice BF16 staging [kSliceMaxRows][E] for fused stream_step -> gdp.ab
    void* xq_lat = nullptr;
    void* gdp_xq_h = nullptr;       // #3388 side-stream MoE hidden planes aliased inside dead_pool
    float* gdp_ex_rows = nullptr;   // #3388 side-stream MoE outputs aliased inside dead_pool
    void* sp_plane[2] = {};         // sequence-parallel: two slice-compact MXFP8 planes [R][E] (sp_plane_bytes)
    float* sp_iq = nullptr;         // sequence-parallel: the indexer's gathered query rows [R][idx_heads * idx_dim]
    uint16_t* sp_peer_ab = nullptr; // sequence-parallel: peer rank's head-sharded gdp.ab weights [n_gdp][abw][E]
    float* sp_ab_send = nullptr;    // sequence-parallel: own-row staging for peer rank's gdp.ab [sp_stream_rows][lab]
    const void** up_ptrs = nullptr;
    const void** dn_ptrs = nullptr;
    int32_t *ids_skip = nullptr, *ids_mine = nullptr;
    uint8_t* pf_mask = nullptr;
    uint8_t* staging = nullptr;
    int stage_n = 0;
    std::vector<std::vector<TpStaged>> ram;
    std::vector<void*> pass_streams;
    std::vector<int32_t*> pass_io;
    std::vector<void*> batch_dst;
    std::vector<const void*> batch_src;
    std::vector<size_t> batch_len;
    bool batch_ok = true;
};

inline size_t align256(size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; }

// Sequence-parallel layout: a rank's residual streams hold only its own rows (at most sp_stream_rows(R), and any chunk
// of < 256 rows that runs replicated), and two MXFP8 planes of slice-compact activations alternate between exchanges.
inline int sp_stream_rows(int R) { return std::max(std::min(R, 256), (((R + 1) / 2 + 127) / 128) * 128); }
inline size_t sp_plane_bytes(int64_t R, int64_t E) {
    return mx::act_bytes(R, E) + (size_t) bk::TpSync::kMaxSlices * 512;
}

// Aliased TP=2 prefill scratch layout: buffers dead during gdp_scan_prompt_tp2 (xr, xa, upd, routed, latn, xq, xb)
// sit contiguously in dead_pool so #3388 side-stream expert_products aliases (gdp_xq_h, gdp_ex_rows) over them with
// zero conflict against w.proj, w.conv, w.ab, w.go, w.gn, w.lat, w.ids, w.rw, or p.xq_lat.
template <class A>
void lay_tp_pf_work(Work& w, const Geometry& g, int R, int64_t context, bool need_xln, A&& a,
                    bool bf16_streams = false, int stream_rows = 0) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    const size_t srows = (size_t) (stream_rows > 0 ? stream_rows : R);
    w.streams = (float*) a(srows * (size_t) kStreams * (size_t) E * (bf16_streams ? 2u : 4u));
    const int64_t pw = std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(),
                                          (int64_t) g.n_head * g.head_dim + 2 * g.head_dim, 2 * E});
    const size_t proj_b = std::max<size_t>({(size_t) R * (size_t) pw * 4, ExpertBufs::hidden_bytes(g, R),
                                            (size_t) R * (size_t) g.n_expert * 4});
    w.proj = (float*) a(proj_b);
    w.rlog = w.proj;                                            // disjoint: rlog used only in route_pf before experts/mixer
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    const int64_t conv_n = std::max<int64_t>({(int64_t) R * g.gdp.conv_cols(), att, P * g.n_latent});
    w.conv = f(conv_n);
    w.att = w.conv;
    w.ex_rows = w.conv;                                         // SDSA path: latent_peer_sum finishes before sdsa starts
    w.ab = f((int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n()));
    const int64_t out = std::max<int64_t>((int64_t) R * g.gdp.out_cols(), idx);
    w.go = f(out), w.gn = f(out);
    w.xln = need_xln ? f((int64_t) R * E) : nullptr;            // on P2P, aliased to w.routed in lay_tp_pf_arena
    w.iq = w.go, w.qf = w.gn;
    w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qw = f((int64_t) R * kIdxMaxHeads);
    w.rw = f(P), w.lat = f((int64_t) R * g.n_latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.score_cap = std::max<int64_t>((int64_t) kRows * context, (int64_t) 1 << 24);
    w.pass = (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

template <class A>
void lay_tp_pf_arena(const Mistral5Model& m, TpRankPf& p, int rows, bool need_xln, A&& a, bool bf16_streams = false,
                     bool sp = false) {
    const Geometry& g = m.local_geo();
    const int64_t R = rows, E = g.n_embd, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * E);
    lay_tp_pf_work(p.w, g, rows, m.context(), need_xln, a, bf16_streams, sp ? sp_stream_rows(rows) : 0);
    const size_t xq_b = mx::act_bytes(R, wide);
    const size_t sc_b = align256((size_t) p.w.score_cap * 4);
    const size_t sel_b = align256((size_t) p.w.pass * g.top_k * 4);
    const size_t top_b = align256(std::max<size_t>(idx_topk_scratch_bytes(p.w.pass, g.top_k, m.context()), 256));
    const size_t xq_tot = std::max(xq_b, sc_b + sel_b + top_b);
    const size_t dead_sum = 4 * align256((size_t) R * E * 4) + align256((size_t) R * LT * 4) + align256(xq_tot) +
                            align256((size_t) R * E * 2);
    const size_t gdp_xh_b = align256(ExpertBufs::hidden_bytes(g, R));
    const size_t gdp_ex_b = align256((size_t) P * LT * 4);
    uint8_t* dead_pool = static_cast<uint8_t*>(a(std::max(dead_sum, gdp_xh_b + gdp_ex_b)));
    size_t dcur = 0;
    auto take_d = [&](size_t b) -> uint8_t* { uint8_t* q = dead_pool + dcur; dcur += align256(b); return q; };
    p.w.xr = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.xa = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.xf = p.w.xa;
    p.w.upd = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.routed = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.hn = p.w.routed;
    if (!need_xln) p.w.xln = p.w.routed;
    p.w.latn = reinterpret_cast<float*>(take_d((size_t) R * LT * 4));
    uint8_t* xq_base = take_d(xq_tot);
    p.xq = xq_base;
    p.w.scores = reinterpret_cast<float*>(xq_base);
    p.w.sel = reinterpret_cast<int32_t*>(xq_base + sc_b);
    p.w.top_scr = xq_base + sc_b + sel_b;
    p.xb = reinterpret_cast<uint16_t*>(take_d((size_t) R * E * 2));
    p.gdp_xq_h = dead_pool;
    p.gdp_ex_rows = reinterpret_cast<float*>(dead_pool + gdp_xh_b);
    p.bounds1 = (int32_t*) a(8);
    p.blk1 = (int32_t*) a(8);
    p.eb.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    p.eb.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.eb.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.eb.tok = (int32_t*) a((size_t) P * 4);
    p.eb.dst = (int32_t*) a((size_t) P * 4);
    p.eb.exp = (int32_t*) a((size_t) P * 4);
    p.eb.xq_h = p.w.proj;
    p.xq_lat = a(mx::act_bytes(R, LT));
    p.up_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.dn_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.ids_skip = (int32_t*) a((size_t) P * 4);
    p.ids_mine = (int32_t*) a((size_t) P * 4);
    p.pf_mask = (uint8_t*) a((size_t) g.n_moe * g.n_expert);
    // 1-slice BF16 buffer (max slice rows = (R + 1) / 2, capped at 4096) for fused stream_step -> preab_slice.
    const int64_t sl_cap = std::min<int64_t>(R, 4096);
    p.xb_slice = (uint16_t*) a((size_t) sl_cap * E * 2);
    p.blas_ws = a(kBlasWorkspace);
    if (sp) {
        p.sp_plane[0] = a(sp_plane_bytes(R, E));
        p.sp_plane[1] = a(sp_plane_bytes(R, E));
        p.sp_iq = (float*) a((size_t) R * g.idx_heads * g.idx_dim * 4);
        int n_gdp = 0;
        for (const BlockWeights& bk_w : m.blocks(0))
            if (bk_w.b.kind == Kind::Gdp) ++n_gdp;
        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
        const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
        p.sp_peer_ab = n_gdp > 0 ? (uint16_t*) a((size_t) n_gdp * (size_t) abw * (size_t) E * 2) : nullptr;
        p.sp_ab_send = n_gdp > 0 ? (float*) a((size_t) sp_stream_rows(rows) * (size_t) lab * 4) : nullptr;
    } else {
        p.sp_plane[0] = p.sp_plane[1] = nullptr;
        p.sp_iq = nullptr;
        p.sp_peer_ab = nullptr;
        p.sp_ab_send = nullptr;
    }
}

inline uint64_t rank_work_bytes(const Mistral5Model& m, int rows, bool need_xln, bool bf16_streams = false,
                                bool sp = false) {
    TpRankPf tmp;
    uint64_t off = 0;
    alignas(256) static uint8_t mark[256];
    lay_tp_pf_arena(m, tmp, rows, need_xln, [&](size_t b) -> void* {
        off += align256(b);
        return mark;
    }, bf16_streams, sp);
    const uint64_t arena = core::cuda_malloc_bytes(off);
    const uint64_t sl_elems = (uint64_t) rows * (uint64_t) m.local_geo().n_embd;
    return arena + (sl_elems / 2) * 8 + 8 * kMiB;
}

inline cudaError_t alloc_rank_pf(const Mistral5Model& m, TpRankPf& p, int rows, int stage_n, bool need_xln,
                                 bool bf16_streams = false, bool sp = false) {
    uint64_t off = 0;
    alignas(256) static uint8_t mark[256];
    lay_tp_pf_arena(m, p, rows, need_xln, [&](size_t b) -> void* {
        off += align256(b);
        return mark;
    }, bf16_streams, sp);
    uint8_t* arena = nullptr;
    if (const cudaError_t e = cudaMalloc((void**) &arena, off); e != cudaSuccess) return e;
    p.bufs.push_back(arena);
    uint64_t cur = 0;
    lay_tp_pf_arena(m, p, rows, need_xln, [&](size_t b) -> void* {
        uint8_t* ptr = arena + cur;
        cur += align256(b);
        return ptr;
    }, bf16_streams, sp);
    p.plan_rows = 0, p.stage_n = stage_n;
    if (stage_n > 0) {
        const size_t bytes = 2 * (size_t) stage_n * m.stage_slot() + 4096;
        if (const cudaError_t e = cudaMalloc((void**) &p.staging, bytes); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

inline void free_rank_pf(TpRankPf& p) {
    if (p.blas) cublasSetWorkspace((cublasHandle_t) p.blas, nullptr, 0);
    for (void* ptr : p.bufs) cudaFree(ptr);
    p.bufs.clear();
    if (p.staging) cudaFree(p.staging);
    p.staging = nullptr, p.blas_ws = nullptr, p.stage_n = 0, p.w = Work{}, p.eb = ExpertBufs{}, p.plan_rows = 0;
    p.sp_plane[0] = p.sp_plane[1] = nullptr, p.sp_iq = nullptr, p.sp_peer_ab = nullptr, p.sp_ab_send = nullptr;
    p.pass_streams.clear(); p.pass_io.clear(); p.ram.clear();
}

inline void plan_rows_pf(TpRankPf& p, int rows, cudaStream_t st) {
    if (rows == p.plan_rows) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(p.bounds1, b, 8, cudaMemcpyHostToDevice, st);
    mx::plan_blocks(p.bounds1, 1, p.blk1, st);
    p.plan_rows = rows;
}

inline mx::Product one_pf(const TpRankPf& p, const Mx8& m, const void* act, int rows) {
    mx::Product pr;
    pr.base = m.w, pr.w_rows = m.rows, pr.w_cols = m.K, pr.n = 1;
    pr.act = act, pr.act_rows = rows, pr.bounds = p.bounds1, pr.blk_off = p.blk1;
    pr.blocks = mx::max_blocks(rows, 1);
    return pr;
}

inline void mx8_pf_act(TpRankPf& p, const Mx8& m, const void* act, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, act, rows, false, st);
        return;
    }
    plan_rows_pf(p, rows, st);
    mx::Product pr = one_pf(p, m, act, rows);
    pr.dst = y, pr.ld_dst = m.rows;
    mx::run(pr, st);
}

inline void mx8_pf(TpRankPf& p, const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, m.K, m.K, p.xq, st);
    mx8_pf_act(p, m, p.xq, rows, y, st);
}

inline void mlp_pf_act(const Mistral5Model& mod, TpRankPf& p, const Mx8& up, const Mx8& down, const void* act, int rows,
                       float* y, cudaStream_t st) {
    if (mx::dense_relu2_fits(up.K, up.w, up.rows, p.eb.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, act, rows, mod.local_geo().clamp, p.eb.xq_h, st);
    } else {
        plan_rows_pf(p, rows, st);
        mx::Product u = one_pf(p, up, act, rows);
        u.relu2_act = p.eb.xq_h, u.relu2_rows = rows, u.relu2_cap = mod.local_geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, p.eb.xq_h, rows, false, st);
        return;
    }
    plan_rows_pf(p, rows, st);
    mx::Product d = one_pf(p, down, p.eb.xq_h, rows);
    d.dst = y, d.ld_dst = down.rows;
    mx::run(d, st);
}

inline void mlp_pf(const Mistral5Model& mod, TpRankPf& p, const Mx8& up, const Mx8& down, const float* x, int rows,
                   float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, up.K, up.K, p.xq, st);
    mlp_pf_act(mod, p, up, down, p.xq, rows, y, st);
}

inline void gemm_xb_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y,
                       bool accumulate, cudaStream_t st, const uint16_t* a_bf16 = nullptr) {
    const cublasHandle_t h = (cublasHandle_t) p.blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, p.blas_ws, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const uint16_t* a = a_bf16 ? a_bf16 : p.xb;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF,
                                          (int) K, a, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 TP=2 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

inline void bf16_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y,
                    int64_t ld_y, cudaStream_t st, int64_t ldx = 0, const uint16_t* x_bf16 = nullptr) {
    if (x_bf16) {
        gemm_xb_pf(p, w, n_out, K, rows, y, ld_y, false, st, x_bf16);
        return;
    }
    if (ldx <= 0) ldx = K;
    if (ldx == K) bk::f32_to_bf16_bulk(x, p.xb, (int64_t) rows * K, st);
    else f32_to_bf16_strided(x, ldx, p.xb, rows, K, st);
    gemm_xb_pf(p, w, n_out, K, rows, y, ld_y, false, st);
}

inline void route_pf(const Geometry& g, TpRankPf& p, const float* x, int rows, const uint16_t* router,
                     const float* bias, const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids,
                     float* rw, float* lat, cudaStream_t st, uint16_t* x_bf16_mut = nullptr, bool one_pass = false) {
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    uint16_t* xb = x_bf16_mut ? x_bf16_mut : p.xb;
    if (!x_bf16_mut) bk::f32_to_bf16_bulk(x, xb, n, st);
    gemm_xb_pf(p, lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st, xb);
    gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, false, st, xb);
    if (!one_pass) {
        bf16_lo(x, xb, n, st);
        gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, true, st, xb);
    }
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

/// The latent rows' planes the routed experts' W_up reads: MXFP4 (act_bytes_fp4) under pf_w4a4_env, else MXFP8.
inline void quantize_lat_pf(const float* lat, int64_t rows, int64_t LT, void* dst, cudaStream_t st) {
    if (pf_w4a4_env()) mx::quantize_tokens_fp4(lat, rows, LT, LT, dst, st);
    else mx::quantize_tokens(lat, rows, LT, LT, dst, st);
}

/// expert_products (prompt.cpp) of `rows` rows on the latent planes quantize_lat_pf wrote; under pf_w4a4_env the same
/// sort and products with W_up on the W4A4 kernel (act_fp4), W_down unchanged (W4A8 on the MXFP8 H planes).
inline void expert_products_pf(const Geometry& g, const ExpertBufs& b, const void* const* up_ptrs,
                               const void* const* dn_ptrs, const void* xq_lat, const int32_t* ids, int rows, float* out,
                               cudaStream_t st, bool colmajor_down) {
    const auto* up_blobs = reinterpret_cast<const unsigned long long*>(up_ptrs);
    const auto* dn_blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs);
    const int64_t max_pairs = (int64_t) rows * g.n_used;
    if (!pf_w4a4_env()) {
        expert_products(g, b, up_blobs, dn_blobs, xq_lat, rows, ids, rows, max_pairs, out, st, colmajor_down);
        return;
    }
    const int NE = g.n_expert;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;
    up.blobs = up_blobs, up.w_rows = g.n_ff_exp, up.w_cols = g.n_latent, up.n = NE;
    up.act = xq_lat, up.act_rows = rows, up.act_fp4 = true, up.w_mxfp4 = true;
    up.bounds = b.bounds, up.blk_off = b.blk, up.blocks = mx::max_blocks_w4(max_pairs, NE), up.ids = b.tok;
    up.relu2_act = b.xq_h, up.relu2_rows = max_pairs, up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr, dn.act_fp4 = false;
    dn.blobs = dn_blobs, dn.w_rows = g.n_latent, dn.w_cols = g.n_ff_exp;
    dn.act = b.xq_h, dn.act_rows = max_pairs, dn.ids = nullptr, dn.dst_ids = b.dst;
    dn.dst = out, dn.ld_dst = g.n_latent, dn.colmajor_w4 = colmajor_down;
    mx::run(dn, st);
}

inline void issue_rank_pf(const Mistral5Model& m, TpRankPf& p, int l) {
    if (!p.staging) return;
    const int b = l & 1;
    const uint64_t slot = m.stage_slot();
    cudaStreamWaitEvent(p.copy, p.done[b], 0);
    auto flush_batch = [&] {
        if (p.batch_dst.empty()) return;
        if (!(p.batch_ok && core::memcpy_batch_async(p.batch_dst, p.batch_src, p.batch_len, p.copy))) {
            p.batch_ok = false;
            for (size_t i = 0; i < p.batch_dst.size(); ++i)
                cudaMemcpyAsync(p.batch_dst[i], p.batch_src[i], p.batch_len[i], cudaMemcpyHostToDevice, p.copy);
        }
        p.batch_dst.clear(); p.batch_src.clear(); p.batch_len.clear();
    };
    for (const TpStaged& x : p.ram[(size_t) l]) {
        uint8_t* to = p.staging + ((size_t) b * p.stage_n + x.k) * slot;
        if (x.batch) {
            p.batch_dst.push_back(to); p.batch_src.push_back(x.host); p.batch_len.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, p.copy);
        }
    }
    flush_batch();
    cudaEventRecord(p.copied[b], p.copy);
}

inline void start_rank_pf(const Mistral5Model& m, TpRankPf& p, cudaStream_t st) {
    if (!p.staging) return;
    cudaEventRecord(p.done[0], st);
    cudaEventRecord(p.done[1], st);
    for (int l = 0; l < std::min(2, m.local_geo().n_moe); ++l) issue_rank_pf(m, p, l);
}

// The SDSA prefill kernels a long prompt picks by size, each launched once on zeroed caches in the first `cap` bytes of
// warm_rank_pf's scratch (no extra VRAM): idx_scores_kernel<true> (over 32 MiB of scores), the decode scorer (<= 8
// rows), the sampled top-k (>= 16 rows of >= 16K keys), the chunked top-k with its one- and two-level merges and its
// over-8K-key chunks (a tail group of few rows over >= 32K keys), and the attention of 32 rows of top_k keys. A module
// first loaded there stalls the context until the cold-expert H2D in flight drains (34.8 ms on pp16384's first SDSA).
inline void warm_sdsa_pf(const Mistral5Model& m, const BlockWeights& b, uint8_t* scratch, size_t cap, cudaStream_t st) {
    const Geometry& g = m.local_geo();
    const int H = g.idx_heads, TK = g.top_k, SR = 1024, AR = 32;
    const int64_t KB = 16384, ld_q = b.sdsa.qkv.rows, qd = (int64_t) g.n_head * g.head_dim;
    int dev = 0, sms = 1;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        (void) cudaGetLastError();
    const int few = std::clamp(sms / 3, 1, 64);   // sms / few >= 3 chunks of over 8K keys each at 64K keys
    size_t cur = 0;
    auto take = [&](size_t bytes) {
        uint8_t* q = scratch + cur;
        cur += align256(bytes);
        return q;
    };
    float* scores = reinterpret_cast<float*>(take((size_t) SR * KB * 4));   // 64 MiB, then every top-k's scores
    float* qf = reinterpret_cast<float*>(take((size_t) SR * H * g.idx_dim * 4));
    float* qw = reinterpret_cast<float*>(take((size_t) SR * H * 4));
    int32_t* pos = reinterpret_cast<int32_t*>(take((size_t) (SR + 128) * 4));
    int32_t* sel = reinterpret_cast<int32_t*>(take((size_t) std::max(AR, few) * TK * 4));
    float* q = reinterpret_cast<float*>(take((size_t) AR * ld_q * 4));
    float* att = reinterpret_cast<float*>(take((size_t) AR * qd * 4));
    uint8_t* kv = take((size_t) KB * kv_row_bytes(m.kv_fmt()));
    uint8_t* idx = take((size_t) KB * kIdxRowBytes);
    void* tscr = take(std::max({idx_topk_scratch_bytes(1, TK, 4 * KB), idx_topk_scratch_bytes(1, TK, 8 * KB),
                                idx_topk_scratch_bytes(few, TK, 4 * KB)}));
    if (cur > cap || TK >= KB) return;
    // pos: [0, SR) the last of 16K keys, [SR, SR + 64) of 64K, SR + 64 of 128K.
    std::vector<int32_t> pos_h((size_t) SR + 128, (int32_t) KB - 1);
    std::fill(pos_h.begin() + SR, pos_h.begin() + SR + 64, (int32_t) (4 * KB - 1));
    pos_h[(size_t) SR + 64] = (int32_t) (8 * KB - 1);
    cudaMemsetAsync(scratch, 0, cur, st);
    cudaMemcpyAsync(pos, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, st);
    const SdsaCache sc{kv, idx, m.kv_fmt(), 0};
    idx_scores(qf, qw, pos, SR, H, TK, sc, KB, scores, KB, st);
    idx_scores(qf, qw, pos, 1, H, TK, sc, KB, scores, KB, st);
    cudaMemsetAsync(scores, 0, (size_t) SR * KB * 4, st);
    idx_topk(scores, KB, pos, 16, TK, KB, sel, nullptr, st);
    idx_topk(scores, 4 * KB, pos + SR, 1, TK, 4 * KB, sel, tscr, st);
    idx_topk(scores, 8 * KB, pos + SR + 64, 1, TK, 8 * KB, sel, tscr, st);
    idx_topk(scores, 4 * KB, pos + SR, few, TK, 4 * KB, sel, tscr, st);
    cudaMemsetAsync(sel, 0, (size_t) AR * TK * 4, st);   // every selected key in the 16K-row cache
    sdsa_attend_rows(q, ld_q, pos, sel, AR, g.n_head, TK, 0.0625f, sc, att, st);
    cudaStreamSynchronize(st);   // pos_h stays alive until its copy has landed
}

// Warm ALL prefill CUDA kernels & cuBLAS on a tiny temporary 256-row arena (freed immediately) so Rep 1 hits
// zero lazy-load context syncs behind start_rank_pf H2D.
inline void warm_rank_pf(const Mistral5Model& m, TpRankPf& rk, int r, bool bf16_streams = false) {
    const cudaStream_t st = m.stream(r);
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, W = 256;
    TpRankPf tmp;
    tmp.blas = rk.blas;
    if (alloc_rank_pf(m, tmp, W, 0, false) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    Work& w = tmp.w;
    cudaMemsetAsync(tmp.bufs[0], 0, 16 * kMiB, st);
    cudaMemsetAsync(w.streams, 0, (size_t) W * kStreams * E * 4, st);
    cudaMemsetAsync(w.xa, 0, (size_t) W * E * 4, st);
    cudaMemsetAsync(tmp.xb, 0, (size_t) W * E * 2, st);
    cudaMemsetAsync(w.ids, 0xff, (size_t) g.n_used * 4, st);
    const BlockWeights& b0 = m.blocks(r)[0];
    const StreamRead rd{m.readout(r), m.output_norm(r), w.hn, nullptr};
    const PfStreamRead prd{{m.readout(r), m.output_norm(r), w.hn, nullptr, nullptr}, tmp.xq};
    cudaMemsetAsync(w.io, 0, 64, st);
    embed_streams(m.embedding(), w.io, 1, E, w.streams, st);
    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, g.rms_eps, W, E, st);
    stream_step_bf16_halves(w.streams, tmp.xb, tmp.xb, b0.attn.write, b0.attn.retain, g.max_forget, &rd, 1,
                            g.rms_eps, 1, E, st);
    const auto* fp8_z = reinterpret_cast<const uint8_t*>(tmp.xb);
    stream_step_fp8_halves(w.streams, fp8_z, fp8_z, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget, &rd, 1,
                           g.rms_eps, 1, E, st);
    if (bf16_streams) {
        auto* bs = reinterpret_cast<uint16_t*>(w.streams);
        embed_streams_bf16(m.embedding(), w.io, 1, E, bs, st);
        stream_step_bf16_streams(bs, nullptr, nullptr, nullptr, nullptr, g.max_forget, &prd, 1, g.rms_eps, 1, E, st);
        stream_step_fp8_halves_bf16_streams(bs, fp8_z, fp8_z, fp8_z, fp8_z, b0.attn.write, b0.attn.retain,
                                            g.max_forget, &prd, 1, g.rms_eps, 1, E, st);
        stream_step_bf16_halves_bf16_streams(bs, tmp.xb, tmp.xb, b0.attn.write, b0.attn.retain, g.max_forget, &prd, 1,
                                             g.rms_eps, 1, E, st);
    } else {
        stream_step_pf(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &prd, 1, g.rms_eps, 1, E, st);
        stream_step_fp8_halves_pf(w.streams, fp8_z, fp8_z, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget,
                                  &prd, 1, g.rms_eps, 1, E, st);
        stream_step_bf16_halves_pf(w.streams, tmp.xb, tmp.xb, b0.attn.write, b0.attn.retain, g.max_forget, &prd, 1,
                                   g.rms_eps, 1, E, st);
        stream_step_sp_pf(w.streams, w.xa, w.xa, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget, &prd, 1,
                          g.rms_eps, 1, E, st);
    }
    f32_to_bf16_strided(w.xa, E, tmp.xb, 1, E, st);
    bf16_lo(w.xa, tmp.xb, E, st);
    add(w.xa, w.xa, w.upd, E, st);
    mtp_concat(w.xa, w.xa, m.output_norm(r), m.output_norm(r), g.rms_eps, 1, E, w.upd, st);
    bk::rms_norm_rows(w.xa, m.output_norm(r), 1, E, g.rms_eps, w.upd, st);
    const BlockWeights *b_gdp = nullptr, *b_moe = nullptr, *b_sdsa = nullptr;
    if (b0.b.kind == Kind::Gdp) {
        b_gdp = &b0;
        const GdpShape& gs = g.gdp;
        const int64_t abw = (int64_t) gs.heads * (1 + gs.n), lab = abw + (int64_t) gs.heads * gs.rec_n();
        mx8_pf(tmp, b0.gdp.in, w.xa, W, w.proj, st);
        bf16_pf(tmp, b0.gdp.ab.w, abw, E, w.xa, W, w.ab, lab, st);
        cudaMemsetAsync(w.upd, 0, (size_t) gs.heads * kGdpV * kGdpK * 4, st);
        cudaMemsetAsync(w.proj, 0, (size_t) W * b0.gdp.in.rows * 4, st);
        cudaMemsetAsync(w.ab, 0, (size_t) W * lab * 4, st);
        gdp_conv_prep_gram_prompt(w.proj, b0.gdp.in.rows, b0.gdp.conv, w.upd, W, gs, w.conv, nullptr, w.ab, lab,
                                  b0.gdp.a_log, b0.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, b0.gdp.in.rows, 0, w.upd, 1, 1, gs, st);
        gdp_scan_prompt_tp2(w.conv, w.ab, lab, w.upd, w.upd, 1, gs, w.go, st);
        gdp_scan_tc_tp2(w.conv, w.ab, lab, w.upd, w.upd, W, gs, w.go, st, w.proj, (size_t) W * b0.gdp.in.rows * 4);
        gdp_gate_norm_mxfp8(w.go, w.proj + gs.conv_cols(), b0.gdp.in.rows, b0.gdp.norm, g.rms_eps, W, gs, tmp.xq, st);
        mx8_pf_act(tmp, b0.gdp.out, tmp.xq, W, w.upd, st);
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.b.kind == Kind::Mlp) {
            mlp_pf(m, tmp, bk_w.up, bk_w.down, w.xa, W, w.upd, st);
            break;
        }
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.moe.layer < 0) continue;
        b_moe = &bk_w;
        bk::RouterArgs ra;
        ra.n_expert = g.n_expert, ra.n_embd = E, ra.k = g.n_used, ra.weight_scale = g.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        route_pf(g, tmp, w.xa, W, bk_w.moe.router.w, bk_w.moe.bias, ra, bk_w.moe.lat_down.w, w.rlog, w.ids, w.rw,
                 w.lat, st);
        gemm_xb_pf(tmp, bk_w.moe.lat_up.w, E, g.n_latent / 2, W, w.routed, E, false, st,
                   reinterpret_cast<const uint16_t*>(w.latn));
        mlp_pf(m, tmp, bk_w.moe.sh_up, bk_w.moe.sh_down, w.xa, W, w.upd, st);
        break;
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.b.kind != Kind::Sdsa) continue;
        b_sdsa = &bk_w;
        bf16_pf(tmp, bk_w.sdsa.idx_kw.w, bk_w.sdsa.idx_kw.rows, E, w.xa, W, w.kw, bk_w.sdsa.idx_kw.rows, st);
        mx8_pf(tmp, bk_w.sdsa.qkv, w.xa, W, w.proj, st);
        const int64_t warm_kb = 8448;
        const int warm_r = 16;
        const size_t kv_bytes = (size_t) warm_kb * kv_row_bytes(m.kv_fmt());
        const size_t idx_bytes = (size_t) warm_kb * kIdxRowBytes;
        const size_t sc_bytes = (size_t) warm_r * warm_kb * sizeof(float);
        uint8_t* dummy_kv = nullptr;
        if (cudaMalloc(&dummy_kv, kv_bytes + idx_bytes + sc_bytes) == cudaSuccess) {
            cudaMemsetAsync(dummy_kv, 0, kv_bytes + idx_bytes + sc_bytes, st);
            SdsaCache sc{dummy_kv, dummy_kv + kv_bytes, m.kv_fmt(), 0};
            float* d_scores = reinterpret_cast<float*>(dummy_kv + kv_bytes + idx_bytes);
            const int64_t qd = (int64_t) g.n_head * g.head_dim;
            int32_t pos_h[16];
            for (int i = 0; i < warm_r; ++i) pos_h[i] = (int32_t) (warm_kb - 1);
            cudaMemcpyAsync(w.io, pos_h, sizeof(pos_h), cudaMemcpyHostToDevice, st);
            cudaMemsetAsync(w.sel, 0, (size_t) warm_r * g.top_k * 4, st);
            bk::layernorm_rows(w.xa, bk_w.sdsa.q_norm, bk_w.sdsa.q_norm_b, 1, E, g.idx_eps, w.xln, st);
            kv_store(w.proj + qd, w.proj + qd + g.head_dim, bk_w.sdsa.qkv.rows, w.io, 1, sc, st);
            idx_prepare(w.iq, w.kw, bk_w.sdsa.idx_kw.rows, bk_w.sdsa.k_norm, bk_w.sdsa.k_norm_b, g.idx_eps, w.io, 1,
                        g.idx_heads, 0.1f, sc, w.qf, w.qw, st);
            idx_scores(w.qf, w.qw, w.io, warm_r, g.idx_heads, g.top_k, sc, warm_kb, d_scores, warm_kb, st);
            idx_topk(d_scores, warm_kb, w.io, warm_r, g.top_k, warm_kb, w.sel, nullptr, st);
            sdsa_attend_rows(w.proj, bk_w.sdsa.qkv.rows, w.io, w.sel, 1, g.n_head, g.top_k, 0.0625f, sc, w.att, st);
            cudaStreamSynchronize(st);
            cudaFree(dummy_kv);
        }
        break;
    }
    cudaMemsetAsync(tmp.up_ptrs, 0, (size_t) g.n_expert * sizeof(void*), st);
    cudaMemsetAsync(tmp.dn_ptrs, 0, (size_t) g.n_expert * sizeof(void*), st);
    cudaMemsetAsync(w.ids, 0xff, (size_t) W * g.n_used * 4, st);
    cudaMemsetAsync(tmp.pf_mask, 0, (size_t) g.n_expert, st);
    split_peer_ids(w.ids, tmp.pf_mask, tmp.ids_skip, tmp.ids_mine, g.n_used, st);
    // The production latent quantize and products (W_up on W4A4 under BASALT_M5_TP_PF_W4A4=1).
    quantize_lat_pf(w.lat, W, g.n_latent, tmp.xq_lat, st);
    const bool colmajor_dn = m.tp_experts() && m.tp_experts()->sparse_down();
    expert_products_pf(g, tmp.eb, tmp.up_ptrs, tmp.dn_ptrs, tmp.xq_lat, w.ids, W, w.ex_rows, st, colmajor_dn);
    latent_peer_sum(w.ex_rows, w.rw, w.ids, 1, g.n_used, g.n_latent, w.lat, st);
    rms_norm_bf16_halves_kshard(tmp.xb, tmp.xb + g.n_latent / 2, m.output_norm(r), 1, g.n_latent, r, g.rms_eps,
                                reinterpret_cast<uint16_t*>(w.upd), st);
    rms_norm_fp8_halves_kshard(fp8_z, fp8_z, fp8_z, fp8_z, m.output_norm(r), 1, g.n_latent, r, g.rms_eps,
                               reinterpret_cast<uint16_t*>(w.upd), st);
    cudaStreamSynchronize(st);
    free_rank_pf(tmp);
    // Warm large-N cuBLAS BF16 GEMM tile variants (sliced N=1856/2048 and full N=14856/16384) in a 240 MiB scratch buffer.
    uint8_t* scratch = nullptr;
    if (cudaMalloc(&scratch, 240 * kMiB) == cudaSuccess) {
        cudaMemsetAsync(scratch, 0, 240 * kMiB, st);
        tmp.blas_ws = scratch + 208 * kMiB;
        const uint16_t* xb_big = reinterpret_cast<const uint16_t*>(scratch);
        float* out_big = reinterpret_cast<float*>(scratch + 96 * kMiB);
        if (b_gdp) {
            const GdpShape& gs = g.gdp;
            const int64_t abw = (int64_t) gs.heads * (1 + gs.n), lab = abw + (int64_t) gs.heads * gs.rec_n();
            for (int nr : {1856, 1857, 2048, 14856, 16384})
                gemm_xb_pf(tmp, b_gdp->gdp.ab.w, abw, E, nr, out_big, lab, false, st, xb_big);
        }
        if (b_moe) {
            for (int nr : {1856, 1857, 2048, 14856, 16384}) {
                gemm_xb_pf(tmp, b_moe->moe.router.w, g.n_expert, E, nr, out_big, g.n_expert, false, st, xb_big);
                gemm_xb_pf(tmp, b_moe->moe.lat_down.w, g.n_latent, E, nr, out_big, g.n_latent, false, st, xb_big);
            }
            const uint16_t* xb_lat = reinterpret_cast<const uint16_t*>(scratch);
            float* out_lat = reinterpret_cast<float*>(scratch + 16 * kMiB);
            for (int nr : {14856, 16384})
                gemm_xb_pf(tmp, b_moe->moe.lat_up.w, E, g.n_latent / 2, nr, out_lat, E, false, st, xb_lat);
        }
        if (b_sdsa)
            for (int nr : {14856, 16384})
                gemm_xb_pf(tmp, b_sdsa->sdsa.idx_kw.w, b_sdsa->sdsa.idx_kw.rows, E, nr, out_big,
                           b_sdsa->sdsa.idx_kw.rows, false, st, xb_big);
        if (b_sdsa) warm_sdsa_pf(m, *b_sdsa, scratch, 208 * kMiB, st);
        cudaStreamSynchronize(st);
        cublasSetWorkspace((cublasHandle_t) tmp.blas, nullptr, 0);
        tmp.blas_ws = nullptr;
        cudaFree(scratch);
    } else {
        (void) cudaGetLastError();
    }
}

// One 256-row BF16 and FP8 sliced all-reduce and SP exchange on both ranks, so their kernels are loaded before
// start_rank_pf queues the cold-expert H2D: a lazily loaded module stalls the context until in-flight copies drain.
// Symmetric on both ranks (every begin has its end), it leaves the pair's epochs and events as a real exchange does.
inline void warm_tp_exchange(Mistral5Model& m, TpRankPf& rk0, TpRankPf& rk1) {
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, LT = g.n_latent, W = 256;
    auto run = [&](int r, TpRankPf& p) {
        const cudaStream_t st = m.stream(r);
        const bk::TpSync& sync = m.tp_pf(r);
        cudaMemsetAsync(p.w.upd, 0, (size_t) W * E * 4, st);
        if (bk::tp_sliced_bf16_fits(sync, W, LT)) {
            const bk::TpSlicedBf16 sl = bk::tp_sliced_begin_bf16(p.w.upd, W, LT, sync, st);
            for (int s = 0; s < sl.slices; ++s) {
                const uint16_t *lo = nullptr, *hi = nullptr;
                bk::tp_sliced_slice_bf16(sl, s, sync, st, lo, hi);
            }
            bk::tp_sliced_end_bf16(sl, sync, st);
        }
        if (bk::tp_sliced_fp8_fits(sync, W, E)) {
            const bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(p.w.upd, W, E, sync, st);
            for (int s = 0; s < sl.slices; ++s) {
                const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                bk::tp_sliced_slice_fp8(sl, s, sync, st, lc, ls, hc, hs);
            }
            bk::tp_sliced_end_fp8(sl, sync, st);
        }
        bk::TpSpPlan pl{};
        if (bk::tp_sp_plan(sync, W, E, W, pl)) {
            const bk::TpSp op = bk::tp_sp_begin(pl, p.w.upd, nullptr, sync, st);
            for (int s = pl.own_lo(r); s < pl.own_hi(r); ++s) {
                const uint8_t *qc = nullptr, *qs = nullptr;
                bk::tp_sp_peer_partial(op, s, sync, st, qc, qs);
                bk::tp_sp_push(op, s, nullptr, 0, sync, st);
            }
            bk::tp_sp_end(op, sync, st);
        }
        cudaStreamSynchronize(st);
    };
    m.tp_worker().run_pair([&] { run(0, rk0); }, [&] { run(1, rk1); });
}

template <class Produce, class Between, class OnSlice>
bool sliced_ar_step(const float* in_f32, const float* in_f32_2, float* scratch_xln, float* tmp_f32, void* streams,
                    const float* write, const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                    float eps, int rows, int E, bool f32_ag, bool fp8_ag, bool bf16_streams, const bk::TpSync& sync,
                    cudaStream_t st, Produce&& produce, Between&& between, OnSlice&& on_slice,
                    const uint16_t* slice_bf16_base = nullptr, void* slice_mxfp8_base = nullptr) {
    auto slice_reads = [&](int r0, int sn, PfStreamRead (&sr)[2], bool allow_mx) {
        for (int j = 0; j < n_reads; ++j) {
            sr[j] = reads[j];
            sr[j].out = reads[j].out ? reads[j].out + (size_t) r0 * E : nullptr;
            if (reads[j].out_bf16) {
                // If out_bf16 points to the 1-slice buffer (slice_bf16_base), keep offset 0 when sn <= 4096; else offset by r0.
                if (slice_bf16_base && reads[j].out_bf16 == slice_bf16_base)
                    sr[j].out_bf16 = sn <= 4096 ? reads[j].out_bf16 : nullptr;
                else
                    sr[j].out_bf16 = reads[j].out_bf16 + (size_t) r0 * E;
            }
            sr[j].out_mxfp8 = (allow_mx && slice_mxfp8_base && reads[j].out_mxfp8 == slice_mxfp8_base)
                                  ? slice_mxfp8_base
                                  : nullptr;
        }
    };
    if (fp8_ag && !f32_ag && bk::tp_sliced_fp8_fits(sync, rows, E)) {
        bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(in_f32, rows, E, sync, st, std::forward<Produce>(produce), in_f32_2);
        between();
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_fp8_rows(sl, s, r0, sn);
            const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
            bk::tp_sliced_slice_fp8(sl, s, sync, st, lc, ls, hc, hs);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, true);
            void* sptr = stream_row_ptr(streams, r0, E, bf16_streams);
            if (bf16_streams)
                stream_step_fp8_halves_bf16_streams(static_cast<uint16_t*>(sptr), lc, ls, hc, hs, write, retain,
                                                    max_forget, sr, n_reads, eps, sn, E, st);
            else
                stream_step_fp8_halves_pf(static_cast<float*>(sptr), lc, ls, hc, hs, write, retain, max_forget, sr,
                                          n_reads, eps, sn, E, st);
            on_slice(r0, sn);
        }
        bk::tp_sliced_end_fp8(sl, sync, st);
        return true;
    } else if (!f32_ag && bk::tp_sliced_bf16_fits(sync, rows, E)) {
        bk::TpSlicedBf16 sl = bk::tp_sliced_begin_bf16(in_f32, rows, E, sync, st, std::forward<Produce>(produce), in_f32_2);
        between();
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_bf16_rows(sl, s, r0, sn);
            const uint16_t *lo = nullptr, *hi = nullptr;
            bk::tp_sliced_slice_bf16(sl, s, sync, st, lo, hi);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, true);
            void* sptr = stream_row_ptr(streams, r0, E, bf16_streams);
            if (bf16_streams)
                stream_step_bf16_halves_bf16_streams(static_cast<uint16_t*>(sptr), lo, hi, write, retain, max_forget,
                                                     sr, n_reads, eps, sn, E, st);
            else
                stream_step_bf16_halves_pf(static_cast<float*>(sptr), lo, hi, write, retain, max_forget, sr, n_reads,
                                           eps, sn, E, st);
            on_slice(r0, sn);
        }
        bk::tp_sliced_end_bf16(sl, sync, st);
        return true;
    } else if (f32_ag) {
        auto prod_wrap = [&](int r0, int sn) {
            produce(r0, sn);
            if (in_f32_2) add(in_f32 + (size_t) r0 * E, in_f32_2 + (size_t) r0 * E,
                              const_cast<float*>(in_f32) + (size_t) r0 * E, (int64_t) sn * E, st);
        };
        bk::TpSlicedF32 sl = bk::tp_sliced_begin_f32(in_f32, scratch_xln, rows, E, sync, st, prod_wrap);
        between();
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_f32_rows(sl, s, r0, sn);
            const float* o32 = bk::tp_sliced_slice_f32(sl, s, sync, st);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, false);
            pf_stream_step(stream_row_ptr(streams, r0, E, bf16_streams), o32, nullptr, write, retain, max_forget, sr,
                           n_reads, eps, sn, E, bf16_streams, st);
        }
        bk::tp_sliced_end_f32(sl, sync, st);
        return false;
    } else {
        auto prod_wrap = [&](int r0, int sn) {
            produce(r0, sn);
            if (in_f32_2) add(in_f32 + (size_t) r0 * E, in_f32_2 + (size_t) r0 * E,
                              const_cast<float*>(in_f32) + (size_t) r0 * E, (int64_t) sn * E, st);
        };
        uint16_t* out16 = reinterpret_cast<uint16_t*>(scratch_xln);
        bk::TpSliced sl = bk::tp_sliced_begin(in_f32, out16, rows, E, sync, st, prod_wrap);
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_rows(sl, s, r0, sn);
            const uint16_t* s16 = bk::tp_sliced_slice(sl, s, sync, st);
            bf16_to_f32_bulk(s16, tmp_f32 + (size_t) r0 * E, (int64_t) sn * E, st);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, false);
            pf_stream_step(stream_row_ptr(streams, r0, E, bf16_streams), tmp_f32 + (size_t) r0 * E, nullptr, write,
                           retain, max_forget, sr, n_reads, eps, sn, E, bf16_streams, st);
        }
        bk::tp_sliced_end(sl, sync, st);
        between();
        return false;
    }
}

}  // namespace basalt::models::mistral5::tp_pf
