// src/models/mistral5/prompt_tp2_sp.hpp - sequence-parallel 3-stream residual for Mistral 5 TP=2 prefill (included
// only by prompt_tp2.cpp).
//
// Each rank keeps only its own rows of the residual streams (rank 0 rows [0, n0), rank 1 rows [n0, nr), bk::TpSpPlan).
// Every residual write is one exchange: both ranks produce their partial of every row (peer's slices first, so the
// Q8_0 reduce-scatter of those flies while the own slices are computed), each rank steps its own rows with its exact
// FP32 partial plus the peer's Q8_0 partial (one rounding), the step emits the next consumer's inputs for those rows (an
// MXFP8 plane, the BF16 rows the router and the small BF16 products read), the rank runs the router, gdp.ab or the
// indexer's products on its own rows, and the results are gathered into the peer's buffers at the same places.
// Planes are slice-compact (slice s's MXFP8 rows at sp_plane_off(plan, s)) and alternate between two buffers, so a
// gather never lands in the plane the current exchange's products read.
#pragma once

#include "models/mistral5/prompt_tp2_helpers.hpp"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5::tp_pf {

/// BASALT_M5_TP_PF_NO_SP=1 keeps the replicated residual (the A/B and KLD baseline).
inline bool pf_sp_env() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_M5_TP_PF_NO_SP");
        return !(e && e[0] == '1');
    }();
    return v;
}

/// Copy each rank's head-sharded gdp.ab weights onto the peer rank's SP arena so sp_post computes both own and peer
/// heads from the hot local xb_slice without gathering BF16 attention inputs.
inline void sp_init_peer_ab(const Mistral5Model& m, TpRankPf& rk0, TpRankPf& rk1, int rows) {
    if (!rk0.sp_peer_ab || !rk1.sp_peer_ab) return;
    const Geometry& g = m.local_geo();
    const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
    const int64_t ab_elems = abw * g.n_embd;
    const size_t ab_bytes = (size_t) ab_elems * 2;
    const size_t send_bytes = (size_t) sp_stream_rows(rows) * (size_t) lab * 4;
    m.tp_worker().run_pair(
        [&] {
            for (const BlockWeights& b : m.blocks(1))
                if (b.b.kind == Kind::Gdp)
                    cudaMemcpyPeerAsync(rk0.sp_peer_ab + (size_t) b.state * (size_t) ab_elems, m.device(0),
                                        b.gdp.ab.w, m.device(1), ab_bytes, m.stream(0));
            cudaMemsetAsync(rk0.sp_ab_send, 0, send_bytes, m.stream(0));
        },
        [&] {
            for (const BlockWeights& b : m.blocks(0))
                if (b.b.kind == Kind::Gdp)
                    cudaMemcpyPeerAsync(rk1.sp_peer_ab + (size_t) b.state * (size_t) ab_elems, m.device(1),
                                        b.gdp.ab.w, m.device(0), ab_bytes, m.stream(1));
            cudaMemsetAsync(rk1.sp_ab_send, 0, send_bytes, m.stream(1));
        });
}

inline size_t sp_plane_off(const bk::TpSpPlan& pl, int s) {
    size_t o = 0;
    for (int i = 0; i < s; ++i) o += align256(mx::act_bytes(pl.nr[i], pl.row_elems));
    return o;
}

inline int sp_slice_of(const bk::TpSpPlan& pl, int r0) {
    for (int s = 0; s < pl.slices; ++s)
        if (pl.r0[s] == r0) return s;
    throw std::runtime_error("mistral5 TP=2 SP: produce rows off the plan");
}

/// What the step on a rank's own rows emits: the next block's attention (and router) inputs, or one read into an MXFP8
/// plane (a dense MLP block or the block's own shared expert), or the model's readout into w.hn.
struct SpNext {
    const BlockWeights* nb = nullptr;
    const float* logit = nullptr;
    const float* norm = nullptr;
    bool final = false;
};

struct SpCtx {
    const Mistral5Model& m;
    TpRankPf& p;
    const TpRankPf& peer;
    int rank;
    cudaStream_t st;
    const bk::TpSync& sync;
    bk::TpSpPlan plan;
    int64_t kb;
    float* rgs;
    float* rgconv;
    const std::vector<SdsaCache>& caches;
    bool gdp_overlap;
    bool one_pass_rt;
    int cur = 0;   // the plane holding the current consumer's input
};

inline uint8_t* sp_plane(const TpRankPf& p, int i, const bk::TpSpPlan& pl, int s) {
    return static_cast<uint8_t*>(p.sp_plane[i]) + sp_plane_off(pl, s);
}

inline int sp_reads(SpCtx& c, const SpNext& nx, int s, PfStreamRead (&rd)[2]) {
    Work& w = c.p.w;
    const int64_t E = c.m.local_geo().n_embd, r0 = c.plan.r0[s];
    if (nx.final) {
        rd[0] = {{c.m.readout(c.rank), c.m.output_norm(c.rank), w.hn + r0 * E, nullptr, nullptr}, nullptr};
        return 1;
    }
    void* pl = sp_plane(c.p, c.cur ^ 1, c.plan, s);
    if (!nx.nb) {
        rd[0] = {{nx.logit, nx.norm, nullptr, nullptr, nullptr}, pl};
        return 1;
    }
    const BlockWeights& nb = *nx.nb;
    const bool sdsa = nb.b.kind == Kind::Sdsa;
    const PfStreamRead at{{nb.attn.read, nb.attn_norm, sdsa ? w.xa + r0 * E : nullptr, nullptr, c.p.xb_slice}, pl};
    if (nb.moe.layer < 0) {
        rd[0] = at;
        return 1;
    }
    rd[0] = {{nb.moe.read, nb.moe.norm, c.one_pass_rt ? nullptr : w.xr + r0 * E, nullptr, c.p.xb + r0 * E}, nullptr};
    rd[1] = at;
    return 2;
}

// After the step of own slice s: the products of the next block that only need its own rows, then the copies that
// gather everything the next consumer reads into the peer's buffers.
inline int sp_post(SpCtx& c, const SpNext& nx, int s, bk::TpSpCopy (&cp)[8]) {
    const Geometry& g = c.m.local_geo();
    TpRankPf& p = c.p;
    const TpRankPf& q = c.peer;
    Work& w = p.w;
    const cudaStream_t st = c.st;
    const int64_t E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert, nr = c.plan.rows;
    const int64_t r0 = c.plan.r0[s];
    const int sn = c.plan.nr[s];
    int n = 0;
    auto add = [&](void* dst, const void* src, size_t bytes) { cp[n++] = {dst, src, bytes}; };
    if (nx.final) {
        add(q.w.hn + r0 * E, w.hn + r0 * E, (size_t) sn * E * 4);
        return n;
    }
    add(sp_plane(q, c.cur ^ 1, c.plan, s), sp_plane(p, c.cur ^ 1, c.plan, s), mx::act_bytes(sn, E));
    if (!nx.nb) return n;
    const BlockWeights& nb = *nx.nb;
    if (nb.b.kind == Kind::Gdp) {
        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n), lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
        const int64_t r_off = r0 - c.plan.row0(c.rank);
        const uint16_t* peer_ab = p.sp_peer_ab + (size_t) nb.state * (size_t) abw * (size_t) E;
        bf16_pf(p, nb.gdp.ab.w, abw, E, nullptr, sn, w.ab + r0 * lab, lab, st, 0, p.xb_slice);
        bf16_pf(p, peer_ab, abw, E, nullptr, sn, p.sp_ab_send + r_off * lab, lab, st, 0, p.xb_slice);
        add(q.w.ab + r0 * lab, p.sp_ab_send + r_off * lab, (size_t) sn * lab * 4);
    } else {
        const SdsaWeights& sw = nb.sdsa;
        const int64_t kwr = sw.idx_kw.rows, iqr = sw.idx_q.rows;
        if (iqr > (int64_t) g.idx_heads * g.idx_dim) throw std::runtime_error("mistral5 TP=2 SP: idx_q rows");
        bf16_pf(p, sw.idx_kw.w, kwr, E, nullptr, sn, w.kw + r0 * kwr, kwr, st, 0, p.xb_slice);
        bk::layernorm_rows(w.xa + r0 * E, sw.q_norm, sw.q_norm_b, sn, E, g.idx_eps, w.xln + r0 * E, st);
        mx8_pf(p, sw.idx_q, w.xln + r0 * E, sn, p.sp_iq + r0 * iqr, st);
        add(q.w.kw + r0 * kwr, w.kw + r0 * kwr, (size_t) sn * kwr * 4);
        add(q.sp_iq + r0 * iqr, p.sp_iq + r0 * iqr, (size_t) sn * iqr * 4);
    }
    if (nb.moe.layer >= 0) {
        bk::RouterArgs ra;
        ra.n_expert = (int) NE, ra.n_embd = (int) E, ra.k = (int) k, ra.weight_scale = g.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        route_pf(g, p, w.xr + r0 * E, sn, nb.moe.router.w, nb.moe.bias, ra, nb.moe.lat_down.w, w.rlog + r0 * NE,
                 w.ids + r0 * k, w.rw + r0 * k, w.lat + r0 * LT, st, p.xb + r0 * E, c.one_pass_rt);
        // The latent's MXFP8 rows go to their place in the full [nr] planes (codes, then scales at scale_off(nr)).
        uint8_t* scr = reinterpret_cast<uint8_t*>(p.xb_slice);
        mx::quantize_tokens(w.lat + r0 * LT, sn, LT, LT, scr, st);
        uint8_t* xl = static_cast<uint8_t*>(p.xq_lat);
        uint8_t* xl_q = static_cast<uint8_t*>(q.xq_lat);
        const size_t c_off = (size_t) r0 * LT, s_off = mx::scale_off(nr, LT) + (size_t) r0 * (LT / 32);
        cudaMemcpyAsync(xl + c_off, scr, (size_t) sn * LT, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(xl + s_off, scr + mx::scale_off(sn, LT), (size_t) sn * (LT / 32), cudaMemcpyDeviceToDevice,
                        st);
        add(xl_q + c_off, xl + c_off, (size_t) sn * LT);
        add(xl_q + s_off, xl + s_off, (size_t) sn * (LT / 32));
        add(q.w.ids + r0 * k, w.ids + r0 * k, (size_t) sn * k * 4);
        add(q.w.rw + r0 * k, w.rw + r0 * k, (size_t) sn * k * 4);
    }
    return n;
}

// One residual write (in, in2 = this rank's partial of every row; port = the block's write/retain), or with in null a
// gather of the first block's inputs.
template <class Produce, class Between>
void sp_exchange(SpCtx& c, const float* in, const float* in2, const Ports* port, const SpNext& nx, Produce&& produce,
                 Between&& between) {
    const Geometry& g = c.m.local_geo();
    const int64_t E = g.n_embd;
    const bk::TpSp op = bk::tp_sp_begin(c.plan, in, in2, c.sync, c.st, std::function<void(int, int)>(produce));
    between();
    const int row0 = c.plan.row0(c.rank);
    for (int s = c.plan.own_lo(c.rank); s < c.plan.own_hi(c.rank); ++s) {
        const int64_t r0 = c.plan.r0[s];
        const uint8_t *qc = nullptr, *qs = nullptr;
        bk::tp_sp_peer_partial(op, s, c.sync, c.st, qc, qs);
        PfStreamRead rd[2];
        const int n_rd = sp_reads(c, nx, s, rd);
        float* sp_st = c.p.w.streams + (size_t) (r0 - row0) * kStreams * E;
        stream_step_sp_pf(sp_st, in ? in + r0 * E : nullptr, in2 ? in2 + r0 * E : nullptr, qc, qs,
                          in ? port->write : nullptr, in ? port->retain : nullptr, g.max_forget, rd, n_rd, g.rms_eps,
                          c.plan.nr[s], (int) E, c.st);
        bk::TpSpCopy cp[8];
        const int n_cp = sp_post(c, nx, s, cp);
        bk::tp_sp_push(op, s, cp, n_cp, c.sync, c.st);
    }
    bk::tp_sp_end(op, c.sync, c.st);
    if (!nx.final) c.cur ^= 1;
}

inline SpNext sp_next_of(const std::vector<BlockWeights>& blocks, int bi) {
    SpNext n;
    if (bi >= (int) blocks.size()) {
        n.final = true;
    } else if (blocks[(size_t) bi].b.kind == Kind::Mlp) {
        n.logit = blocks[(size_t) bi].ffn.read;
        n.norm = blocks[(size_t) bi].ffn_norm;
    } else {
        n.nb = &blocks[(size_t) bi];
    }
    return n;
}

inline void sp_run_block(SpCtx& c, const std::vector<BlockWeights>& blocks, int bi) {
    const Mistral5Model& m = c.m;
    TpRankPf& p = c.p;
    Work& w = p.w;
    const cudaStream_t st = c.st;
    const bk::TpSync& sync = c.sync;
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert, nr = c.plan.rows;
    const float eps = g.rms_eps;
    const BlockWeights& b = blocks[(size_t) bi];
    const SpNext next = sp_next_of(blocks, bi + 1);
    auto plane_in = [&](int r0) -> const void* { return sp_plane(p, c.cur, c.plan, sp_slice_of(c.plan, r0)); };
    auto each_slice = [&](const std::function<void(int, int, const void*)>& fn) {
        for (int s = 0; s < c.plan.slices; ++s) fn(c.plan.r0[s], c.plan.nr[s], sp_plane(p, c.cur, c.plan, s));
    };

    if (b.b.kind == Kind::Mlp) {
        sp_exchange(c, w.upd, nullptr, &b.ffn, next,
                    [&](int r0, int sn) { mlp_pf_act(m, p, b.up, b.down, plane_in(r0), sn, w.upd + (size_t) r0 * E, st); },
                    [] {});
        return;
    }

    const bool has_moe = b.moe.layer >= 0;
    const bool defer_gdp_moe = has_moe && b.b.kind == Kind::Gdp && c.gdp_overlap;
    const bool lat_bf16 = has_moe && bk::tp_sliced_bf16_fits(sync, nr, LT);
    const bool colmajor_dn = m.tp_experts() && m.tp_experts()->sparse_down();
    bk::TpSlicedF32 lat_sl{};
    bk::TpSlicedBf16 lat_sl_bf16{};
    auto start_lat_ar = [&](const float* ex_src) {
        auto sum_lat = [&](int r0, int sn) {
            latent_peer_sum(ex_src + (size_t) r0 * k * LT, w.rw + (size_t) r0 * k, p.ids_mine + (size_t) r0 * k, sn,
                            k, LT, w.lat + (size_t) r0 * LT, st);
        };
        if (lat_bf16) lat_sl_bf16 = bk::tp_sliced_begin_bf16(w.lat, nr, LT, sync, st, sum_lat);
        else lat_sl = bk::tp_sliced_begin_f32(w.lat, w.latn, nr, LT, sync, st, sum_lat);
    };
    auto experts = [&](const ExpertBufs& eb, float* out, cudaStream_t es) {
        const int l = b.moe.layer;
        if (p.staging) cudaStreamWaitEvent(es, p.copied[l & 1], 0);
        expert_products(g, eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE), p.xq_lat, nr,
                        p.ids_mine, nr, (int64_t) nr * k, out, es, colmajor_dn);
        if (p.staging) {
            cudaEventRecord(p.done[l & 1], es);
            if (l + 2 < g.n_moe) issue_rank_pf(m, p, l + 2);
        }
    };
    if (has_moe) {
        // ids, rw and the latent's MXFP8 planes were gathered by the previous exchange.
        split_peer_ids(w.ids, p.pf_mask + (size_t) b.moe.layer * NE, p.ids_skip, p.ids_mine, nr * k, st);
        if (!defer_gdp_moe) {
            experts(p.eb, w.ex_rows, st);
            start_lat_ar(w.ex_rows);
        }
    }
    const int half_lt = LT / 2;
    auto finish_lat = [&] {
        if (!has_moe) return;
        if (lat_bf16) {
            uint16_t* lat_out16 = reinterpret_cast<uint16_t*>(w.latn);
            for (int sl = 0; sl < lat_sl_bf16.slices; ++sl) {
                int r0 = 0, sn = 0;
                bk::tp_sliced_bf16_rows(lat_sl_bf16, sl, r0, sn);
                const uint16_t *lo = nullptr, *hi = nullptr;
                bk::tp_sliced_slice_bf16(lat_sl_bf16, sl, sync, st, lo, hi);
                rms_norm_bf16_halves_kshard(lo, hi, b.moe.lat_norm, sn, LT, c.rank, eps,
                                            lat_out16 + (size_t) r0 * half_lt, st);
            }
            bk::tp_sliced_end_bf16(lat_sl_bf16, sync, st);
        } else {
            for (int sl = 0; sl < lat_sl.slices; ++sl) (void) bk::tp_sliced_slice_f32(lat_sl, sl, sync, st);
            bk::tp_sliced_end_f32(lat_sl, sync, st);
            bk::rms_norm_rows(w.latn, b.moe.lat_norm, nr, LT, eps, w.latn, st);
        }
    };
    auto run_lat_up = [&] {
        if (!has_moe) return;
        if (lat_bf16)
            gemm_xb_pf(p, b.moe.lat_up.w, E, half_lt, nr, w.routed, E, false, st,
                       reinterpret_cast<const uint16_t*>(w.latn));
        else
            bf16_pf(p, b.moe.lat_up.w, E, half_lt, w.latn + c.rank * half_lt, nr, w.routed, E, st, LT);
    };
    // An expert block's attention write emits the shared expert's input; the experts' write emits the next block's.
    const SpNext attn_next = has_moe ? SpNext{nullptr, b.ffn.read, b.ffn_norm, false} : next;
    const int32_t* pos = w.io + w.R;

    if (b.b.kind == Kind::Gdp) {
        const GdpShape& gs = g.gdp;
        const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n), P = b.gdp.in.rows;
        const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
        const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
        each_slice([&](int r0, int sn, const void* act) { mx8_pf_act(p, b.gdp.in, act, sn, w.proj + (size_t) r0 * P, st); });
        float* st_ptr = c.rgs + (size_t) b.state * sf;
        float* cst = c.rgconv + (size_t) b.state * (gs.conv - 1) * cc;
        gdp_conv_prep_gram_prompt(w.proj, P, b.gdp.conv, cst, nr, gs, w.conv, nullptr, w.ab, lab, b.gdp.a_log,
                                  b.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, P, 0, cst, 1, nr, gs, st);
        const size_t gn_bytes =
            (size_t) w.R * (size_t) std::max<int64_t>(gs.out_cols(), (int64_t) g.idx_heads * g.idx_dim) * 4;
        if (defer_gdp_moe) {
            // #3388: routed experts on p.moe_st beside gdp_scan_tc_tp2 (dead_pool aliases; planes are not in it).
            cudaEventRecord(p.fork_ev, st);
            cudaStreamWaitEvent(p.moe_st, p.fork_ev, 0);
            ExpertBufs eb_gdp = p.eb;
            eb_gdp.xq_h = p.gdp_xq_h;
            experts(eb_gdp, p.gdp_ex_rows, p.moe_st);
            cudaEventRecord(p.moe_done, p.moe_st);
            gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
            cudaStreamWaitEvent(st, p.moe_done, 0);
            start_lat_ar(p.gdp_ex_rows);
        } else {
            gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
        }
        finish_lat();
        const int64_t out_k = b.gdp.out.K;
        sp_exchange(c, w.upd, nullptr, &b.attn, attn_next,
                    [&](int r0, int sn) {
                        gdp_gate_norm_mxfp8(w.go + (size_t) r0 * out_k, w.proj + (size_t) r0 * P + cc, P, b.gdp.norm,
                                            eps, sn, gs, p.xq, st);
                        mx8_pf_act(p, b.gdp.out, p.xq, sn, w.upd + (size_t) r0 * E, st);
                    },
                    run_lat_up);
    } else {
        const SdsaWeights& sw = b.sdsa;
        const SdsaCache& sc = c.caches[(size_t) b.state];
        const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = sw.qkv.rows, kwr = sw.idx_kw.rows;
        const int H = g.idx_heads;
        each_slice([&](int r0, int sn, const void* act) { mx8_pf_act(p, sw.qkv, act, sn, w.proj + (size_t) r0 * ld, st); });
        const float head_scale = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) H));
        kv_store(w.proj + qd, w.proj + qd + g.head_dim, ld, pos, nr, sc, st);
        idx_prepare(p.sp_iq, w.kw, kwr, sw.k_norm, sw.k_norm_b, g.idx_eps, pos, nr, H, head_scale, sc, w.qf, w.qw, st);
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(c.kb, 1)));
        for (int g0 = 0; g0 < nr; g0 += w.pass) {
            const int gn = std::min(w.pass, nr - g0);
            for (int o = 0; o < gn; o += pass) {
                const int nn = std::min(pass, gn - o);
                idx_scores(w.qf + (size_t) (g0 + o) * H * g.idx_dim, w.qw + (size_t) (g0 + o) * H, pos + g0 + o, nn,
                           H, g.top_k, sc, c.kb, w.scores, c.kb, st);
                idx_topk(w.scores, c.kb, pos + g0 + o, nn, g.top_k, c.kb, w.sel + (size_t) o * g.top_k, w.top_scr, st);
            }
            sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g.n_head, g.top_k, scale, sc,
                             w.att + (size_t) g0 * qd, st);
        }
        finish_lat();
        sp_exchange(c, w.upd, nullptr, &b.attn, attn_next,
                    [&](int r0, int sn) { mx8_pf(p, sw.out, w.att + (size_t) r0 * qd, sn, w.upd + (size_t) r0 * E, st); },
                    run_lat_up);
    }
    if (!has_moe) return;
    sp_exchange(c, w.upd, w.routed, &b.ffn, next,
                [&](int r0, int sn) {
                    mlp_pf_act(m, p, b.moe.sh_up, b.moe.sh_down, plane_in(r0), sn, w.upd + (size_t) r0 * E, st);
                },
                [] {});
}

/// All blocks of one S == 1 chunk on the sequence-parallel residual (the streams hold this rank's own rows, embedded),
/// ending with w.hn gathered on both ranks.
inline bool sp_run_blocks(SpCtx& c, const std::vector<BlockWeights>& blocks, int pf_start_bi,
                          const std::function<bool()>& sync_stop, std::string& er) {
    sp_exchange(c, nullptr, nullptr, nullptr, sp_next_of(blocks, 0), [](int, int) {}, [] {});
    for (int bi = 0; bi < (int) blocks.size(); ++bi) {
        if (sync_stop()) {
            er = "cancelled";
            return false;
        }
        if (pf_start_bi > 0 && bi == pf_start_bi) start_rank_pf(c.m, c.p, c.st);
        sp_run_block(c, blocks, bi);
    }
    return true;
}

}  // namespace basalt::models::mistral5::tp_pf
