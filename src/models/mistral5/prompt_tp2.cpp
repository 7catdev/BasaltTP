// src/models/mistral5/prompt_tp2.cpp - 2-GPU Tensor Parallelism overlapped prefill for Mistral 5.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/tp_prompt_coord.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_tp2_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
using namespace tp_pf;

struct TpPrompt {
    TpRankPf rk[2];
    int32_t* io_h = nullptr;    // portable pinned [2 * kMaxChunk + kMaxPass * 2 * kRows]
    int32_t* mtp_io_h = nullptr;
    std::vector<int> pass_rows;
    uint64_t ex_gen = 0;        // Audit C1: TpExpertStore placement generation matching up_ptrs/dn_ptrs/pf_mask
    int max_chunk_override = 0; // BASALT_M5_TP_PF_CHUNK override; 0 = auto (16384 for <=16K, 8192 pass=4 for >16K)
    bool f32_ag = false;        // BASALT_M5_TP_PF_F32=1 enables FP32 AG for E=3072 & w.lat
    bool fp8_ag = false;        // BASALT_M5_TP_PF_FP8=1 enables block-scaled FP8 E4M3 sliced P2P AR
    bool hold[2] = {false, false};
};

bool PromptPath::init_tp2(std::string& err) {
    tp_ = new TpPrompt();
    if (const char* env = std::getenv("BASALT_M5_TP_PF_F32"); env && env[0] == '1') tp_->f32_ag = true;
    if (const char* env = std::getenv("BASALT_M5_TP_PF_FP8"); env && env[0] == '1') tp_->fp8_ag = true;
    if (const char* env = std::getenv("BASALT_M5_TP_PF_NO_BATCH"); env && env[0] == '1')
        tp_->rk[0].batch_ok = tp_->rk[1].batch_ok = false;
    if (const char* env = std::getenv("BASALT_M5_TP_PF_CHUNK"); env && env[0]) {
        const int v = std::atoi(env);
        if (v >= kMinChunk && v <= kMaxChunk) tp_->max_chunk_override = (v / kMinChunk) * kMinChunk;
    }

    auto init_rank = [&](TpRankPf& p, std::string& er) -> bool {
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithPriority(&p.copy, cudaStreamNonBlocking, prio_lo) != cudaSuccess) {
            er = "cannot create TP=2 prompt copy stream";
            return false;
        }
        for (cudaEvent_t* e : {&p.copied[0], &p.copied[1], &p.done[0], &p.done[1], &p.staged, &p.mtp_staged})
            if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
                er = "cannot create TP=2 prompt events";
                return false;
            }
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            er = "cannot open cuBLAS for TP=2 prompt path";
            return false;
        }
        p.blas = h;
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        return true;
    };

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = init_rank(tp_->rk[0], e0); }, [&] { ok1 = init_rank(tp_->rk[1], e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    // Warm ALL prefill CUDA kernels & cuBLAS on a tiny temporary 256-row arena (freed immediately) so Rep 1 hits
    // zero lazy-load context syncs behind start_rank_pf H2D.
    auto warm_rank = [&](int r) {
        const cudaStream_t st = m_.stream(r);
        const Geometry& g = m_.local_geo();
        const int E = g.n_embd, W = 256;
        TpRankPf tmp;
        tmp.blas = tp_->rk[r].blas;
        if (alloc_rank_pf(m_, tmp, W, 0, false) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        Work& w = tmp.w;
        cudaMemsetAsync(tmp.bufs[0], 0, 16 * kMiB, st);
        cudaMemsetAsync(w.streams, 0, (size_t) W * kStreams * E * 4, st);
        cudaMemsetAsync(w.xa, 0, (size_t) W * E * 4, st);
        cudaMemsetAsync(w.ids, 0xff, (size_t) g.n_used * 4, st);
        const BlockWeights& b0 = m_.blocks(r)[0];
        const StreamRead rd{m_.readout(r), m_.output_norm(r), w.hn, nullptr};
        cudaMemsetAsync(w.io, 0, 64, st);
        embed_streams(m_.embedding(), w.io, 1, E, w.streams, st);
        stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, g.rms_eps, W, E, st);
        stream_step_bf16_halves(w.streams, tmp.xb, tmp.xb, b0.attn.write, b0.attn.retain, g.max_forget, &rd, 1,
                                g.rms_eps, 1, E, st);
        f32_to_bf16_strided(w.xa, E, tmp.xb, 1, E, st);
        bf16_lo(w.xa, tmp.xb, E, st);
        add(w.xa, w.xa, w.upd, E, st);
        mtp_concat(w.xa, w.xa, m_.output_norm(r), m_.output_norm(r), g.rms_eps, 1, E, w.upd, st);
        bk::rms_norm_rows(w.xa, m_.output_norm(r), 1, E, g.rms_eps, w.upd, st);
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
            gdp_conv_prep(w.proj, b0.gdp.in.rows, b0.gdp.conv, w.upd, W, gs, w.conv, nullptr, w.ab, lab, b0.gdp.a_log,
                          b0.gdp.dt_bias, st);
            gdp_conv_commit(w.proj, b0.gdp.in.rows, 0, w.upd, 1, 1, gs, st);
            gdp_gram(w.conv, w.ab, lab, 1, gs, st);
            gdp_scan_prompt(w.conv, w.ab, lab, w.upd, w.upd, 1, gs, w.go, st);
            gdp_gate_norm(w.go, w.proj + gs.conv_cols(), b0.gdp.in.rows, b0.gdp.norm, g.rms_eps, 1, gs, w.gn, nullptr, st);
            mx8_pf(tmp, b0.gdp.out, w.gn, W, w.upd, st);
        }
        for (const BlockWeights& bk_w : m_.blocks(r)) {
            if (bk_w.b.kind == Kind::Mlp) {
                mlp_pf(m_, tmp, bk_w.up, bk_w.down, w.xa, W, w.upd, st);
                break;
            }
        }
        for (const BlockWeights& bk_w : m_.blocks(r)) {
            if (bk_w.moe.layer < 0) continue;
            b_moe = &bk_w;
            bk::RouterArgs ra;
            ra.n_expert = g.n_expert, ra.n_embd = E, ra.k = g.n_used, ra.weight_scale = g.routed_scale,
            ra.gate = bk::RouterGate::Sigmoid;
            route_pf(g, tmp, w.xa, W, bk_w.moe.router.w, bk_w.moe.bias, ra, bk_w.moe.lat_down.w, w.rlog, w.ids, w.rw,
                     w.lat, st);
            gemm_xb_pf(tmp, bk_w.moe.lat_up.w, E, g.n_latent / 2, W, w.routed, E, false, st,
                       reinterpret_cast<const uint16_t*>(w.latn));
            mlp_pf(m_, tmp, bk_w.moe.sh_up, bk_w.moe.sh_down, w.xa, W, w.upd, st);
            break;
        }
        for (const BlockWeights& bk_w : m_.blocks(r)) {
            if (bk_w.b.kind != Kind::Sdsa) continue;
            b_sdsa = &bk_w;
            bf16_pf(tmp, bk_w.sdsa.idx_kw.w, bk_w.sdsa.idx_kw.rows, E, w.xa, W, w.kw, bk_w.sdsa.idx_kw.rows, st);
            mx8_pf(tmp, bk_w.sdsa.qkv, w.xa, W, w.proj, st);
            const int64_t warm_kb = 8448;
            const int warm_r = 16;
            const size_t kv_bytes = (size_t) warm_kb * kv_row_bytes(m_.kv_fmt());
            const size_t idx_bytes = (size_t) warm_kb * kIdxRowBytes;
            const size_t sc_bytes = (size_t) warm_r * warm_kb * sizeof(float);
            uint8_t* dummy_kv = nullptr;
            if (cudaMalloc(&dummy_kv, kv_bytes + idx_bytes + sc_bytes) == cudaSuccess) {
                cudaMemsetAsync(dummy_kv, 0, kv_bytes + idx_bytes + sc_bytes, st);
                SdsaCache sc{dummy_kv, dummy_kv + kv_bytes, m_.kv_fmt(), 0};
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
        mx::quantize_tokens(w.lat, W, g.n_latent, g.n_latent, tmp.xq_lat, st);
        expert_products(g, tmp.eb, reinterpret_cast<const unsigned long long*>(tmp.up_ptrs),
                        reinterpret_cast<const unsigned long long*>(tmp.dn_ptrs), tmp.xq_lat, W, w.ids, W,
                        (int64_t) W * g.n_used, w.ex_rows, st);
        latent_peer_sum(w.ex_rows, w.rw, w.ids, 1, g.n_used, g.n_latent, w.lat, st);
        rms_norm_bf16_halves_kshard(tmp.xb, tmp.xb + g.n_latent / 2, m_.output_norm(r), 1, g.n_latent, r, g.rms_eps,
                                    reinterpret_cast<uint16_t*>(w.upd), st);
        cudaStreamSynchronize(st);
        free_rank_pf(tmp);
        // Warm large-N cuBLAS BF16 GEMM tile variants (sliced N=1856/1857 and full N=14856) in a 224 MiB scratch buffer.
        uint8_t* scratch = nullptr;
        if (cudaMalloc(&scratch, 224 * kMiB) == cudaSuccess) {
            cudaMemsetAsync(scratch, 0, 224 * kMiB, st);
            tmp.blas_ws = scratch + 192 * kMiB;
            const uint16_t* xb_big = reinterpret_cast<const uint16_t*>(scratch);
            float* out_big = reinterpret_cast<float*>(scratch + 96 * kMiB);
            if (b_gdp) {
                const GdpShape& gs = g.gdp;
                const int64_t abw = (int64_t) gs.heads * (1 + gs.n), lab = abw + (int64_t) gs.heads * gs.rec_n();
                for (int nr : {1856, 1857, 14856})
                    gemm_xb_pf(tmp, b_gdp->gdp.ab.w, abw, E, nr, out_big, lab, false, st, xb_big);
            }
            if (b_moe) {
                for (int nr : {1856, 14856}) {
                    gemm_xb_pf(tmp, b_moe->moe.router.w, g.n_expert, E, nr, out_big, g.n_expert, false, st, xb_big);
                    gemm_xb_pf(tmp, b_moe->moe.lat_down.w, g.n_latent, E, nr, out_big, g.n_latent, false, st, xb_big);
                }
                const uint16_t* xb_lat = reinterpret_cast<const uint16_t*>(scratch);
                float* out_lat = reinterpret_cast<float*>(scratch + 12 * kMiB);
                gemm_xb_pf(tmp, b_moe->moe.lat_up.w, E, g.n_latent / 2, 14856, out_lat, E, false, st, xb_lat);
            }
            if (b_sdsa)
                gemm_xb_pf(tmp, b_sdsa->sdsa.idx_kw.w, b_sdsa->sdsa.idx_kw.rows, E, 14856, out_big,
                           b_sdsa->sdsa.idx_kw.rows, false, st, xb_big);
            cudaStreamSynchronize(st);
            cublasSetWorkspace((cublasHandle_t) tmp.blas, nullptr, 0);
            tmp.blas_ws = nullptr;
            cudaFree(scratch);
        } else {
            (void) cudaGetLastError();
        }
    };
    m_.tp_worker().run_pair([&] { warm_rank(0); }, [&] { warm_rank(1); });
    if (cudaHostAlloc((void**) &tp_->io_h, (size_t) (2 * kMaxChunk + kMaxPass * 2 * kRows) * 4, cudaHostAllocPortable) !=
        cudaSuccess) {
        tp_->io_h = nullptr;
        err = "cannot pin TP=2 prompt staging";
        return false;
    }
    tp_->mtp_io_h = tp_->io_h + 2 * kMaxChunk;
    return true;
}

void PromptPath::destroy_tp2() {
    if (!tp_) return;
    std::string ignored;
    (void) end_tp2(ignored);
    auto destroy_rank = [](TpRankPf& p) {
        if (p.copy) cudaStreamSynchronize(p.copy);
        free_rank_pf(p);
        for (cudaEvent_t e : {p.copied[0], p.copied[1], p.done[0], p.done[1], p.staged, p.mtp_staged})
            if (e) cudaEventDestroy(e);
        if (p.blas) cublasDestroy((cublasHandle_t) p.blas);
        if (p.copy) cudaStreamDestroy(p.copy);
        p.blas = nullptr;
        p.copy = nullptr;
    };
    if (m_.tp_worker().active()) {
        m_.tp_worker().run_pair([&] { destroy_rank(tp_->rk[0]); }, [&] { destroy_rank(tp_->rk[1]); });
    } else {
        destroy_rank(tp_->rk[0]);
    }
    if (tp_->io_h) cudaFreeHost(tp_->io_h);
    delete tp_;
    tp_ = nullptr;
}

bool PromptPath::begin_tp2(int rows, bool& windows, std::string& err) {
    TpExpertStore* ex = m_.tp_experts();
    const int pref_chunk = tp_->max_chunk_override > 0 ? tp_->max_chunk_override : (rows <= kMaxChunk ? kMaxChunk : kTpMaxChunk);
    if (!began_) fit_ = pref_chunk;
    const int want = std::min(fit_, std::max(kMinChunk, (rows + 127) / 128 * 128));
    // Audit C1: only reuse prompt tables when TpExpertStore's placement generation is unchanged.
    if (began_ && rows_ >= want && tp_->ex_gen == ex->generation()) return true;
    if (began_ && !end_tp2(err)) return false;
    rows_ = want;
    const bool need_xln = tp_->f32_ag || m_.tp_link() != bk::TpLink::P2P;

    const Geometry& g = m_.local_geo();
    TpWorker& worker = m_.tp_worker();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    const uint64_t floor = ex->free_floor();

    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1 || !ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) {
        if (err.empty()) err = "TP=2 session stream failed";
        return false;
    }
    worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });

    auto free_both = [&] {
        worker.run_pair([&] { free_rank_pf(tp_->rk[0]); }, [&] { free_rank_pf(tp_->rk[1]); });
        bk::tp_sync_free(&m_.tp_pf(0));
        tp_->pass_rows.clear();
    };
    auto fallback = [&] {
        free_both();
        if (!ex->reclaim(worker, err, true)) return false;
        ex->grow(worker);
        if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
        worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });
        basalt::log::warn("basalt mistral5", "TP=2: no room for prompt buffers/staging, reading in decode windows");
        windows = true;
        return true;
    };

    // Exact disjoint 50/50 staging count per rank: resident experts stay on their GPU, CPU experts balance to 256/256.
    auto most_off_pair = [&](int& m0, int& m1) {
        m0 = m1 = 0;
        for (int l = 0; l < NL; ++l) {
            int c0 = 0, c1 = 0, st0 = 0, st1 = 0;
            for (int e = 0; e < NE; ++e) {
                if (ex->resident_dev(0, l, e)) ++c0;
                else if (ex->resident_dev(1, l, e)) ++c1;
            }
            for (int e = 0; e < NE; ++e) {
                if (ex->resident_dev(0, l, e) || ex->resident_dev(1, l, e)) continue;
                if (c0 <= c1) { ++c0; ++st0; }
                else          { ++c1; ++st1; }
            }
            m0 = std::max(m0, st0);
            m1 = std::max(m1, st1);
        }
    };

    // Include extra pass_streams in the borrow target when rows > rows_ so multi-chunk prompts (16K..64K) amortize
    // cold-expert H2D staging across 2..4 chunks per pass instead of re-streaming every 8K chunk!
    const uint64_t rbytes = (uint64_t) kStreams * g.n_embd * 4;
    auto target_extra_bytes = [&](int r_chunk) -> uint64_t {
        if (r_chunk >= rows) return 0;
        const int want_p = std::min(kMaxPass, std::min(4, (rows + r_chunk - 1) / r_chunk));
        uint64_t eb = 0;
        for (int s = 1; s < want_p && (int64_t) s * r_chunk < rows; ++s) {
            const int need_r = (int) std::min<int64_t>(r_chunk, rows - (int64_t) s * r_chunk);
            eb += (uint64_t) need_r * rbytes + (uint64_t) 2 * r_chunk * 4;
        }
        return eb;
    };
    uint64_t extra_need = target_extra_bytes(rows_);
    uint64_t own = rank_work_bytes(m_, rows_, need_xln) + extra_need + kMargin;
    int most0 = 0, most1 = 0;
    most_off_pair(most0, most1);
    bool did_lend = false;
    for (int round = 0;; ++round) {
        const uint64_t need0 = own + 2 * (uint64_t) most0 * slot;
        const uint64_t need1 = own + 2 * (uint64_t) most1 * slot;
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        bool q0 = false, q1 = false;
        worker.run_pair([&] { q0 = cudaMemGetInfo(&free0, &tot0) == cudaSuccess; },
                        [&] { q1 = cudaMemGetInfo(&free1, &tot1) == cudaSuccess; });
        if (!q0 || !q1) {
            err = "cannot query free VRAM for TP=2 prompt path";
            return false;
        }
        const uint64_t avail0 = free0 > floor ? free0 - floor : 0;
        const uint64_t avail1 = free1 > floor ? free1 - floor : 0;
        if (avail0 >= need0 && avail1 >= need1) break;
        const bool lent = round < 8 && ex->lend(need0, need1, worker);
        if (lent) did_lend = true;
        if (!lent && extra_need > 0) {
            extra_need = 0;
            own = rank_work_bytes(m_, rows_, need_xln) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "TP=2 prompt path: chunks of %d rows", rows_);
            extra_need = target_extra_bytes(rows_);
            own = rank_work_bytes(m_, rows_, need_xln) + extra_need + kMargin;
            round = -1;
            continue;
        }
        if (!lent) return fallback();
        most_off_pair(most0, most1);
    }

    // Unified pass_cap across BOTH GPUs from minimum spare VRAM above single-pass working set (Audit C5).
    std::vector<int> extra_rows;
    if ((most0 > 0 || most1 > 0) && rows_ < rows) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        worker.run_pair([&] { cudaMemGetInfo(&free0, &tot0); }, [&] { cudaMemGetInfo(&free1, &tot1); });
        const uint64_t base_own = rank_work_bytes(m_, rows_, need_xln) + kMargin;
        const uint64_t need0 = floor + base_own + 2 * (uint64_t) most0 * slot;
        const uint64_t need1 = floor + base_own + 2 * (uint64_t) most1 * slot;
        const uint64_t sp0 = free0 > need0 ? free0 - need0 : 0;
        const uint64_t sp1 = free1 > need1 ? free1 - need1 : 0;
        uint64_t spare = std::min(sp0, sp1);
        const uint64_t io_bytes = (uint64_t) 2 * rows_ * 4;
        for (int s = 1; s < kMaxPass && (int64_t) s * rows_ < rows; ++s) {
            const int need_r = (int) std::min<int64_t>(rows_, rows - (int64_t) s * rows_);
            const uint64_t b = (uint64_t) need_r * rbytes + io_bytes;
            if (b > spare) break;
            extra_rows.push_back(need_r);
            spare -= b;
        }
    }

    if (did_lend) {
        if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
        worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });
    }

    // Allocate TP=2 prompt sliced all-reduce sync pair with FP32 AG buffer (used by w.lat in FP32 and aliased as BF16 AG).
    if (!bk::tp_sync_alloc(&m_.tp_pf(0), m_.device(0), m_.device(1), 0, (int64_t) rows_ * g.n_embd, m_.tp_link(), err,
                           /*sliced_f32=*/true)) {
        return fallback();
    }

    cudaError_t st0 = cudaSuccess, st1 = cudaSuccess;
    worker.run_pair([&] { st0 = alloc_rank_pf(m_, tp_->rk[0], rows_, most0, need_xln); },
                    [&] { st1 = alloc_rank_pf(m_, tp_->rk[1], rows_, most1, need_xln); });
    if (st0 != cudaSuccess || st1 != cudaSuccess) {
        const cudaError_t ce = st0 != cudaSuccess ? st0 : st1;
        if (ce == cudaErrorMemoryAllocation) return fallback();
        free_both();
        err = std::string("cannot prepare TP=2 prompt buffers: ") + cudaGetErrorString(ce);
        return false;
    }

    for (int r = 0; r < 2; ++r) {
        tp_->rk[r].pass_streams.assign(1, tp_->rk[r].w.streams);
        tp_->rk[r].pass_io.assign(1, tp_->rk[r].w.io);
    }
    tp_->pass_rows.assign(1, rows_);
    for (int nr : extra_rows) {
        bool ok0 = true, ok1 = true;
        float *sb0 = nullptr, *sb1 = nullptr;
        int32_t *io0 = nullptr, *io1 = nullptr;
        worker.run_pair(
            [&] {
                sb0 = (float*) core::device_take(tp_->rk[0].bufs, (size_t) nr * kStreams * g.n_embd * 4, ok0);
                io0 = ok0 ? (int32_t*) core::device_take(tp_->rk[0].bufs, (size_t) 2 * rows_ * 4, ok0) : nullptr;
            },
            [&] {
                sb1 = (float*) core::device_take(tp_->rk[1].bufs, (size_t) nr * kStreams * g.n_embd * 4, ok1);
                io1 = ok1 ? (int32_t*) core::device_take(tp_->rk[1].bufs, (size_t) 2 * rows_ * 4, ok1) : nullptr;
            });
        if (!ok0 || !ok1) {
            cudaGetLastError();
            worker.run([&] { cudaGetLastError(); });
            break;
        }
        tp_->rk[0].pass_streams.push_back(sb0);
        tp_->rk[0].pass_io.push_back(io0);
        tp_->rk[1].pass_streams.push_back(sb1);
        tp_->rk[1].pass_io.push_back(io1);
        tp_->pass_rows.push_back(nr);
    }

    // Build disjoint 50/50 expert assignment, pointer tables, masks, and per-rank staging lists.
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    std::vector<const void*> up[2], dn[2];
    std::vector<uint8_t> mask[2];
    for (int r = 0; r < 2; ++r) {
        tp_->rk[r].ram.assign((size_t) NL, {});
        up[r].assign((size_t) NL * NE, nullptr);
        dn[r].assign((size_t) NL * NE, nullptr);
        mask[r].assign((size_t) NL * NE, 0);
    }
    for (int l = 0; l < NL; ++l) {
        int c0 = 0, c1 = 0, k0 = 0, k1 = 0;
        const uint64_t bb = m_.pack().experts[(size_t) l].blob_bytes;
        // Pass 1: assign resident experts to their owning rank.
        for (int e = 0; e < NE; ++e) {
            const uint8_t* d0 = ex->resident_dev(0, l, e);
            const uint8_t* d1 = ex->resident_dev(1, l, e);
            if (d0) {
                ++c0;
                mask[0][(size_t) l * NE + e] = 1;
                up[0][(size_t) l * NE + e] = d0;
                dn[0][(size_t) l * NE + e] = d0 + L.down_off;
            } else if (d1) {
                ++c1;
                mask[1][(size_t) l * NE + e] = 1;
                up[1][(size_t) l * NE + e] = d1;
                dn[1][(size_t) l * NE + e] = d1 + L.down_off;
            }
        }
        // Pass 2: balance remaining RAM experts across R0 and R1 (exact 256/256 total when both <= 256 resident).
        for (int e = 0; e < NE; ++e) {
            if (ex->resident_dev(0, l, e) || ex->resident_dev(1, l, e)) continue;
            const int r = (c0 <= c1) ? 0 : 1;
            int& kr = (r == 0) ? k0 : k1;
            if (r == 0) ++c0; else ++c1;
            const uint8_t* hb = ex->host_blob(l, e);
            if (!hb) {
                free_both();
                err = "TP=2 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no RAM blob";
                return false;
            }
            const uint8_t* dev = tp_->rk[r].staging + ((size_t) (l & 1) * tp_->rk[r].stage_n + kr) * slot;
            tp_->rk[r].ram[(size_t) l].push_back({kr++, hb, bb, ex->host_pinned(l, e)});
            mask[r][(size_t) l * NE + e] = 1;
            up[r][(size_t) l * NE + e] = dev;
            dn[r][(size_t) l * NE + e] = dev + L.down_off;
        }
    }

    bool u0 = false, u1 = false;
    auto upload_tabs = [&](int r) -> bool {
        TpRankPf& p = tp_->rk[r];
        const cudaStream_t st = m_.stream(r);
        return cudaMemcpyAsync((void*) p.up_ptrs, up[r].data(), up[r].size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               cudaMemcpyAsync((void*) p.dn_ptrs, dn[r].data(), dn[r].size() * sizeof(void*), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               cudaMemcpyAsync(p.pf_mask, mask[r].data(), mask[r].size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
               cudaStreamSynchronize(st) == cudaSuccess;
    };
    worker.run_pair([&] { u0 = upload_tabs(0); }, [&] { u1 = upload_tabs(1); });
    if (!u0 || !u1) {
        free_both();
        err = "cannot write TP=2 prompt expert tables";
        return false;
    }

    const char* ag_mode = tp_->f32_ag ? "FP32" : (tp_->fp8_ag ? "FP8" : "BF16");
    basalt::log::info("basalt mistral5",
                      "TP=2 prompt path: %d-row chunks, pass=%zu, staging %d/%d cold experts/layer (lat=%s, res=%s AG)",
                      rows_, tp_->pass_rows.size(), most0, most1, ag_mode, ag_mode);
    tp_->ex_gen = ex->generation();
    began_ = true;
    return true;
}

bool PromptPath::end_tp2(std::string& err) {
    if (!began_) return true;
    began_ = false;
    TpWorker& worker = m_.tp_worker();
    auto cleanup = [&](int r) {
        cudaStreamSynchronize(m_.stream(r));
        if (tp_->rk[r].copy) cudaStreamSynchronize(tp_->rk[r].copy);
        free_rank_pf(tp_->rk[r]);
    };
    if (worker.active()) worker.run_pair([&] { cleanup(0); }, [&] { cleanup(1); });
    else cleanup(0);
    bk::tp_sync_free(&m_.tp_pf(0));
    tp_->pass_rows.clear();
    TpExpertStore* ex = m_.tp_experts();
    if (!ex) return true;
    if (!ex->reclaim(worker, err, true)) return false;
    ex->grow(worker);
    if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1) { err = "cannot restore TP=2 expert tables after prompt"; return false; }
    return true;
}

bool PromptPath::run_tp2_pass(Session& sess, const int32_t* tokens, int& rows, int64_t pos0,
                              const std::function<bool()>& stop_fn, bool& windows, std::string& err) {
    if (!begin_tp2(rows, windows, err)) return false;
    if (windows) return true;

    const int R = rows_;
    int S = 0, cap_rows = 0;
    while (S < (int) tp_->pass_rows.size() && cap_rows < rows) {
        const int take = std::min(R, rows - cap_rows);
        if (S > 0 && take > tp_->pass_rows[(size_t) S]) break;
        cap_rows += take;
        ++S;
    }
    if (S == 0) S = 1;
    if (S > 1 && rows - (S - 1) * R <= kRows) --S;
    rows = std::min(rows, std::min(cap_rows, S * R));

    const Geometry& g = m_.local_geo();
    const int E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert;
    const float eps = g.rms_eps;
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };

    // Audit H1: wait for any prior pass's async MTP bridge copies before overwriting tp_->mtp_io_h.
    m_.tp_worker().run_pair([&] { cudaEventSynchronize(tp_->rk[0].mtp_staged); },
                            [&] { cudaEventSynchronize(tp_->rk[1].mtp_staged); });
    // Stage all chunks of this pass into both ranks' pass_io & streams before parallel block execution.
    for (int s = 0; s < S; ++s) {
        const int nr = n_of(s);
        const int64_t p0 = at(s);
        m_.tp_worker().run_pair([&] { cudaEventSynchronize(tp_->rk[0].staged); },
                                [&] { cudaEventSynchronize(tp_->rk[1].staged); });
        for (int i = 0; i < nr; ++i) {
            tp_->io_h[i] = tokens[(size_t) s * R + i];
            tp_->io_h[kMaxChunk + i] = (int32_t) (p0 + i);
        }
        int32_t* b_io = tp_->mtp_io_h + (size_t) s * 2 * kRows;
        b_io[0] = tokens[(size_t) s * R];
        b_io[kRows] = (int32_t) (p0 - 1);
        auto stage_rank = [&](int r) {
            TpRankPf& p = tp_->rk[r];
            const cudaStream_t st = m_.stream(r);
            p.w.streams = p.pass_streams[(size_t) s];
            p.w.io = p.pass_io[(size_t) s];
            cudaMemcpyAsync(p.w.io, tp_->io_h, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(p.w.io + p.w.R, tp_->io_h + kMaxChunk, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
            cudaEventRecord(p.staged, st);
            embed_streams(m_.embedding(), p.w.io, nr, E, p.w.streams, st);
        };
        m_.tp_worker().run_pair([&] { stage_rank(0); }, [&] { stage_rank(1); });
    }

    auto run_rank = [&](int rank, const std::function<bool()>& sync_stop, std::string& er) -> bool {
        TpRankPf& p = tp_->rk[rank];
        const cudaStream_t st = m_.stream(rank);
        const bk::TpSync& sync = m_.tp_pf(rank);
        const auto& blocks = m_.blocks(rank);
        const auto& caches = rank == 0 ? sess.caches_ : sess.r1_.caches;
        float* rgs = rank == 0 ? sess.gs_ : sess.r1_.gs;
        float* rgconv = rank == 0 ? sess.gconv_ : sess.r1_.gconv;
        float* rh_last = rank == 0 ? sess.h_last_ : sess.r1_.h_last;
        const SdsaCache& mc = rank == 0 ? sess.mtp_cache_ : sess.r1_.mtp_cache;
        const bool f32_ag = tp_->f32_ag;
        const bool fp8_ag = tp_->fp8_ag;

        try {
            int first_moe_bi = -1;
            for (int i = 0; i < (int) blocks.size(); ++i)
                if (blocks[(size_t) i].moe.layer >= 0) { first_moe_bi = i; break; }
            const int pf_start_bi = first_moe_bi >= 4 ? first_moe_bi - 4 : 0;
            if (pf_start_bi == 0) start_rank_pf(m_, p, st);
            bool pre_routed = false, pre_ab = false;
            const auto run_block = [&](int bi, int s, int nr, int64_t kb, bool hold_stage) {
                p.w.streams = p.pass_streams[(size_t) s];
                p.w.io = p.pass_io[(size_t) s];
                Work& w = p.w;
                const int32_t* pos = w.io + w.R;
                const BlockWeights& b = blocks[(size_t) bi];
                const bool can_preroute_next = S == 1 && bi + 1 < (int) blocks.size() && blocks[(size_t) (bi + 1)].moe.layer >= 0;
                const bool can_preab_next = S == 1 && bi + 1 < (int) blocks.size() && blocks[(size_t) (bi + 1)].b.kind == Kind::Gdp;
                auto preroute_slice = [&](int r0, int sn) {
                    if (can_preroute_next) {
                        const BlockWeights& nb = blocks[(size_t) (bi + 1)];
                        bk::RouterArgs ra;
                        ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale,
                        ra.gate = bk::RouterGate::Sigmoid;
                        route_pf(g, p, w.xr + (size_t) r0 * E, sn, nb.moe.router.w, nb.moe.bias, ra, nb.moe.lat_down.w,
                                 w.rlog + (size_t) r0 * NE, w.ids + (size_t) r0 * k, w.rw + (size_t) r0 * k,
                                 w.lat + (size_t) r0 * LT, st, p.xb + (size_t) r0 * E);
                        split_peer_ids(w.ids + (size_t) r0 * k, p.pf_mask + (size_t) nb.moe.layer * NE,
                                       p.ids_skip + (size_t) r0 * k, p.ids_mine + (size_t) r0 * k, sn * k, st);
                    }
                    if (can_preab_next) {
                        const BlockWeights& nb = blocks[(size_t) (bi + 1)];
                        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
                        const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
                        bf16_pf(p, nb.gdp.ab.w, abw, E, w.xa + (size_t) r0 * E, sn, w.ab + (size_t) r0 * lab, lab, st, 0,
                                sn <= 4096 ? p.xb_slice : nullptr);
                    }
                };
                auto next_reads = [&](StreamRead (&nr_out)[2]) -> int {
                    if (S != 1) return 0;
                    if (bi + 1 == (int) blocks.size()) {
                        nr_out[0] = {m_.readout(rank), m_.output_norm(rank), w.hn, nullptr};
                        return 1;
                    }
                    const BlockWeights& nb = blocks[(size_t) (bi + 1)];
                    if (nb.b.kind == Kind::Mlp) { nr_out[0] = {nb.ffn.read, nb.ffn_norm, w.xf, nullptr}; return 1; }
                    if (nb.moe.layer >= 0) {
                        nr_out[0] = {nb.moe.read, nb.moe.norm, w.xr, nullptr, can_preroute_next ? p.xb : nullptr};
                        nr_out[1] = {nb.attn.read, nb.attn_norm, w.xa, nullptr, can_preab_next ? p.xb_slice : nullptr};
                        return 2;
                    }
                    nr_out[0] = {nb.attn.read, nb.attn_norm, w.xa, nullptr, can_preab_next ? p.xb_slice : nullptr};
                    return 1;
                };
                auto read_only = [&](StreamRead a, StreamRead b2, int nrd) -> bool {
                    if (S == 1 && bi > 0) return false;
                    const StreamRead rd[2] = {a, b2};
                    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, rd, nrd, eps, nr, E, st);
                    return true;
                };

                if (b.b.kind == Kind::Mlp) {
                    pre_routed = pre_ab = false;
                    read_only({b.ffn.read, b.ffn_norm, w.xf, nullptr}, {}, 1);
                    StreamRead nrd[2];
                    const int nn = next_reads(nrd);
                    const bool did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, w.streams, b.ffn.write, b.ffn.retain, g.max_forget, nrd, nn,
                        eps, nr, E, f32_ag, fp8_ag, sync, st,
                        [&](int r0, int sn) { mlp_pf(m_, p, b.up, b.down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st); },
                        [] {}, preroute_slice, p.xb_slice);
                    pre_routed = did_sl && can_preroute_next;
                    pre_ab = did_sl && can_preab_next;
                    return;
                }

                bk::TpSlicedF32 lat_sl{};
                bk::TpSlicedBf16 lat_sl_bf16{};
                bk::TpSlicedFp8 lat_sl_fp8{};
                const bool has_moe = b.moe.layer >= 0;
                const bool lat_fp8 = has_moe && fp8_ag && !f32_ag && bk::tp_sliced_fp8_fits(sync, nr, LT);
                const bool lat_bf16 = has_moe && !lat_fp8 && !f32_ag && bk::tp_sliced_bf16_fits(sync, nr, LT);
                const bool routed_already = pre_routed;
                const bool ab_already = pre_ab;
                pre_routed = pre_ab = false;
                bool xa_bf16_ready = false;
                if (has_moe) {
                    const int l = b.moe.layer;
                    if (!routed_already) {
                        const bool did_rd = read_only({b.moe.read, b.moe.norm, w.xr, nullptr, p.xb},
                                                      {b.attn.read, b.attn_norm, w.xa, nullptr}, 2);
                        bk::RouterArgs ra;
                        ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale,
                        ra.gate = bk::RouterGate::Sigmoid;
                        route_pf(g, p, w.xr, nr, b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog, w.ids, w.rw,
                                 w.lat, st, did_rd ? p.xb : nullptr);
                        split_peer_ids(w.ids, p.pf_mask + (size_t) l * NE, p.ids_skip, p.ids_mine, nr * k, st);
                    }
                    mx::quantize_tokens(w.lat, nr, LT, LT, p.xq_lat, st);
                    if (p.staging) cudaStreamWaitEvent(st, p.copied[l & 1], 0);
                    expert_products(g, p.eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                                    reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE),
                                    p.xq_lat, nr, p.ids_mine, nr, (int64_t) nr * k, w.ex_rows, st);
                    if (p.staging && !hold_stage) {
                        cudaEventRecord(p.done[l & 1], st);
                        if (l + 2 < g.n_moe) issue_rank_pf(m_, p, l + 2);
                    }
                    auto sum_lat = [&](int r0, int sn) {
                        latent_peer_sum(w.ex_rows + (size_t) r0 * k * LT, w.rw + (size_t) r0 * k,
                                        p.ids_mine + (size_t) r0 * k, sn, k, LT, w.lat + (size_t) r0 * LT, st);
                    };
                    if (lat_fp8) lat_sl_fp8 = bk::tp_sliced_begin_fp8(w.lat, nr, LT, sync, st, sum_lat);
                    else if (lat_bf16) lat_sl_bf16 = bk::tp_sliced_begin_bf16(w.lat, nr, LT, sync, st, sum_lat);
                    else lat_sl = bk::tp_sliced_begin_f32(w.lat, w.latn, nr, LT, sync, st, sum_lat);
                } else {
                    xa_bf16_ready = read_only({b.attn.read, b.attn_norm, w.xa, nullptr, p.xb}, {}, 1);
                }

                const int half_lt = LT / 2;
                auto finish_lat = [&] {
                    if (!has_moe) return;
                    if (lat_fp8) {
                        uint16_t* lat_out16 = reinterpret_cast<uint16_t*>(w.latn);
                        for (int sl = 0; sl < lat_sl_fp8.slices; ++sl) {
                            int r0 = 0, sn = 0;
                            bk::tp_sliced_fp8_rows(lat_sl_fp8, sl, r0, sn);
                            const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                            bk::tp_sliced_slice_fp8(lat_sl_fp8, sl, sync, st, lc, ls, hc, hs);
                            rms_norm_fp8_halves_kshard(lc, ls, hc, hs, b.moe.lat_norm, sn, LT, rank, eps,
                                                       lat_out16 + (size_t) r0 * half_lt, st);
                        }
                        bk::tp_sliced_end_fp8(lat_sl_fp8, sync, st);
                    } else if (lat_bf16) {
                        uint16_t* lat_out16 = reinterpret_cast<uint16_t*>(w.latn);
                        for (int sl = 0; sl < lat_sl_bf16.slices; ++sl) {
                            int r0 = 0, sn = 0;
                            bk::tp_sliced_bf16_rows(lat_sl_bf16, sl, r0, sn);
                            const uint16_t *lo = nullptr, *hi = nullptr;
                            bk::tp_sliced_slice_bf16(lat_sl_bf16, sl, sync, st, lo, hi);
                            rms_norm_bf16_halves_kshard(lo, hi, b.moe.lat_norm, sn, LT, rank, eps,
                                                        lat_out16 + (size_t) r0 * half_lt, st);
                        }
                        bk::tp_sliced_end_bf16(lat_sl_bf16, sync, st);
                    } else {
                        for (int sl = 0; sl < lat_sl.slices; ++sl) (void) bk::tp_sliced_slice_f32(lat_sl, sl, sync, st);
                        bk::tp_sliced_end_f32(lat_sl, sync, st);
                        bk::rms_norm_rows(w.latn, b.moe.lat_norm, nr, LT, eps, w.latn, st);
                    }
                };
                // Run ONE full-chunk lat_up GEMM between gdp.out/sdsa.out begin and consume -> 100% hidden behind P2P DMA!
                auto run_lat_up = [&] {
                    if (!has_moe) return;
                    if (lat_fp8 || lat_bf16)
                        gemm_xb_pf(p, b.moe.lat_up.w, E, half_lt, nr, w.routed, E, false, st,
                                   reinterpret_cast<const uint16_t*>(w.latn));
                    else
                        bf16_pf(p, b.moe.lat_up.w, E, half_lt, w.latn + rank * half_lt, nr, w.routed, E, st, LT);
                };
                // Hide sh_up + sh_down inside gdp.out/sdsa.out P2P slice wait on BOTH S=1 and S>1 chunks!
                // w.routed add is fused directly into the MoE ffn sliced AR (zero add_kernel!).
                const bool slice_shared = has_moe;
                auto run_shared_slice = [&](int r0, int sn) {
                    if (slice_shared)
                        mlp_pf(m_, p, b.moe.sh_up, b.moe.sh_down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st);
                    else
                        preroute_slice(r0, sn);
                };
                StreamRead attn_rd[2];
                const int attn_nrd = has_moe ? (attn_rd[0] = {b.ffn.read, b.ffn_norm, w.xf, nullptr}, 1)
                                             : next_reads(attn_rd);
                bool shared_done = false;
                bool attn_did_sl = false;

                if (b.b.kind == Kind::Gdp) {
                    const GdpShape& gs = g.gdp;
                    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n), P = b.gdp.in.rows;
                    const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
                    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
                    mx8_pf(p, b.gdp.in, w.xa, nr, w.proj, st);
                    if (!ab_already) bf16_pf(p, b.gdp.ab.w, abw, E, w.xa, nr, w.ab, lab, st, 0, xa_bf16_ready ? p.xb : nullptr);
                    float* st_ptr = rgs + (size_t) b.state * sf;
                    float* cst = rgconv + (size_t) b.state * (gs.conv - 1) * cc;
                    gdp_conv_prep(w.proj, P, b.gdp.conv, cst, nr, gs, w.conv, nullptr, w.ab, lab, b.gdp.a_log, b.gdp.dt_bias, st);
                    gdp_conv_commit(w.proj, P, 0, cst, 1, nr, gs, st);
                    gdp_gram(w.conv, w.ab, lab, nr, gs, st);
                    gdp_scan_prompt_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st);
                    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, eps, nr, gs, w.gn, nullptr, st);
                    finish_lat();
                    const int64_t out_k = b.gdp.out.K;
                    attn_did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, w.streams, b.attn.write, b.attn.retain, g.max_forget, attn_rd,
                        attn_nrd, eps, nr, E, f32_ag, fp8_ag, sync, st,
                        [&](int r0, int sn) { mx8_pf(p, b.gdp.out, w.gn + (size_t) r0 * out_k, sn, w.upd + (size_t) r0 * E, st); },
                        run_lat_up, run_shared_slice, p.xb_slice);
                    shared_done = attn_did_sl && slice_shared;
                } else {
                    const SdsaWeights& sw = b.sdsa;
                    const SdsaCache& sc = caches[(size_t) b.state];
                    const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = sw.qkv.rows, kwr = sw.idx_kw.rows;
                    const int H = g.idx_heads;
                    mx8_pf(p, sw.qkv, w.xa, nr, w.proj, st);
                    bf16_pf(p, sw.idx_kw.w, kwr, E, w.xa, nr, w.kw, kwr, st, 0, xa_bf16_ready ? p.xb : nullptr);
                    bk::layernorm_rows(w.xa, sw.q_norm, sw.q_norm_b, nr, E, g.idx_eps, w.xln, st);
                    mx8_pf(p, sw.idx_q, w.xln, nr, w.iq, st);
                    const float head_scale = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) H));
                    kv_store(w.proj + qd, w.proj + qd + g.head_dim, ld, pos, nr, sc, st);
                    idx_prepare(w.iq, w.kw, kwr, sw.k_norm, sw.k_norm_b, g.idx_eps, pos, nr, H, head_scale, sc, w.qf, w.qw, st);
                    const float scale = 1.0f / std::sqrt((float) g.head_dim);
                    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
                    for (int r0 = 0; r0 < nr; r0 += pass) {
                        const int nn = std::min(pass, nr - r0);
                        idx_scores(w.qf + (size_t) r0 * H * g.idx_dim, w.qw + (size_t) r0 * H, pos + r0, nn, H, g.top_k, sc,
                                   kb, w.scores, kb, st);
                        idx_topk(w.scores, kb, pos + r0, nn, g.top_k, kb, w.sel, w.top_scr, st);
                        sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, nn, g.n_head, g.top_k, scale, sc,
                                         w.att + (size_t) r0 * qd, st);
                    }
                    finish_lat();
                    attn_did_sl = sliced_ar_step(
                        w.upd, nullptr, w.xln, w.routed, w.streams, b.attn.write, b.attn.retain, g.max_forget, attn_rd,
                        attn_nrd, eps, nr, E, f32_ag, fp8_ag, sync, st,
                        [&](int r0, int sn) { mx8_pf(p, sw.out, w.att + (size_t) r0 * qd, sn, w.upd + (size_t) r0 * E, st); },
                        run_lat_up, run_shared_slice, p.xb_slice);
                    shared_done = attn_did_sl && slice_shared;
                }

                if (!has_moe) {
                    pre_routed = attn_did_sl && can_preroute_next;
                    pre_ab = attn_did_sl && can_preab_next;
                    return;
                }
                StreamRead nrd[2];
                const int nn = next_reads(nrd);
                const bool did_sl = sliced_ar_step(
                    w.upd, w.routed, w.xln, w.routed, w.streams, b.ffn.write, b.ffn.retain, g.max_forget, nrd, nn, eps,
                    nr, E, f32_ag, fp8_ag, sync, st,
                    [&](int r0, int sn) {
                        if (shared_done) return;
                        mlp_pf(m_, p, b.moe.sh_up, b.moe.sh_down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st);
                    },
                    [] {}, preroute_slice, p.xb_slice);
                pre_routed = did_sl && can_preroute_next;
                pre_ab = did_sl && can_preab_next;
            };

            for (int bi = 0; bi < (int) blocks.size(); ++bi) {
                if (sync_stop()) {
                    er = "cancelled";
                    return false;
                }
                if (pf_start_bi > 0 && bi == pf_start_bi) start_rank_pf(m_, p, st);
                for (int s = 0; s < S; ++s) {
                    const int nr = n_of(s);
                    const int64_t kb = sess.keys_of(at(s) + nr - 1);
                    run_block(bi, s, nr, kb, s + 1 < S);
                }
            }

            // Final readout and local MTP cache history (replicated eh_proj + local sdsa_keys -> zero cross-GPU sync).
            int64_t local_mtp_next = sess.mtp_next_;
            for (int s = 0; s < S; ++s) {
                p.w.streams = p.pass_streams[(size_t) s];
                p.w.io = p.pass_io[(size_t) s];
                Work& w = p.w;
                const int nr = n_of(s);
                const int64_t p0 = at(s);
                const StreamRead rd{m_.readout(rank), m_.output_norm(rank), w.hn, nullptr};
                if (S != 1)
                    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, eps, nr, E, st);
                if (!m_.mtp(rank)) continue;
                const MtpWeights& mt = *m_.mtp(rank);
                if (p0 > 0 && local_mtp_next == p0 - 1) {
                    Work& dw = rank == 0 ? sess.w_ : sess.r1_.w;
                    Drafts& ds = rank == 0 ? sess.ds_ : sess.r1_.ds;
                    cudaMemcpyAsync(ds.w.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!sess.mtp_history_tp2(rank, dw, 1, tp_->mtp_io_h + (size_t) s * 2 * kRows, ds.w.hn, er))
                        return false;
                    cudaEventRecord(p.mtp_staged, st);
                }
                if (nr > 1) {
                    // w.io + 1 holds tk[1..nr-1] and w.io + w.R holds p0..p0+nr-2; write eh to w.upd (w.xf aliases w.xa).
                    embed_rows(m_.embedding(), w.io + 1, nr - 1, E, w.xr, st);
                    mtp_concat(w.xr, w.hn, mt.enorm, mt.hnorm, eps, nr - 1, E, w.proj, st);
                    mx8_pf(p, mt.eh, w.proj, nr - 1, w.upd, st);
                    bk::rms_norm_rows(w.upd, mt.attn_norm, nr - 1, E, eps, w.xa, st);
                    const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = mt.sdsa.qkv.rows, kwr = mt.sdsa.idx_kw.rows;
                    mx8_pf(p, mt.sdsa.qkv, w.xa, nr - 1, w.proj, st);
                    bf16_pf(p, mt.sdsa.idx_kw.w, kwr, E, w.xa, nr - 1, w.kw, kwr, st);
                    const float hs = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) g.idx_heads));
                    kv_store(w.proj + qd, w.proj + qd + g.head_dim, ld, w.io + w.R, nr - 1, mc, st);
                    idx_prepare(w.iq, w.kw, kwr, mt.sdsa.k_norm, mt.sdsa.k_norm_b, g.idx_eps, w.io + w.R, nr - 1, 0, hs,
                                mc, w.qf, w.qw, st);
                }
                cudaMemcpyAsync(rh_last, w.hn + (size_t) (nr - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                local_mtp_next = p0 + nr - 1;
            }
            p.w.streams = p.pass_streams[0];
            p.w.io = p.pass_io[0];
        } catch (const std::exception& e) {
            er = e.what();
            return false;
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };

    const bool ok = core::run_tp_prompt_pair(
        stop_fn,
        [&](std::function<void()> fn) { m_.tp_worker().launch(std::move(fn)); },
        [&] { m_.tp_worker().join(); },
        [&](const std::function<bool()>& ss, std::string& e0) { return run_rank(0, ss, e0); },
        [&](const std::function<bool()>& ss, std::string& e1) { return run_rank(1, ss, e1); },
        [] {},
        [&](int) { m_.tp_abort_all(); },
        [&](std::string& de) -> bool {
            bool d0 = false, d1 = false;
            m_.tp_worker().run_pair([&] { d0 = cudaDeviceSynchronize() == cudaSuccess; },
                                    [&] { d1 = cudaDeviceSynchronize() == cudaSuccess; });
            if (!d0 || !d1) de = "TP=2 prompt cancel drain failed";
            return d0 && d1;
        },
        err);

    if (!ok) {
        if (err != "cancelled" || m_.tp_timed_out_any()) {
            std::string re;
            (void) m_.tp_recover_all(2000, re);
        }
        return false;
    }

    if (m_.mtp(0)) sess.mtp_next_ = pos0 + rows - 1;
    sess.win_pos_ = pos0 + rows;
    sess.win_rows_ = 0;
    return true;
}

bool Session::prefill_tp2(const model::PrefillRequest& r, std::string& err) {
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        int n = r.n_tokens - t0;
        if (t0 > 0 && !settle(at, err)) return false;
        const bool tail = n <= chunk_from();
        if (windows || tail) {
            // Audit C1: end prompt path (reclaiming VRAM slots) before decode tail windows run promotions.
            if (!prompt_end(err)) return false;
            n = std::min(kRows, n);
            if (!forward_tp2(r.tokens + t0, n, at, 0, 0, err)) return false;
        } else {
            if (!prompt_->run_tp2_pass(*this, r.tokens + t0, n, at, r.stop, windows, err)) {
                if (err == "cancelled") {
                    err.clear();
                    break;
                }
                return false;
            }
            if (windows) continue;   // retry this slice in decode windows
        }
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    head_full_ = true;
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = cudaStreamSynchronize(stream_) == cudaSuccess; },
                            [&] { s1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        std::string re;
        (void) m_.tp_recover_all(2000, re);
        err = "TP=2 prompt sync failed" + (re.empty() ? "" : ": " + re);
        return false;
    }
    if (done == r.n_tokens) stale_ = false;
    return true;
}

}  // namespace basalt::models::mistral5
