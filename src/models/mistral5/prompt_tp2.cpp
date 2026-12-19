// src/models/mistral5/prompt_tp2.cpp - 2-GPU Tensor Parallelism overlapped prefill for Mistral 5:
//   - 50/50 sharded dense GEMMs (GDP, SDSA, Dense MLP, Shared Expert, K-split lat_up)
//   - 50/50 disjoint routed experts across both GPUs (halving BOTH cold-expert H2D staging AND W4A8 expert GEMMs!)
//   - Sliced overlapped P2P all-reduce (produce() overlaps down-proj GEMMs behind outgoing PCIe DMA!)
//   - Coordinated 2-rank cancellation via core::run_tp_prompt_pair
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/tp_prompt_coord.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;
constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;

struct TpStaged {
    int k = 0;
    const uint8_t* host = nullptr;
    uint64_t bytes = 0;
    bool batch = false;
};

struct TpRankPf {
    Work w;
    ExpertBufs eb;
    cudaStream_t copy = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {}, staged = nullptr;
    void* blas = nullptr;
    void* blas_ws = nullptr;
    std::vector<void*> bufs;
    int32_t *bounds1 = nullptr, *blk1 = nullptr;
    int plan_rows = 0;
    void* xq = nullptr;
    uint16_t* xb = nullptr;
    void* xq_lat = nullptr;
    const void** up_ptrs = nullptr;
    const void** dn_ptrs = nullptr;
    int32_t *ids_skip = nullptr, *ids_mine = nullptr;
    uint8_t* pf_mask = nullptr;
    uint8_t* staging = nullptr;
    int stage_n = 0;
    std::vector<std::vector<TpStaged>> ram;
    std::vector<float*> pass_streams;
    std::vector<int32_t*> pass_io;
    std::vector<void*> batch_dst;
    std::vector<const void*> batch_src;
    std::vector<size_t> batch_len;
    bool batch_ok = true;
};

}  // namespace

struct TpPrompt {
    TpRankPf rk[2];
    int32_t* io_h = nullptr;    // portable pinned [2][kMaxChunk]
    std::vector<int> pass_rows;
    bool f32_ag = false;        // BASALT_M5_TP_PF_F32=1 enables FP32 AG; default false = BF16 AG (3 B/elem)
    bool hold[2] = {false, false};
};

namespace {

uint64_t rank_work_bytes(const Mistral5Model& m, int rows, bool f32_ag) {
    const Geometry& g = m.local_geo();
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m.context(), nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += 2 * (uint64_t) P * 4 + (uint64_t) g.n_moe * g.n_expert + 1024;
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    // tp_pf_ receive areas: [R * E / 2] FP32 RS + [R * E / 2] BF16 (or FP32) AG
    const uint64_t sl_elems = (uint64_t) R * (uint64_t) g.n_embd;
    sum += (sl_elems / 2) * (4 + (f32_ag ? 4 : 2));
    return sum + 32 * kMiB;
}

cudaError_t alloc_rank_pf(const Mistral5Model& m, TpRankPf& p, int rows, int stage_n) {
    const Geometry& g = m.local_geo();
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);
    bool ok = work_layout(p.w, g, rows, m.context(), &p.bufs, nullptr);
    const auto a = [&](size_t b) { return core::device_take(p.bufs, b, ok); };
    p.xq = a(mx::act_bytes(R, wide));
    p.bounds1 = (int32_t*) a(8);
    p.blk1 = (int32_t*) a(8);
    p.eb.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    p.eb.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.eb.tok = (int32_t*) a((size_t) P * 4);
    p.eb.dst = (int32_t*) a((size_t) P * 4);
    p.eb.exp = (int32_t*) a((size_t) P * 4);
    p.eb.xq_h = p.w.proj;
    p.eb.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.xq_lat = a(mx::act_bytes(R, LT));
    p.up_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.dn_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.ids_skip = (int32_t*) a((size_t) P * 4);
    p.ids_mine = (int32_t*) a((size_t) P * 4);
    p.pf_mask = (uint8_t*) a((size_t) g.n_moe * g.n_expert);
    p.xb = (uint16_t*) a((size_t) R * g.n_embd * 2);
    p.blas_ws = a(kBlasWorkspace);
    p.plan_rows = 0;
    p.stage_n = stage_n;
    if (!ok) {
        const cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? cudaErrorUnknown : e;
    }
    if (stage_n > 0) {
        const size_t bytes = 2 * (size_t) stage_n * m.stage_slot() + 4096;
        const cudaError_t e = cudaMalloc((void**) &p.staging, bytes);
        if (e != cudaSuccess) return e;
        const cudaError_t e2 = cudaMemsetAsync(p.staging, 0, bytes, p.copy);
        if (e2 != cudaSuccess) return e2;
    }
    return cudaSuccess;
}

void free_rank_pf(TpRankPf& p) {
    for (void* ptr : p.bufs) cudaFree(ptr);
    p.bufs.clear();
    if (p.staging) cudaFree(p.staging);
    p.staging = nullptr;
    p.stage_n = 0;
    p.w = Work{};
    p.eb = ExpertBufs{};
    p.pass_streams.clear();
    p.pass_io.clear();
    p.ram.clear();
    p.plan_rows = 0;
}

void plan_rows_pf(TpRankPf& p, int rows, cudaStream_t st) {
    if (rows == p.plan_rows) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(p.bounds1, b, 8, cudaMemcpyHostToDevice, st);
    mx::plan_blocks(p.bounds1, 1, p.blk1, st);
    p.plan_rows = rows;
}

mx::Product one_pf(const TpRankPf& p, const Mx8& m, const void* act, int rows) {
    mx::Product pr;
    pr.base = m.w;
    pr.w_rows = m.rows;
    pr.w_cols = m.K;
    pr.n = 1;
    pr.act = act;
    pr.act_rows = rows;
    pr.bounds = p.bounds1;
    pr.blk_off = p.blk1;
    pr.blocks = mx::max_blocks(rows, 1);
    return pr;
}

void mx8_pf(TpRankPf& p, const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows_pf(p, rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, p.xq, st);
    mx::Product pr = one_pf(p, m, p.xq, rows);
    pr.dst = y;
    pr.ld_dst = m.rows;
    mx::run(pr, st);
}

void mlp_pf(const Mistral5Model& mod, TpRankPf& p, const Mx8& up, const Mx8& down, const float* x, int rows, float* y,
            cudaStream_t st) {
    plan_rows_pf(p, rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, p.xq, st);
    mx::Product u = one_pf(p, up, p.xq, rows);
    u.relu2_act = p.eb.xq_h;
    u.relu2_rows = rows;
    u.relu2_cap = mod.local_geo().clamp;
    mx::run(u, st);
    mx::Product d = one_pf(p, down, p.eb.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void gemm_xb_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y,
                bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) p.blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, p.blas_ws, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF,
                                          (int) K, p.xb, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 TP=2 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void bf16_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
             cudaStream_t st, int64_t ldx = 0) {
    if (ldx <= 0) ldx = K;
    if (ldx == K) bk::f32_to_bf16_bulk(x, p.xb, (int64_t) rows * K, st);
    else f32_to_bf16_strided(x, ldx, p.xb, rows, K, st);
    gemm_xb_pf(p, w, n_out, K, rows, y, ld_y, false, st);
}

void route_pf(const Geometry& g, TpRankPf& p, const float* x, int rows, const uint16_t* router, const float* bias,
              const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat,
              cudaStream_t st) {
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, p.xb, n, st);
    gemm_xb_pf(p, lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, p.xb, n, st);
    gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

void issue_rank_pf(const Mistral5Model& m, TpRankPf& p, int l) {
    if (!p.staging) return;
    const int b = l & 1;
    const uint64_t slot = m.stage_slot();
    cudaStreamWaitEvent(p.copy, p.done[b], 0);
    for (const TpStaged& x : p.ram[(size_t) l]) {
        uint8_t* to = p.staging + ((size_t) b * p.stage_n + x.k) * slot;
        if (x.batch) {
            p.batch_dst.push_back(to);
            p.batch_src.push_back(x.host);
            p.batch_len.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, p.copy);
        }
    }
    if (!p.batch_dst.empty()) {
        if (!(p.batch_ok && core::memcpy_batch_async(p.batch_dst, p.batch_src, p.batch_len, p.copy))) {
            p.batch_ok = false;
            for (size_t i = 0; i < p.batch_dst.size(); ++i)
                cudaMemcpyAsync(p.batch_dst[i], p.batch_src[i], p.batch_len[i], cudaMemcpyHostToDevice, p.copy);
        }
        p.batch_dst.clear();
        p.batch_src.clear();
        p.batch_len.clear();
    }
    cudaEventRecord(p.copied[b], p.copy);
}

void start_rank_pf(const Mistral5Model& m, TpRankPf& p, cudaStream_t st) {
    if (!p.staging) return;
    cudaEventRecord(p.done[0], st);
    cudaEventRecord(p.done[1], st);
    for (int l = 0; l < std::min(2, m.local_geo().n_moe); ++l) issue_rank_pf(m, p, l);
}

// Unified sliced all-reduce helper (supports both BF16 AG and optional FP32 AG, reusing w.xln as out buffer).
template <class Produce, class Consume>
void sliced_ar(const float* in_f32, float* scratch_xln, int rows, int row_elems, bool f32_ag, const bk::TpSync& sync,
               cudaStream_t st, Produce&& produce, Consume&& consume) {
    if (f32_ag) {
        bk::TpSlicedF32 sl = bk::tp_sliced_begin_f32(in_f32, scratch_xln, rows, row_elems, sync, st,
                                                     std::forward<Produce>(produce));
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, nr = 0;
            bk::tp_sliced_f32_rows(sl, s, r0, nr);
            const float* out32 = bk::tp_sliced_slice_f32(sl, s, sync, st);
            consume(r0, nr, out32, nullptr);
        }
        bk::tp_sliced_end_f32(sl, sync, st);
    } else {
        uint16_t* out16 = reinterpret_cast<uint16_t*>(scratch_xln);
        bk::TpSliced sl = bk::tp_sliced_begin(in_f32, out16, rows, row_elems, sync, st, std::forward<Produce>(produce));
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, nr = 0;
            bk::tp_sliced_rows(sl, s, r0, nr);
            const uint16_t* s16 = bk::tp_sliced_slice(sl, s, sync, st);
            consume(r0, nr, nullptr, s16);
        }
        bk::tp_sliced_end(sl, sync, st);
    }
}

}  // namespace

bool PromptPath::init_tp2(std::string& err) {
    tp_ = new TpPrompt();
    if (const char* env = std::getenv("BASALT_M5_TP_PF_F32"); env && env[0] == '1') tp_->f32_ag = true;

    auto init_rank = [&](TpRankPf& p, std::string& er) -> bool {
        if (cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking) != cudaSuccess) {
            er = "cannot create TP=2 prompt copy stream";
            return false;
        }
        for (cudaEvent_t* e : {&p.copied[0], &p.copied[1], &p.done[0], &p.done[1], &p.staged})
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
    if (cudaHostAlloc((void**) &tp_->io_h, (size_t) 2 * kMaxChunk * 4, cudaHostAllocPortable) != cudaSuccess) {
        tp_->io_h = nullptr;
        err = "cannot pin TP=2 prompt staging";
        return false;
    }
    return true;
}

void PromptPath::destroy_tp2() {
    if (!tp_) return;
    std::string ignored;
    (void) end_tp2(ignored);
    auto destroy_rank = [](TpRankPf& p) {
        if (p.copy) cudaStreamSynchronize(p.copy);
        free_rank_pf(p);
        for (cudaEvent_t e : {p.copied[0], p.copied[1], p.done[0], p.done[1], p.staged})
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
    if (!began_) fit_ = kMaxChunk;
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end_tp2(err)) return false;
    rows_ = want;

    const Geometry& g = m_.local_geo();
    TpExpertStore* ex = m_.tp_experts();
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

    uint64_t own = rank_work_bytes(m_, rows_, tp_->f32_ag) + kMargin;
    int most0 = 0, most1 = 0;
    most_off_pair(most0, most1);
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
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "TP=2 prompt path: chunks of %d rows", rows_);
            own = rank_work_bytes(m_, rows_, tp_->f32_ag) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) return fallback();
        most_off_pair(most0, most1);
    }

    // Unified pass_cap across BOTH GPUs from minimum spare VRAM (Audit C5).
    std::vector<int> extra_rows;
    if ((most0 > 0 || most1 > 0) && rows_ < rows) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        worker.run_pair([&] { cudaMemGetInfo(&free0, &tot0); }, [&] { cudaMemGetInfo(&free1, &tot1); });
        const uint64_t need0 = floor + own + 2 * (uint64_t) most0 * slot;
        const uint64_t need1 = floor + own + 2 * (uint64_t) most1 * slot;
        const uint64_t sp0 = free0 > need0 ? free0 - need0 : 0;
        const uint64_t sp1 = free1 > need1 ? free1 - need1 : 0;
        uint64_t spare = std::min(sp0, sp1);
        const uint64_t rbytes = (uint64_t) kStreams * g.n_embd * 4;
        const uint64_t io_bytes = (uint64_t) 2 * rows_ * 4;
        for (int s = 1; s < kMaxPass && (int64_t) s * rows_ < rows; ++s) {
            const int need_r = (int) std::min<int64_t>(rows_, rows - (int64_t) s * rows_);
            const uint64_t b = (uint64_t) need_r * rbytes + io_bytes;
            if (b > spare) break;
            extra_rows.push_back(need_r);
            spare -= b;
        }
    }

    if (!ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) return false;
    worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });

    // Allocate TP=2 prompt sliced all-reduce sync pair (max_f32_elems = 0; sliced only).
    if (!bk::tp_sync_alloc(&m_.tp_pf(0), m_.device(0), m_.device(1), 0, (int64_t) rows_ * g.n_embd, m_.tp_link(), err,
                           tp_->f32_ag)) {
        return fallback();
    }

    cudaError_t st0 = cudaSuccess, st1 = cudaSuccess;
    worker.run_pair([&] { st0 = alloc_rank_pf(m_, tp_->rk[0], rows_, most0); },
                    [&] { st1 = alloc_rank_pf(m_, tp_->rk[1], rows_, most1); });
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

    basalt::log::info("basalt mistral5",
                      "TP=2 prompt path: %d-row chunks, pass=%zu, staging %d/%d cold experts/layer (%s AG)",
                      rows_, tp_->pass_rows.size(), most0, most1, tp_->f32_ag ? "FP32" : "BF16");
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
    if (worker.active()) {
        worker.run_pair([&] { cleanup(0); }, [&] { cleanup(1); });
    } else {
        cleanup(0);
    }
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
    if (!s0 || !s1) {
        err = "cannot restore TP=2 expert tables after prompt";
        return false;
    }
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

        struct Write {
            const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
        };

        try {
            start_rank_pf(m_, p, st);
            Write pend;
            const auto run_block = [&](int bi, int s, int nr, int64_t kb, bool hold_stage) {
                p.w.streams = p.pass_streams[(size_t) s];
                p.w.io = p.pass_io[(size_t) s];
                Work& w = p.w;
                const int32_t* pos = w.io + w.R;
                const BlockWeights& b = blocks[(size_t) bi];
                auto step = [&](StreamRead a, StreamRead b2, int nrd) {
                    const StreamRead rd[2] = {a, b2};
                    stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g.max_forget, rd, nrd, eps, nr, E, st);
                    pend = {};
                };

                if (b.b.kind == Kind::Mlp) {
                    step({b.ffn.read, b.ffn_norm, w.xf, nullptr}, {}, 1);
                    sliced_ar(
                        w.upd, w.xln, nr, E, f32_ag, sync, st,
                        [&](int r0, int sn) { mlp_pf(m_, p, b.up, b.down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st); },
                        [&](int r0, int sn, const float* o32, const uint16_t* o16) {
                            if (o32) cudaMemcpyAsync(w.routed + (size_t) r0 * E, o32, (size_t) sn * E * 4, cudaMemcpyDeviceToDevice, st);
                            else bf16_to_f32_bulk(o16, w.routed + (size_t) r0 * E, (int64_t) sn * E, st);
                        });
                    pend = {w.routed, nullptr, b.ffn.write, b.ffn.retain};
                    if (S > 1) step({}, {}, 0);
                    return;
                }

                if (b.moe.layer >= 0) {
                    step({b.moe.read, b.moe.norm, w.xr, nullptr}, {b.attn.read, b.attn_norm, w.xa, nullptr}, 2);
                    bk::RouterArgs ra;
                    ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale,
                    ra.gate = bk::RouterGate::Sigmoid;
                    route_pf(g, p, w.xr, nr, b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog, w.ids, w.rw, w.lat, st);
                    mx::quantize_tokens(w.lat, nr, LT, LT, p.xq_lat, st);
                    const int l = b.moe.layer;
                    split_peer_ids(w.ids, p.pf_mask + (size_t) l * NE, p.ids_skip, p.ids_mine, nr * k, st);
                    if (p.staging) cudaStreamWaitEvent(st, p.copied[l & 1], 0);
                    expert_products(g, p.eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                                    reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE),
                                    p.xq_lat, nr, p.ids_mine, nr, (int64_t) nr * k, w.ex_rows, st);
                    if (p.staging && !hold_stage) {
                        cudaEventRecord(p.done[l & 1], st);
                        if (l + 2 < g.n_moe) issue_rank_pf(m_, p, l + 2);
                    }
                    // Tiny [nr, 768] sliced all-reduce of disjoint routed expert latent sums -> w.latn
                    sliced_ar(
                        w.lat, w.xln, nr, LT, f32_ag, sync, st,
                        [&](int r0, int sn) {
                            latent_peer_sum(w.ex_rows + (size_t) r0 * k * LT, w.rw + (size_t) r0 * k,
                                            p.ids_mine + (size_t) r0 * k, sn, k, LT, w.lat + (size_t) r0 * LT, st);
                        },
                        [&](int r0, int sn, const float* o32, const uint16_t* o16) {
                            float* dst = w.latn + (size_t) r0 * LT;
                            if (o32) bk::rms_norm_rows(o32, b.moe.lat_norm, sn, LT, eps, dst, st);
                            else {
                                bf16_to_f32_bulk(o16, dst, (int64_t) sn * LT, st);
                                bk::rms_norm_rows(dst, b.moe.lat_norm, sn, LT, eps, dst, st);
                            }
                        });
                } else {
                    step({b.attn.read, b.attn_norm, w.xa, nullptr}, {}, 1);
                }

                if (b.b.kind == Kind::Gdp) {
                    const GdpShape& gs = g.gdp;
                    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n), P = b.gdp.in.rows;
                    const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
                    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
                    mx8_pf(p, b.gdp.in, w.xa, nr, w.proj, st);
                    bf16_pf(p, b.gdp.ab.w, abw, E, w.xa, nr, w.ab, lab, st);
                    float* st_ptr = rgs + (size_t) b.state * sf;
                    float* cst = rgconv + (size_t) b.state * (gs.conv - 1) * cc;
                    gdp_conv_prep(w.proj, P, b.gdp.conv, cst, nr, gs, w.conv, nullptr, w.ab, lab, b.gdp.a_log, b.gdp.dt_bias, st);
                    gdp_conv_commit(w.proj, P, 0, cst, 1, nr, gs, st);
                    gdp_gram(w.conv, w.ab, lab, nr, gs, st);
                    gdp_scan_prompt(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st);
                    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, eps, nr, gs, w.gn, nullptr, st);
                    const int64_t out_k = b.gdp.out.K;
                    sliced_ar(
                        w.upd, w.xln, nr, E, f32_ag, sync, st,
                        [&](int r0, int sn) { mx8_pf(p, b.gdp.out, w.gn + (size_t) r0 * out_k, sn, w.upd + (size_t) r0 * E, st); },
                        [&](int r0, int sn, const float* o32, const uint16_t* o16) {
                            if (o32) cudaMemcpyAsync(w.routed + (size_t) r0 * E, o32, (size_t) sn * E * 4, cudaMemcpyDeviceToDevice, st);
                            else bf16_to_f32_bulk(o16, w.routed + (size_t) r0 * E, (int64_t) sn * E, st);
                        });
                } else {
                    const SdsaWeights& sw = b.sdsa;
                    const SdsaCache& sc = caches[(size_t) b.state];
                    const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = sw.qkv.rows, kwr = sw.idx_kw.rows;
                    const int H = g.idx_heads;
                    mx8_pf(p, sw.qkv, w.xa, nr, w.proj, st);
                    bf16_pf(p, sw.idx_kw.w, kwr, E, w.xa, nr, w.kw, kwr, st);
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
                    sliced_ar(
                        w.upd, w.xln, nr, E, f32_ag, sync, st,
                        [&](int r0, int sn) { mx8_pf(p, sw.out, w.att + (size_t) r0 * qd, sn, w.upd + (size_t) r0 * E, st); },
                        [&](int r0, int sn, const float* o32, const uint16_t* o16) {
                            if (o32) cudaMemcpyAsync(w.routed + (size_t) r0 * E, o32, (size_t) sn * E * 4, cudaMemcpyDeviceToDevice, st);
                            else bf16_to_f32_bulk(o16, w.routed + (size_t) r0 * E, (int64_t) sn * E, st);
                        });
                }

                pend = {w.routed, nullptr, b.attn.write, b.attn.retain};
                if (b.moe.layer < 0) {
                    if (S > 1) step({}, {}, 0);
                    return;
                }

                step({b.ffn.read, b.ffn_norm, w.xf, nullptr}, {}, 1);
                const int half_lt = LT / 2;
                sliced_ar(
                    w.upd, w.xln, nr, E, f32_ag, sync, st,
                    [&](int r0, int sn) {
                        mlp_pf(m_, p, b.moe.sh_up, b.moe.sh_down, w.xf + (size_t) r0 * E, sn, w.upd + (size_t) r0 * E, st);
                        bf16_pf(p, b.moe.lat_up.w, E, half_lt, w.latn + (size_t) r0 * LT + rank * half_lt, sn,
                                w.routed + (size_t) r0 * E, E, st, LT);
                        add(w.upd + (size_t) r0 * E, w.routed + (size_t) r0 * E, w.upd + (size_t) r0 * E,
                            (int64_t) sn * E, st);
                    },
                    [&](int r0, int sn, const float* o32, const uint16_t* o16) {
                        if (o32) cudaMemcpyAsync(w.routed + (size_t) r0 * E, o32, (size_t) sn * E * 4, cudaMemcpyDeviceToDevice, st);
                        else bf16_to_f32_bulk(o16, w.routed + (size_t) r0 * E, (int64_t) sn * E, st);
                    });
                pend = {w.routed, nullptr, b.ffn.write, b.ffn.retain};
                if (S > 1) step({}, {}, 0);
            };

            for (int bi = 0; bi < (int) blocks.size(); ++bi) {
                if (sync_stop()) {
                    er = "cancelled";
                    return false;
                }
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
                if (S == 1) {
                    stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g.max_forget, &rd, 1, eps, nr, E, st);
                    pend = {};
                } else {
                    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, eps, nr, E, st);
                }
                if (!m_.mtp(rank)) continue;
                const MtpWeights& mt = *m_.mtp(rank);
                const int32_t* tk = tokens + (size_t) s * R;
                if (p0 > 0 && local_mtp_next == p0 - 1) {
                    Work& dw = rank == 0 ? sess.w_ : sess.r1_.w;
                    Drafts& ds = rank == 0 ? sess.ds_ : sess.r1_.ds;
                    cudaMemcpyAsync(ds.w.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!sess.mtp_history_tp2(rank, dw, p0 - 1, 1, tk, ds.w.hn, er)) return false;
                }
                if (nr > 1) {
                    // Use prompt tensor cores for chunk MTP history (identical to 1-GPU mtp_history).
                    std::vector<int32_t> tmp((size_t) 2 * w.R, 0);
                    for (int i = 0; i < nr - 1; ++i) {
                        tmp[(size_t) i] = tk[i + 1];
                        tmp[(size_t) (w.R + i)] = (int32_t) (p0 + i);
                    }
                    cudaMemcpyAsync(w.io, tmp.data(), tmp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                    embed_rows(m_.embedding(), w.io, nr - 1, E, w.xr, st);
                    mtp_concat(w.xr, w.hn, mt.enorm, mt.hnorm, eps, nr - 1, E, w.proj, st);
                    mx8_pf(p, mt.eh, w.proj, nr - 1, w.xf, st);
                    bk::rms_norm_rows(w.xf, mt.attn_norm, nr - 1, E, eps, w.xa, st);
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
