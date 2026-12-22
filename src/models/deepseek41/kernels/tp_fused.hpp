// src/models/deepseek41/kernels/tp_fused.hpp - Fused DeepSeek-V4.1 TP=2 CUDA kernels for Wave 3 persistent-doorbell
// CUDA-graph execution: 640-thread AR+HC+RMSNorm+Q8_1, AR+HC-only, Phase-B MoE merge+AR+HC(+Norm+Q8_1), GPU v8
// planner with optional Rank-0 doorbell ring trigger, DSpark P2P broadcast, and standalone TP-aware doorbell spin.
#pragma once

#include "basalt/kernels/tp_allreduce.hpp"

#include <cstdint>

namespace basalt::models::deepseek41 {

inline constexpr int kDs41TpWidth = 5120;          ///< DeepSeek-V4.1 hidden width (kAttnEmbd)
inline constexpr int kDs41TpThreads = 640;         ///< 20 warps x 2 float4/thread = 5120 floats, zero bounds check
inline constexpr int kDs41TpQ8Blocks = 160;        ///< 5120 / 32 Q8_1 blocks per row (80 blocks per float4 pass)
inline constexpr int kDs41TpQ8BlockBytes = 36;     ///< half2 (d, sum) + 32 int8 codes (matches native_quantize_q8_1)
inline constexpr int kDs41TpHcMult = 4;            ///< hyper-connection stream count (kHcMult)
inline constexpr int kDs41TpHcCoef = 24;           ///< pre[4], post[4], comb[16] (kHcCoef)
inline constexpr int kDs41TpMaxT = 16;             ///< max tokens per decode window (kMaxT)
inline constexpr int kDs41TpMaxK = 8;              ///< max routed experts per token
inline constexpr int kDs41TpMaxPairs = 128;        ///< kDs41TpMaxT * kDs41TpMaxK
inline constexpr int kDs41TpMaxExperts = 512;      ///< max routed expert count supported by 9-bit ballot radix sort
inline constexpr int kDs41TpDsparkMaxRows = 5;     ///< max rows per DSpark broadcast (kDsparkBlock)
inline constexpr int kDs41TpSplit = 10;            ///< CTAs/row for T <= 4 (128 thr x 1 float4 = 512 floats/CTA)
inline constexpr int kDs41TpSplitMaxT = 4;         ///< max T using row-split grid (T * 10 <= 40 CTAs)
inline constexpr int kDs41TpSplitThreads = 128;    ///< 4 warps = 16 Q8_1 blocks per split CTA
inline constexpr int kDs41TpRowSsFloats = 2 * kDs41TpMaxT * kDs41TpSplit;  ///< double-buffered partial ss [320]
inline constexpr int kDs41TpRowCntWords = 2 * kDs41TpMaxT + 1;             ///< double-buffered counters + norm epoch [33]

/// Wire format for TP=2 all-reduce and DSpark broadcast payloads inside TpSync's 4-slot ring.
/// Both formats are rank-symmetric: each rank computes decode(encode(mine)) + decode(peer) in rank-0-first order.
enum class Ds41WireFormat : int {
    F32 = 0,   ///< Exact FP32 (5120 * 4 = 20480 B/row)
    BF16 = 1,  ///< Round-to-nearest-even BF16 (5120 * 2 = 10240 B/row)
};

/// Mapped pinned host doorbell shared between Rank 0 GPU and the host CPU MoE runner (matches Mistral-5 MoeBell).
/// `ring` encodes mode (1) | (layer << 8) | (rows << 16); `done` receives `ticket` when CPU miss rows are ready;
/// non-zero `abort` terminates both doorbell spins and the paired TP exchange via tp_detail::give_up.
struct Ds41MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};

/// Mapped pinned host bus-fetch plan written by the doorbell thread and copied to local VRAM by ds41_doorbell_spin_plan.
/// `pair_flag[p]` tells ds41_moe_merge_ar_hc where pair p comes from: 0=normal, 1=bus_rows[p], 2=skip (peer/dropped).
struct Ds41BusPlan {
    unsigned long long grp_ptr[kDs41TpMaxPairs];
    int32_t grp_start[kDs41TpMaxPairs + 1];
    int32_t n_groups;
    int32_t ent_dst[kDs41TpMaxPairs];
    int32_t ent_tok[kDs41TpMaxPairs];
    int32_t ent_expert_ids[kDs41TpMaxPairs];
    uint8_t pair_flag[kDs41TpMaxPairs];
};

/// Arguments for `ds41_tp_ar_hc_norm_q8` (640 threads, grid = T).
/// Fuses: allreduce(in_local) -> optional out_ar -> hc_post(ar, x, coef_post) -> x_out -> hc_pre_rms_norm ->
/// optional cur, out_norm -> optional out_q8 (160 Q8_1 blocks/row). In-place `out_ar == in_local` and `x_out == x`
/// are safe.
struct Ds41TpArHcNormQ8Args {
    const float* in_local = nullptr;       ///< [T][5120] local partial to all-reduce
    float* out_ar = nullptr;               ///< optional [T][5120] all-reduced row (may be null or alias in_local)
    const float* x = nullptr;              ///< [T][4][5120] input hyper-connection streams
    const float* coef_post = nullptr;      ///< [T][coef_post_stride] hc_post coefficients (post[4] at +4, comb[16] at +8)
    int coef_post_stride = kDs41TpHcCoef;
    float* x_out = nullptr;                ///< [T][4][5120] output hyper-connection streams (may alias x)
    const float* coef_pre = nullptr;       ///< [T][coef_pre_stride] hc_pre coefficients (pre[4] at +0)
    int coef_pre_stride = kDs41TpHcCoef;
    const float* norm_w = nullptr;         ///< [5120] RMSNorm weight
    float rms_eps = 1e-6f;
    float* cur = nullptr;                  ///< optional [T][5120] collapsed row before norm (may be null)
    float* out_norm = nullptr;             ///< [T][5120] normalized output row
    void* out_q8 = nullptr;                ///< optional [T][160] Q8_1 blocks (36 B each, may be null)
    float* row_ss = nullptr;               ///< optional [kDs41TpRowSsFloats] deterministic split-norm scratch
    uint32_t* row_cnt = nullptr;           ///< optional [kDs41TpRowCntWords] split-norm counters + epoch (zeroed)
    int T = 0;                             ///< 1..kDs41TpMaxT
    Ds41WireFormat wire = Ds41WireFormat::F32;
};

/// Arguments for `ds41_tp_ar_hc_only` (640 threads, grid = T).
/// Fuses: allreduce(in_local) -> optional out_ar -> hc_post(ar, x, coef_post) -> x_out.
struct Ds41TpArHcOnlyArgs {
    const float* in_local = nullptr;       ///< [T][5120] local partial to all-reduce
    float* out_ar = nullptr;               ///< optional [T][5120] all-reduced row (may be null or alias in_local)
    const float* x = nullptr;              ///< [T][4][5120] input hyper-connection streams
    const float* coef_post = nullptr;      ///< [T][coef_post_stride] hc_post coefficients
    int coef_post_stride = kDs41TpHcCoef;
    float* x_out = nullptr;                ///< [T][4][5120] output hyper-connection streams (may alias x)
    int T = 0;                             ///< 1..kDs41TpMaxT
    Ds41WireFormat wire = Ds41WireFormat::F32;
};

/// Arguments for `ds41_moe_merge_ar_hc` (Phase B fused kernel, 640 threads, grid = T).
/// Optionally waits on `bell` (Rank 0 only, when a row has a CPU miss), runs masked `weighted_sum_window` reading
/// GPU hits from `ex_rows` and CPU misses from mapped `host_rows` via `ld.global.cv`, optionally adds `sh_out`,
/// then fuses TP all-reduce + `hc_post`, and (when `out_norm != nullptr`) fuses `hc_pre_rms_norm` + optional `out_q8`.
struct Ds41MoeMergeArHcArgs {
    const float* ex_rows = nullptr;        ///< [T * K][5120] local GPU routed expert outputs
    const float* bus_rows = nullptr;       ///< optional [T * K][5120] local GPU bus-fetched expert outputs
    const uint8_t* d_bus_mask = nullptr;   ///< optional [T * K]: 0=normal, 1=bus_rows, 2=skip (peer-fetched/dropped)
    const float* host_rows = nullptr;      ///< optional [T * K][5120] mapped host CPU miss outputs (ld.global.cv)
    const float* rw = nullptr;             ///< [T * K] router weights
    const int32_t* rids = nullptr;         ///< [T * K] routed expert IDs (-1 = inactive)
    const uint8_t* d_mask = nullptr;       ///< optional [n_expert] non-zero for experts this rank sums
    const uint64_t* d_ring_tab = nullptr;  ///< optional [n_expert] (Rank 0): 0 means CPU miss (read host_rows)
    const float* sh_out = nullptr;         ///< optional [T][5120] shared expert output to add
    Ds41MoeBell* bell = nullptr;           ///< optional Rank 0 host doorbell (null on Rank 1)
    const uint32_t* seq = nullptr;         ///< device ticket counter written by ds41_plan_v8_kernel (required if bell)
    bool wait_bell_always = false;         ///< FG_BUS=1 on Rank 0: always wait bell->done so next layer cannot race
    int abort_every = 8;                   ///< poll period for bell->abort / sync.d_abort inside doorbell_spin_tp
    int T = 0;                             ///< 1..kDs41TpMaxT
    int K = 0;                             ///< 1..kDs41TpMaxK
    int n_expert = 0;                      ///< 1..kDs41TpMaxExperts

    float* out_ar = nullptr;               ///< optional [T][5120] all-reduced row
    const float* x = nullptr;              ///< [T][4][5120] input hyper-connection streams
    const float* coef_post = nullptr;      ///< [T][coef_post_stride] hc_post coefficients
    int coef_post_stride = kDs41TpHcCoef;
    float* x_out = nullptr;                ///< [T][4][5120] output hyper-connection streams (may alias x)

    const float* coef_pre = nullptr;       ///< optional [T][coef_pre_stride] hc_pre coefficients (if out_norm != null)
    int coef_pre_stride = kDs41TpHcCoef;
    const float* norm_w = nullptr;         ///< optional [5120] RMSNorm weight (required if out_norm != null)
    float rms_eps = 1e-6f;
    float* cur = nullptr;                  ///< optional [T][5120] collapsed row before norm
    float* out_norm = nullptr;             ///< optional [T][5120]; non-null enables fused hc_pre_rms_norm (+ out_q8)
    void* out_q8 = nullptr;                ///< optional [T][160] Q8_1 blocks (used when out_norm != null)
    float* row_ss = nullptr;               ///< optional [kDs41TpRowSsFloats] deterministic split-norm scratch
    uint32_t* row_cnt = nullptr;           ///< optional [kDs41TpRowCntWords] split-norm counters + epoch (zeroed)

    Ds41WireFormat wire = Ds41WireFormat::F32;
};

/// Arguments for `ds41_plan_v8_kernel` (1 CTA, 128 threads, 9-bit ballot radix sort).
/// Builds the exact device plan layout consumed by `basalt::kernels::exl3_expert_grouped_v8_dev` for local GPU hits
/// (`0 <= e < n_expert && d_tab[e] != 0 && (!d_mask || d_mask[e] != 0)`), and on Rank 0 optionally triggers
/// `bell->ring` when at least one pick is a CPU miss (`d_ring_tab[e] == 0` and not local/masked out).
/// Note: `ent_expert_ids` is indexed by original pair `p = ent_dst[e]` (matching `exl3_in_v8_dev_kernel`).
struct Ds41PlanV8Args {
    const int32_t* rids = nullptr;         ///< [T * K] routed expert IDs (-1 = inactive)
    const uint64_t* d_tab = nullptr;       ///< [n_expert] device blob pointers (0 = not local on this card)
    const uint8_t* d_mask = nullptr;       ///< optional [n_expert] own mask (non-zero for experts this rank handles)
    const uint64_t* d_ring_tab = nullptr;  ///< optional [n_expert] (Rank 0): 0 = CPU miss, non-zero = on either GPU
    int T = 0;                             ///< 1..kDs41TpMaxT
    int K = 0;                             ///< 1..kDs41TpMaxK
    int n_expert = 0;                      ///< 1..kDs41TpMaxExperts
    int layer = 0;                         ///< 0..255 (encoded into bell->ring bits [8..15])

    unsigned long long* grp_ptr = nullptr; ///< [T * K] output device blob ptr per active group
    int32_t* grp_start = nullptr;          ///< [T * K + 1] output entry start offset per active group + sentinel
    int32_t* n_groups = nullptr;           ///< [1] output number of active local groups
    int32_t* ent_dst = nullptr;            ///< [T * K] output original pair index p in [0, T*K)
    int32_t* ent_tok = nullptr;            ///< [T * K] output token index p / K
    int32_t* ent_expert_ids = nullptr;     ///< [T * K] output expert id at index p (-1 if not local)

    uint32_t* d_ring_mask = nullptr;       ///< optional [1] row bitmask of CPU-miss rows (0 when all GPU-owned)
    int32_t* ids_m = nullptr;              ///< optional [T * K] host-visible routed IDs (-1 for non-CPU slots)
    const float* x_src = nullptr;          ///< optional [T][x_width] activations copied to x_host for CPU-miss rows
    float* x_host = nullptr;               ///< optional [T][x_width] mapped host activation buffer for CPU misses
    int x_width = kDs41TpWidth;
    Ds41MoeBell* bell = nullptr;           ///< optional Rank 0 host doorbell (null on Rank 1)
    uint32_t* seq = nullptr;               ///< device ticket counter (required if bell != nullptr or always_ring)
    bool always_ring = false;              ///< FG_BUS=1: bump seq (and ring bell on Rank 0) even when off_rows == 0
};

void ds41_tp_ar_hc_norm_q8(const Ds41TpArHcNormQ8Args& a, const kernels::TpSync& sync, void* stream);
void ds41_tp_ar_hc_only(const Ds41TpArHcOnlyArgs& a, const kernels::TpSync& sync, void* stream);
void ds41_moe_merge_ar_hc(const Ds41MoeMergeArHcArgs& a, const kernels::TpSync& sync, void* stream);
void ds41_plan_v8_kernel(const Ds41PlanV8Args& a, void* stream);

/// 1-CTA P2P broadcast of `[n][width]` (n <= kDs41TpDsparkMaxRows, width % 4 == 0, default 5120) from rank 0 to rank 1
/// over `sync` (typically `DsModel::tp_dspark`). Chunks automatically if the payload exceeds one ring slot.
/// On rank 0, `src` is read and `dst` (if non-null, may alias `src`) receives the wire-decoded copy.
/// On rank 1, `src` may be null and `dst` receives the broadcast rows.
void ds41_tp_dspark_bcast_f32(const float* src, float* dst, int n, int width, const kernels::TpSync& sync, void* stream);
void ds41_tp_dspark_bcast_bf16(const float* src, float* dst, int n, int width, const kernels::TpSync& sync, void* stream);

/// Standalone 1-thread TP-aware doorbell spin (checks bell->done == *seq, bell->abort, and sync.d_abort; calls
/// tp_detail::give_up on bell->abort). `ok_out` (optional [1]) receives 1 on done, 0 on abort.
void ds41_doorbell_spin_tp(Ds41MoeBell* bell, const uint32_t* seq, const kernels::TpSync& sync, void* stream,
                           int abort_every = 8, uint32_t* ok_out = nullptr);

/// 1-CTA (128-thread) TP-aware doorbell spin + copy of mapped `Ds41BusPlan` into local VRAM for `exl3_v8_dev`.
/// When `h_plan->n_groups <= 0` or on abort, skips copying group/entry arrays and stores `*d_n_groups = 0`.
void ds41_doorbell_spin_plan(Ds41MoeBell* bell, const uint32_t* seq, const Ds41BusPlan* h_plan,
                             unsigned long long* d_grp_ptr, int32_t* d_grp_start, int32_t* d_n_groups,
                             int32_t* d_ent_dst, int32_t* d_ent_tok, int32_t* d_ent_expert_ids,
                             uint8_t* d_bus_mask, int pairs, const kernels::TpSync& sync, void* stream,
                             int abort_every = 8);

}  // namespace basalt::models::deepseek41
