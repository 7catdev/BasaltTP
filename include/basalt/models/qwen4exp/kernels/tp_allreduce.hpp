#pragma once
// include/basalt/models/qwen4exp/kernels/tp_allreduce.hpp - Qwen4 TP=2 kernel declarations.
//
// Model-agnostic TP=2 sync, all-reduce, sliced prompt all-reduce, and distributed LM-head primitives live in
// include/basalt/kernels/tp_allreduce.hpp; this header re-exports them and adds the Qwen4-specific fused MoE
// combine+AR, int8 bit-plane row gather, and DFlash2 top-k merge kernels.
#include "basalt/kernels/tp_allreduce.hpp"

namespace basalt::kernels {

/// Fused decode MoE combine + 2-GPU FP32 All-Reduce: computes each rank's weighted routed-expert sum plus optional
/// `shared` in native_moe_combine_multi's exact FP32 arithmetic order, pushes float4s directly to the peer inbox, and
/// sums `rank0 + rank1` into `out` (eliminating the intermediate `out` round-trip and launch).
void tp_moe_combine_allreduce_f32(const float* parts, const float* weights, const float* shared, float* out,
                                  int64_t n_embd, int64_t k, int n_tok, const TpSync& sync, void* stream);

/// One-time P2P gather of `n_rows` listed int8 bit-plane head rows (`row_ids[0..n_rows)`) into contiguous
/// `dst_planes`/`dst_scales`.
void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream);

/// Rank 1 DFlash 2 head_topk push: remaps local row indices through `row_ids` and pushes top-k pairs via P2P.
void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

/// Rank 0 DFlash 2 head_topk merge: waits for Rank 1's push and merges both sorted top-k lists in-place into `lp`.
void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

}  // namespace basalt::kernels
