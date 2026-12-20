// include/basalt/kernels/native_bf16.hpp - BF16-weight GEMVs with a fused epilogue (src/kernels/cuda/native_bf16.cu;
// the plain ones are in bf16_gemv.hpp).
#pragma once

#include <cstdint>

namespace basalt::kernels {

struct TpSync;

/// bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, n_out, n_in, n_out, n_tok) plus add_in (y + add_in, an IEEE FP32 add: a
/// row of [n_tok][n_out]) as one rank's partial of a TP=2 decode all-reduce, pushed from the GEMV's epilogue: token k's
/// n_out sums rounded to BF16 (nearest even) into y_bf16[k * n_out ..] and into the peer's inbox slot of the next epoch
/// as the BF16 wire (the protocol: src/kernels/cuda/native_mmvq_mx_epilogue.cuh). The all-reduce's consumer runs next on
/// the stream. y_bf16 must not overlap add_in or x. false (nothing launched): the shape (n_in 384, n_out a multiple of 16,
/// n_tok 1..16, x 8-byte and w 4-byte aligned) or the pair (P2P, n_tok x n_out BF16 in a slot) does not fit.
bool bf16_gemv_fp32_mmvf_add_tp_push(const float* x, int64_t ldx, const uint16_t* w, const float* add_in,
                                     uint16_t* y_bf16, int64_t n_in, int64_t n_out, int n_tok, const TpSync& sync,
                                     void* stream);

}  // namespace basalt::kernels
