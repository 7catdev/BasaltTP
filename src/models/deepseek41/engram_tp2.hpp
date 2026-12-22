// src/models/deepseek41/engram_tp2.hpp - the Engram key/value product of gpu-mode tensor when each card holds half of the
// rows of engram_kv (tp2_engram_kv_splits). A card writes its half of every token's row in place and zeros the other half;
// the all-reduce then gives both cards the whole rows: x + 0 is x, so only a -0 changes, to +0.
#pragma once

#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::deepseek41 {

/// Whether `w` is one card's half of a matrix of `n_out` rows.
inline bool tp2_engram_half(const DevTensor& w, int n_out) {
    return !w.shape.empty() && w.shape.back() * 2 == (uint64_t) n_out;
}

/// Zeros the peer's half of `T` rows of `kv` [T][n_out]. Rank r's half is columns [r * n_out / 2, (r + 1) * n_out / 2).
inline bool tp2_engram_zero_peer(int r, float* kv, int n_out, int T, cudaStream_t st, std::string& err) {
    const size_t h = (size_t) n_out / 2;
    const cudaError_t ce = cudaMemset2DAsync(kv + (size_t) (1 - r) * h, (size_t) n_out * sizeof(float), 0, h * sizeof(float),
                                             (size_t) T, st);
    if (ce == cudaSuccess) return true;
    (void) cudaGetLastError();
    err = std::string("deepseek41/tp2: Engram half reset: ") + cudaGetErrorString(ce);
    return false;
}

/// kv[T][n_out] = this card's part of the product: all of it from a whole matrix, else its half beside zeros.
inline bool tp2_engram_dense(const DevTensor& w, int r, const float* x, void* scratch_q8_1, float* kv, int n_in, int n_out,
                             int T, cudaStream_t st, std::string& err) {
    if (!tp2_engram_half(w, n_out)) {
        dense_f32(w, x, scratch_q8_1, kv, n_in, n_out, T, st);
        return true;
    }
    if (!tp2_engram_zero_peer(r, kv, n_out, T, st, err)) return false;
    const int h = n_out / 2;
    kernels::native_quantize_q8_1(x, scratch_q8_1, n_in, T, st);
    kernels::native_mxfp8_mmvq_strided(w.ptr, scratch_q8_1, kv + (size_t) r * (size_t) h, n_in, h, n_out, T, st);
    return true;
}

/// Joins the halves of `kv` [T][n_out]; nothing to do for a whole matrix. Both ranks call it for the same layers in the same
/// order, on the stream their other all-reduces of the decode pair run on, and meet at the launch gate first, so neither
/// card spins while the other's host thread is still busy. Any T: the all-reduce goes in inbox-sized pieces.
inline bool tp2_engram_join(const DsModel& m, int r, const DevTensor& w, float* kv, int n_out, int T, cudaStream_t st,
                            std::string& err) {
    if (!tp2_engram_half(w, n_out)) return true;
    if (!m.tp_gate().arrive(r)) {
        err = "deepseek41/tp2: launch gate aborted before the Engram all-reduce";
        return false;
    }
    const kernels::PdlScope no_pdl(false);
    kernels::tp_allreduce_f32(kv, kv, T * n_out, m.tp_dec(r), st);
    return true;
}

}  // namespace basalt::models::deepseek41
