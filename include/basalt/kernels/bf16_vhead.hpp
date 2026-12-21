// include/basalt/kernels/bf16_vhead.hpp - the two-stage BF16 verify head (2-bit int8 tensor-core proxy scoring + exact
// BF16 tensor-core rescoring of rows near each column's top) for 1..64 columns at n_in = 5120, bitwise equal on
// rescored rows to native_bf16_mmvq (type 30).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count bf16_vhead accepts in a single call.
inline constexpr int kBf16VheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of a BF16 head (n_in = 5120, n a multiple of 16), fitted as
/// head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t bf16_vproxy_bytes(int n_in, int64_t n);
void bf16_vproxy_pack(const void* bf16_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kBf16VheadMaxCols columns: y[j * n_out + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_bf16_mmvq), however many there are, so a column's logits do not depend on the other columns.
/// `scratch`: bf16_vhead_scratch_bytes(), zeroed once before first use (each call leaves it zeroed).
size_t bf16_vhead_scratch_bytes();
bool bf16_vhead_supported(int n_in, int n_out, int ncols);
void bf16_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                void* scratch, void* stream, const int* col_from = nullptr);

}  // namespace basalt::kernels
