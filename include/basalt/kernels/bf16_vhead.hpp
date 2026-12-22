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
/// `ld_y`: stride of y's columns in floats (0: n_out, contiguous [ncols, n_out]). A nonzero ld_y must be >= n_out
/// and a multiple of 4; y must be 16-byte aligned.
void bf16_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                void* scratch, void* stream, const int* col_from = nullptr, int64_t ld_y = 0);

/// bf16_vhead's two stages, for a head split by rows over several cards (same arguments, same rules, mirroring
/// mx_vhead.hpp). bf16_vhead_score writes every row's approximate logit and leaves in `scratch` each column's
/// rescoring cutoff (bf16_vhead_cutoffs: device floats, column j's at [j]; -inf when the scores give no bound).
/// bf16_vhead_rescore rescores exactly the rows at or above the cutoffs. Taking the elementwise maximum of the
/// shards' cutoffs (e.g. tp_allmax_f32, since kBf16VheadMaxCols == kTpAllmaxMax == 64) between the stages still
/// rescores every row within the margin of the whole head's 64th largest approximate logit. Each call leaves the
/// histogram and arrival counter in `scratch` zeroed. bf16_vhead is score then rescore.
void bf16_vhead_score(const void* proxy, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                      void* stream, const int* col_from = nullptr, int64_t ld_y = 0);
float* bf16_vhead_cutoffs(void* scratch);
void bf16_vhead_rescore(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        void* scratch, void* stream, const int* col_from = nullptr, int64_t ld_y = 0);

}  // namespace basalt::kernels
