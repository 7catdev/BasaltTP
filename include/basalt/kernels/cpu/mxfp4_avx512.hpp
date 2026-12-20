// include/basalt/kernels/cpu/mxfp4_avx512.hpp - AVX-512 VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_512_fits(int n_embd, int n_ff) noexcept;

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

/// In-place gateless squared ReLU with tanh softcap: x = (max(cap * tanh(x / cap), 0))^2 for n elements.
void mxfp4_512_relu2_cap(float* p, int n, float cap) noexcept;

/// ff[t][r] = relu(cap * tanh((w_r . a[t]) / cap))^2 for gateless MXFP4 up rows [r0, r1) (w_r: n values, row_bytes
/// apart): bitwise equal to mxfp4_512_down_rows followed by mxfp4_512_relu2_cap over the same rows.
void mxfp4_512_up_relu2_rows(const uint8_t* w, size_t row_bytes, int n, float cap, const void* const* act, int nt,
                             float* const* ff, int r0, int r1);

/// Whether a W_down [n_embd][n_ff] can take the column-major layout below (n_embd a multiple of 64, n_ff of 32, both at
/// most 16384).
bool mxfp4_sparse_down_fits(int n_embd, int n_ff) noexcept;

/// Permutes a row-major MXFP4 W_down [n_embd][n_ff] (block_mxfp4 rows) in place into the column-major layout of
/// mxfp4_512_sparse_down_rows: groups of 32 columns, each the n_embd rows' E8M0 scales then 32 columns of n_embd / 2
/// bytes (column j's byte ch * 32 + k: row ch * 64 + k's code low, row ch * 64 + 32 + k's high). The same
/// n_embd * (n_ff / 32) * 17 bytes; a thread-local copy of one matrix is the only extra memory. Nothing happens unless
/// mxfp4_sparse_down_fits. core::unpermute_mxfp4_down_*_gpu (expert_tier.hpp) undoes it on a card. Plain C++, but
/// built with the AVX-512 kernels: call it only where cpu_avx512_ok.
void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff);

/// out[t][r] = sum_c w[r][c] * ff[t][c] in FP32 for rows [r0, r1) (multiples of 64) of a column-major W_down
/// (mxfp4_permute_down_colmajor), reading only the columns where some token's ff[t][c] != 0.
void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
