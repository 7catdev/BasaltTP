// src/models/mistral5/kernels/prefill_tp2_ops.hpp - prefill-only TP=2 stream kernels (BF16 residual streams and
// fused MXFP8 activation plane output matching basalt::prefill::mxfp8::quantize_tokens bit-for-bit).
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// StreamRead extended with optional MXFP8 activation plane output (`[rows][width]` E4M3 codes, then UE8M0 scales at
/// `((rows * width + 15) & ~15)` matching basalt::prefill::mxfp8::quantize_tokens bit-for-bit).
struct PfStreamRead : StreamRead {
    void* out_mxfp8 = nullptr;
};

/// BF16-stream equivalents of embed_streams and replicate_streams: store `[rows][kStreams][width]` in BF16 (uint16_t).
void embed_streams_bf16(const uint16_t* table, const int32_t* tokens, int rows, int width, uint16_t* streams,
                        void* stream);
void replicate_streams_bf16(const float* x, int rows, int width, uint16_t* streams, void* stream);

/// Prefill FP32-stream steps accepting PfStreamRead (fused `out_mxfp8` + hoisted constant mHC gate sigmoids).
void stream_step_pf(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                    float max_forget, const PfStreamRead* reads, int n_reads, float eps, int rows, int width,
                    void* stream);
void stream_step_fp8_halves_pf(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales,
                               const uint8_t* hi_codes, const uint8_t* hi_scales, const float* write,
                               const float* retain, float max_forget, const PfStreamRead* reads, int n_reads, float eps,
                               int rows, int width, void* stream);
void stream_step_bf16_halves_pf(float* streams, const uint16_t* u_lo, const uint16_t* u_hi, const float* write,
                                const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                                float eps, int rows, int width, void* stream);

/// Sequence-parallel step of a rank's own rows (FP32 streams): the update is `update` (+ `update2`), this rank's exact
/// FP32 partial, plus the peer's Q8_0 partial (`peer_codes` [rows][width] INT8, `peer_scales` [rows][width / 32] BF16),
/// so the residual takes one rounding. Without `write` it only reads (update and peer partial unused).
void stream_step_sp_pf(float* streams, const float* update, const float* update2, const uint8_t* peer_codes,
                       const uint8_t* peer_scales, const float* write, const float* retain, float max_forget,
                       const PfStreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

/// Prefill BF16-stream steps: read/write `streams` as BF16 (uint16_t), widen to FP32 for exact arithmetic & norms, and
/// support fused `out_mxfp8` + hoisted constant mHC gate sigmoids.
void stream_step_bf16_streams(uint16_t* streams, const float* update, const float* update2, const float* write,
                              const float* retain, float max_forget, const PfStreamRead* reads, int n_reads, float eps,
                              int rows, int width, void* stream);
void stream_step_fp8_halves_bf16_streams(uint16_t* streams, const uint8_t* lo_codes, const uint8_t* lo_scales,
                                         const uint8_t* hi_codes, const uint8_t* hi_scales, const float* write,
                                         const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                                         float eps, int rows, int width, void* stream);
void stream_step_bf16_halves_bf16_streams(uint16_t* streams, const uint16_t* u_lo, const uint16_t* u_hi,
                                          const float* write, const float* retain, float max_forget,
                                          const PfStreamRead* reads, int n_reads, float eps, int rows, int width,
                                          void* stream);

}  // namespace basalt::models::mistral5
