// src/models/mistral5/kernels/prefill_tp2_ops.cu - TP=2 prefill kernels (SM-balanced gdp_scan_prompt_tp2,
// block-scaled FP8 sliced-AR stream_step_fp8_halves and rms_norm_fp8_halves_kshard).
#include "basalt/models/mistral5/kernels.hpp"
