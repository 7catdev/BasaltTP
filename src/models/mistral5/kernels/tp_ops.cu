// src/models/mistral5/kernels/tp_ops.cu - Mistral 5 TP=2 CUDA kernels (implementation placeholder).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/tp_allreduce.hpp"

#include <stdexcept>

namespace basalt::models::mistral5 {

void gather_rows_tp2(const uint8_t*, const uint8_t*, int64_t, int64_t, const int32_t*, int64_t, uint8_t*, void*) {
    throw std::runtime_error("gather_rows_tp2: not implemented");
}
void latent_masked_sum(const float*, const float*, const int32_t*, const uint8_t*, int, int, int, float*, void*) {
    throw std::runtime_error("latent_masked_sum: not implemented");
}
void tp_latent_combine_allreduce_norm(const float*, const float*, const int32_t*, const uint8_t*, int, int, int,
                                      const float*, float, float*, const basalt::kernels::TpSync&, void*) {
    throw std::runtime_error("tp_latent_combine_allreduce_norm: not implemented");
}
void tp_add_allreduce_f32(const float*, const float*, float*, int, const basalt::kernels::TpSync&, void*) {
    throw std::runtime_error("tp_add_allreduce_f32: not implemented");
}
void tp_mtp_sdsa_moe_ar(const float*, const float*, float*, const float*, const float*, const int32_t*, const uint8_t*,
                        int, int, int, const float*, float, float*, const basalt::kernels::TpSync&, void*) {
    throw std::runtime_error("tp_mtp_sdsa_moe_ar: not implemented");
}
void f32_to_bf16_strided(const float*, int64_t, uint16_t*, int, int64_t, void*) {
    throw std::runtime_error("f32_to_bf16_strided: not implemented");
}
void bf16_to_f32_bulk(const uint16_t*, float*, int64_t, void*) {
    throw std::runtime_error("bf16_to_f32_bulk: not implemented");
}

}  // namespace basalt::models::mistral5
