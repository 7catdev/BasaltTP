// src/models/deepseek41/session_tp2.hpp - Frozen internal contract for DeepSeek-V4.1 TP=2 session and lockstep prefill.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/models/deepseek41/attn.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;

/// Per-rank persistent caches, streams, rotary tables, and position staging shared by TP=2 decode and prefill.
struct Tp2RankCtx {
    int rank = 0;
    int dev = 0;
    cudaStream_t stream = nullptr;
    std::vector<uint8_t*>* ring = nullptr;      ///< [n_layers] window rings (kWindowSlots * win_row_bytes)
    std::vector<uint8_t*>* comp_kv = nullptr;   ///< [n_layers] compressed KV rows on kv-source layers
    std::vector<uint8_t*>* comp_ik = nullptr;   ///< [n_layers] compressed index keys on kv-source layers
    std::vector<float*>* st_kv = nullptr;       ///< [n_layers] compressor partial-group KV state
    std::vector<float*>* st_sc = nullptr;       ///< [n_layers] compressor partial-group score state
    std::vector<void*>* cws_l = nullptr;        ///< [n_layers] compressor workspace per kv-source layer
    const float* freq[2] = {nullptr, nullptr};  ///< rotary frequency tables (0 = window, 1 = compressed)
    const RopeTable* rope = nullptr;            ///< [2] RopeTable (0 = window, 1 = compressed)
    int32_t* dpos = nullptr;                    ///< [n_layers * 4 * kMaxT] device positions/window bounds
    /// Backs compressed cache rows on this rank's KV pool for positions [0, positions).
    std::function<bool(int64_t positions, std::string& err)> ensure_positions;
};

/// Lockstep v1 TP=2 prompt prefill interface (implemented in prompt_tp2.cpp).
class Tp2Prefill {
public:
    virtual ~Tp2Prefill() = default;
    /// Optional: queued at the start of each layer with streams [T][4][n_embd] on the drafter card's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Runs tokens[0..n) at positions pos0.. in lockstep across both ranks, leaving rings/caches/compressor state
    /// identical to sequential decode. Extends `hist`.
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                     const model::PrefillCallbacks& callbacks) = 0;
    /// Optional embedding prefill (returns error in v1 if unsupported).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                                const model::PrefillCallbacks& callbacks) {
        (void) rows; (void) n; (void) pos0; (void) hist; (void) callbacks;
        err = "deepseek41/tp2: embedding prefill is not supported in v1";
        return false;
    }
    virtual void cancel_ahead() {}
};

/// Creates a TP=2 ModelSession (implemented in session_tp2.cpp).
std::unique_ptr<model::ModelSession> make_tp2_session(DsModel& model, std::string& err);

/// Creates a lockstep TP=2 batched prefill runner (implemented in prompt_tp2.cpp).
std::unique_ptr<Tp2Prefill> make_tp2_prefill(DsModel& model, const Tp2RankCtx ctx[2], int max_chunk, std::string& err);

}  // namespace basalt::models::deepseek41
