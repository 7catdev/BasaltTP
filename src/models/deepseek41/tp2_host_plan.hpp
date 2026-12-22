// src/models/deepseek41/tp2_host_plan.hpp - host-only choices of gpu-mode tensor, free of CUDA so a CPU test can drive them:
// the prompt chunk sizes the batched prefill tries, how much of the expert arenas a prompt may borrow, whether engram_kv
// is split between the cards, and the tail skip's ranks by layer.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::deepseek41 {
namespace ds_tp_detail {

/// The integer of env `name` clamped to [lo, hi]; `unset` when it is not set or not a number.
inline int env_int(const char* name, int lo, int hi, int unset) {
    const char* s = std::getenv(name);
    if (!s) return unset;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return end == s ? unset : (int) std::clamp<long>(v, lo, hi);
}

}  // namespace ds_tp_detail

/// The most bytes of a card's expert arena a prompt borrows: BASALT_TP2_FAST_LEND_MIB, 512..2560 (default 2048).
inline uint64_t tp2_lend_bytes() { return (uint64_t) ds_tp_detail::env_int("BASALT_TP2_FAST_LEND_MIB", 512, 2560, 2048) << 20; }

/// The loans the start keeps clear of sole copies, the preferred size first: what a prompt may borrow, then smaller ones.
inline std::vector<uint64_t> tp2_loan_sizes() {
    std::vector<uint64_t> out = {tp2_lend_bytes()};
    for (const uint64_t b : {2ull << 30, 1ull << 30, 512ull << 20})
        if (b < out.back()) out.push_back(b);
    return out;
}

namespace tp2_batch {

constexpr int kFastMinTokens = 64, kFastMaxChunk = 8192;
constexpr int kFastPassChunk = 1024;   // chunks from here up are sized by the number of passes

/// The fewest tokens a prompt borrows expert memory for: BASALT_TP2_FAST_LEND_MIN (default 1024).
inline int fast_lend_min_tokens() { return ds_tp_detail::env_int("BASALT_TP2_FAST_LEND_MIN", 16, INT_MAX, 1024); }

/// The chunk sizes to try for a prompt of `n` tokens, the largest first. A pass over the experts costs about the same at any
/// chunk size, so for each number of passes k, from the fewest up, there is the smallest chunk (a multiple of 16) that reads
/// the prompt in k. Below kFastPassChunk the sizes halve.
inline std::vector<int> fast_chunk_sizes(int n) {
    std::vector<int> out;
    if (n < kFastMinTokens) return out;
    for (int k = (n + kFastMaxChunk - 1) / kFastMaxChunk;; ++k) {
        const int s = std::min((((n + k - 1) / k) + 15) / 16 * 16, n);
        if (!out.empty() && s < kFastPassChunk) break;
        if (out.empty() || s < out.back()) out.push_back(s);
        if (s <= kFastPassChunk) break;
    }
    for (int s = std::min(kFastMaxChunk, n); s >= kFastMinTokens; s /= 2)
        if (s < out.back()) out.push_back(s);
    return out;
}

}  // namespace tp2_batch

/// Whether each card holds half of the rows of a layer's `engram_kv.weight` ({n_cols * 256, 5 * n_embd}). Only MXFP8 (ggml
/// type 46) has a product that writes its rows at a stride, and MMQ takes it in blocks of 128 rows; any other type or
/// shape stays whole on both cards, as BASALT_TP2_ENGRAM_SPLIT=0 leaves every one.
inline bool tp2_engram_kv_splits(int type, const std::vector<uint64_t>& shape, uint64_t bytes, uint64_t n_embd) {
    const char* s = std::getenv("BASALT_TP2_ENGRAM_SPLIT");
    if (s && std::strcmp(s, "0") == 0) return false;
    if (type != 46 || shape.size() != 2 || n_embd == 0) return false;
    const uint64_t cols = shape[0], rows = shape[1];
    return cols > 0 && cols % 256 == 0 && rows == 5 * n_embd && rows % 256 == 0 && bytes == rows * (cols / 32 * 33);
}

/// Reads "0-19:4,20-39:2" (layer or first-last, then the first rank that is dropped, 0: none) into `out` [n_layers], -1 for
/// the layers it does not name. False, with `out` empty, when it is malformed or names a layer the model does not have.
inline bool parse_tail_layers(const char* spec, int n_layers, std::vector<int>& out) {
    out.assign((size_t) std::max(n_layers, 0), -1);
    const auto num = [&](long& v) {
        if (*spec < '0' || *spec > '9') return false;
        char* end = nullptr;
        v = std::strtol(spec, &end, 10);
        spec = end;
        return true;
    };
    for (;;) {
        long a = 0, b = 0, rank = 0;
        bool ok = num(a);
        b = a;
        if (ok && *spec == '-') ++spec, ok = num(b);
        ok = ok && *spec == ':';
        if (ok) ++spec, ok = num(rank);
        if (!ok || b < a || b >= n_layers || rank > 16 || (*spec != ',' && *spec != '\0')) return out.clear(), false;
        std::fill(out.begin() + a, out.begin() + b + 1, (int) rank);
        if (*spec == '\0') return true;
        ++spec;
    }
}

}  // namespace basalt::models::deepseek41
