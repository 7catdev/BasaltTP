// include/basalt/models/deepseek41/tp_config.hpp - frozen TP=2 sharding contract and budget helpers for DeepSeek-V4.1.
#pragma once

#include "basalt/core/exact_slots.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/deepseek41/attn.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

constexpr int kTpRanks = 2;
constexpr int kTpHeads = kAttnHeads / kTpRanks;              // 32 heads per card
constexpr int kTpGroups = kAttnGroups / kTpRanks;            // 4 groups per card
constexpr int kTpOutWidth = kTpGroups * kAttnOutRank;        // 4096 per card
constexpr int kTpAttnIn = kTpHeads * kAttnHeadDim;           // 16384 per card
constexpr int kTpDefaultShexpFf = 2304;
constexpr int kTpDefaultShexpLocalFf = kTpDefaultShexpFf / 2; // 1152

// TpSync allocations (4 distinct pairs, avoiding multi-stream epoch collisions).
// dec needs >= 65536 floats so tp_sync_alloc creates rank-0 head top-k buffers.
constexpr int kTpDecMaxElems = 131072;
constexpr int kTpLatMaxElems = 32768;
constexpr int kTpDsparkMaxElems = 32768;
constexpr uint64_t kTpLinkReserveBytes = 4ull << 20;

/// Quantization block alignment required to split a matrix along its K (input) or N (output) dimension into two halves.
inline int ds41_quant_split_align(int type) {
    switch (type) {
        case 0:  return 1;    // F32
        case 1:  return 1;    // F16
        case 30: return 1;    // BF16
        case 8:  return 32;   // Q8_0
        case 46: return 128;  // MXFP8
        case 12: return 256;  // Q4_K
        case 13: return 256;  // Q5_K
        case 14: return 256;  // Q6_K
        default: return 0;
    }
}

/// True when `nf` splits cleanly into two equal halves aligned for `type` AND whole q8_1 activation blocks (32 values),
/// e.g. 2304->1152 works for MXFP8/BF16/Q8_0, not for Q5_K/Q6_K whose super-block is 256.
inline bool ds41_shexp_can_split(int gate_type, int up_type, int down_type, int nf) {
    if (nf <= 0 || (nf & 1) != 0) return false;
    const int half = nf / 2;
    const int ag = ds41_quant_split_align(gate_type);
    const int au = ds41_quant_split_align(up_type);
    const int ad = ds41_quant_split_align(down_type);
    return (half % 32) == 0 && ag > 0 && au > 0 && ad > 0 && (half % ag) == 0 && (half % au) == 0 && (half % ad) == 0;
}

/// True when `wo_b` `[n_embd][width]` K-splits evenly into two halves aligned for `type` (8192->4096 is always clean).
inline bool ds41_wo_b_can_split(int type, int width) {
    if (width <= 0 || (width & 1) != 0) return false;
    const int a = ds41_quant_split_align(type);
    return a > 0 && ((width / 2) % a) == 0;
}

/// True when `q_b` / MQA splits evenly across 2 cards with an even head count and aligned output width.
inline bool ds41_qb_can_split(int type, int n_heads, int head_dim) {
    if (n_heads <= 0 || (n_heads & 1) != 0 || head_dim <= 0) return false;
    const int a = ds41_quant_split_align(type);
    return a > 0 && (((n_heads / 2) * head_dim) % a) == 0;
}

struct DsTpShardInfo {
    bool split_attn = true;          // q_b (32/32), MQA (32/32), wo_a (4/4), wo_b (4096/4096)
    bool split_shexp = false;        // true when all layers pass ds41_shexp_can_split
    bool striped_head = false;       // true when tp_head_striped(n_vocab) && output.weight shardable
    bool dspark_full_head = false;   // keep full output.weight copy on drafter card (BASALT_TP2_DSPARK_FULL=1 or fallback)
    int local_heads = kTpHeads;
    int local_groups = kTpGroups;
    int local_shexp_ff = kTpDefaultShexpFf;
};

struct DsTpSlotSplit {
    std::vector<int64_t> counts[2];
    int64_t short_of[2] = {-1, -1};
};

/// Distribute an explicit `--expert-cache` slot total evenly across both TP=2 cards and all MoE layers.
inline bool ds41_tp_exact_slots(DsTpSlotSplit& sp, const int64_t avail[2], int n_layers, int n_expert, int count,
                                int diagnostic, uint64_t free_bytes, int reserve_mib, std::string& err) {
    const int64_t fit = std::min((int64_t) n_layers * n_expert, avail[0] + avail[1]);
    if (count > fit) {
        err = core::exact_slots_refusal(count, fit, "", free_bytes, reserve_mib);
        return false;
    }
    if (diagnostic >= 0) {
        err = "use either --expert-cache or --diag-tier-vram in tensor mode";
        return false;
    }
    const int64_t first = std::clamp(((int64_t) count + 1) / 2, std::max<int64_t>(0, count - avail[1]), avail[0]);
    for (int r = 0; r < 2; ++r) {
        const int64_t n = r == 0 ? first : count - first;
        const int64_t start = r == 0 ? 0 : first % n_layers;
        sp.counts[r].assign((size_t) n_layers, n / n_layers);
        for (int64_t i = 0; i < n % n_layers; ++i) ++sp.counts[r][(size_t) ((start + i) % n_layers)];
    }
    return true;
}

/// The most bytes of experts a start pins in RAM: what `available` leaves past the bytes the start still takes (`pending`),
/// their pins' tracking and the reserve, and no more than `budget` (--resident-budget-gib; 0: no limit).
inline uint64_t ds41_tp_ram_room(uint64_t budget, uint64_t available, uint64_t pending, uint64_t reserve) {
    const uint64_t taken = pending + core::pin_tracking_bytes(pending);
    const uint64_t room = available > taken ? core::ram_tier_room(available - taken, core::plan_reserve(reserve), true) : 0;
    return budget ? std::min(room, budget) : room;
}

/// What `bytes` of experts are over that room: the experts that live on a card alone make up for it. The start
/// (tp_experts_impl.hpp) and the dry run (memory_plan.cpp) both ask here.
inline uint64_t ds41_tp_ram_deficit(uint64_t bytes, uint64_t budget, uint64_t available, uint64_t pending, uint64_t reserve) {
    const uint64_t room = ds41_tp_ram_room(budget, available, pending, reserve);
    return bytes > room ? bytes - room : 0;
}

/// Whether every expert fits in RAM; `err` says what it does not fit.
inline bool ds41_tp_ram_fits(uint64_t bytes, uint64_t budget, uint64_t available, uint64_t pending, uint64_t reserve,
                             std::string& err) {
    if (budget && bytes > budget) {
        err = "tensor mode needs " + std::to_string(bytes >> 20) + " MiB of expert RAM, above --resident-budget-gib";
        return false;
    }
    if (ds41_tp_ram_deficit(bytes, budget, available, pending, reserve) > 0) {
        err = "tensor mode cannot pin the full expert store above the RAM reserve";
        return false;
    }
    return true;
}

}  // namespace basalt::models::deepseek41
