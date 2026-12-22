// src/models/deepseek41/memory_plan.cpp - the dry run of a DeepSeek V4.1 start (memory_plan.hpp): plan()'s dense tensors from
// the pack's table, the context check against what they leave, the session's staging and the expert tier's placement
// (model::plan_tier) from the tier's own spec and reserve. With gpu-mode tensor, each card's part of load_tp2's split
// (model_tp2.cpp), the expert store's slots and, where RAM is short, its sole copies (tp_experts_home.hpp).
#include "models/deepseek41/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/tp_experts_home.hpp"

#include <algorithm>
#include <atomic>
#include <optional>

namespace basalt::models::deepseek41 {

namespace {

// The prompt path's host buffers (PromptHost::open without a ring): a tensor-mode start has them before its store reads the
// free RAM, the dry run reads it before them.
uint64_t prompt_host_bytes(const Pack& pack) {
    const Geometry& g = pack.geo;
    const uint64_t n = (uint64_t) g.n_embd;
    uint64_t slot = 0;
    bool stq = !pack.experts.empty();
    for (const ExpertLayer& e : pack.experts) {
        slot = std::max(slot, staged_stride(e));
        stq = stq && ds_tp_detail::exl3_family(e.gu_type);
    }
    const uint64_t rows = (uint64_t) std::min(g.n_expert, prefillp::kShareRows);
    uint64_t b = 2 * (stq ? 1 : (uint64_t) prefillp::kStageExperts) * slot +
                 rows * (n * sizeof(float) + kernels::cpu::kNativeActBytes) + (uint64_t) prefillp::kEmbedRows * n * sizeof(float);
    if (const EngramInfo& en = pack.engram; !en.layers.empty()) {
        const uint64_t cols = (uint64_t) en.hash.n_cols();
        b += (uint64_t) prefillp::kEngramRows * cols * (uint64_t) en.row_values * sizeof(float) +
             2 * (uint64_t) prefillp::kMaxChunk * cols * en.row_bytes * en.layers.size();
    }
    return b;
}

// The store's sole copies (DsTpExpertStore::open) for `room` bytes of RAM, `free` bytes for each card's arena and `counts`
// experts a layer at most (empty: all that fit). False with `err` when they do not make up for the RAM.
bool plan_sole(const Pack& pack, const std::string& profile, const uint64_t free[kTpRanks], const std::vector<int64_t> counts[kTpRanks],
               uint64_t room, ds_tp_detail::SolePlan& out, std::string& err) {
    using namespace ds_tp_detail;
    const int NL = pack.geo.n_layers, NE = pack.geo.n_expert;
    std::vector<uint64_t> bytes, len;
    for (const ExpertLayer& e : pack.experts)
        for (int x = 0; x < NE; ++x) bytes.push_back(e.blob_size(x)), len.push_back(align256(bytes.back()));
    std::vector<int32_t> rank;
    if (!load_expert_rank(profile, NL, NE, rank, err)) return false;
    SeedInput in;
    in.n_layers = NL, in.n_expert = NE, in.len = &len, in.rank = &rank, in.by_bytes = counts[0].empty();
    for (int r = 0; r < kTpRanks; ++r) {
        in.arena[r] = free[r] / kSegBytes * kSegBytes;
        in.counts[r] = in.by_bytes ? std::vector<int64_t>((size_t) NL, NE) : counts[r];
    }
    const SeedPlan seeds = plan_seed(in);
    SoleInput s;
    s.n_layers = NL, s.n_expert = NE, s.bytes = &bytes, s.len = &len, s.places = &seeds.places, s.room = room;
    s.loans = DsTpExpertConfig{}.loans;
    for (int r = 0; r < kTpRanks; ++r) s.arena[r] = seed_arena_bytes(in, seeds, r, kSegBytes), s.seg[r] = kSegBytes;
    out = choose_sole(s);
    return true;
}

}  // namespace

// Both cards hold every layer: the same caches, a part each of the dense tensors (tp_shard_of), and slots for different
// experts; the RAM holds every expert, or all but the sole copies on the cards.
void DsModel::plan_tensor(const model::MemoryAsk& ask, DsModel& m, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const Geometry& g = m.pack_.geo;
    const int64_t want = p.context;
    std::string err;
    const auto refuse = [&](const std::string& why) {   // the first refusal is the start's
        if (p.why.empty()) p.why = "deepseek41: " + why;
    };
    if (const std::string no = tp_refusal(req); !no.empty()) refuse(no);
    if (!tp_shard_info(m.pack_, req.draft, m.tp_shard_, err)) {
        refuse(err);
        return;
    }
    uint64_t dense = 0, stage = 0;
    for (const auto& [name, t] : m.pack_.tensors) {
        DsTpShard s;
        if (!tp_shard_of(name, t, g, m.tp_shard_, s, err)) {
            refuse(err);
            return;
        }
        if (m.tp_bf16_gates_.count(name)) s.bytes = t.type == 30 ? t.bytes : t.bytes / 2;   // as load_tp2 places it
        dense += core::cuda_malloc_bytes(s.bytes);
        if (s.place == DsTpPlace::Cols) stage += t.bytes;
    }
    // the drafter on its card, with a whole output matrix of its own beside a striped head (dspark_load.cpp)
    uint64_t drafter = 0, drafter_vhead = 0;
    if (req.draft && !m.pack_.dspark.empty()) {
        if (!dspark_weight_bytes(m.pack_, req.draft_experts, req.profile_dir, drafter, err)) refuse(err);
        if (m.tp_shard_.dspark_full_head) drafter += core::cuda_malloc_bytes(m.pack_.find("output.weight")->bytes);
        drafter_vhead = tp_dspark_vhead_bytes(m.pack_, m.tp_shard_);
    }
    const int drafter_dev = req.drafter_device >= 0 ? req.drafter_device : ask.cards[0].device;

    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    const core::KvFloorShape kv = m.kv_floor_shape(0);
    const uint64_t indexer = ctxp::workspace_bytes(want);
    const uint64_t modules = ds_tp_detail::module_reserve_bytes(m.tier_reserve(0).modules);

    uint64_t ram = 0, slot = 0;
    for (const ExpertLayer& e : m.pack_.experts) {
        ram += core::ram_padded(e.total_bytes(g.n_expert));
        slot = std::max(slot, (e.blob_bytes + 255) / 256 * 256);
    }
    const uint64_t reserve = (uint64_t) m.tiers_.vram_reserve_mib << 20;
    const uint64_t shard_vh = tp_vhead_shard_bytes(m.pack_, m.tp_shard_);
    int64_t avail[kTpRanks] = {0, 0};
    uint64_t free_after = 0, arena[kTpRanks] = {0, 0};
    const ds_tp_detail::BusCfg bus = ds_tp_detail::parse_bus_env();   // its banks come before the arenas
    const uint64_t banks = bus.enabled && !req.diag_tier_frozen ? (uint64_t) bus.mib << 21 : 0;
    for (int r = 0; r < kTpRanks; ++r) {
        const model::CardRoom& room = ask.cards[(size_t) r];
        model::CardMemory c;
        c.device = room.device;
        c.role = r == 0 ? "main" : "tensor";
        c.free = room.free;
        c.total = room.total;
        c.reserve = reserve;
        c.weights = dense;
        c.kv = kv.plan.conv(1) + indexer;
        c.kv_full = kv.plan.conv(want) + indexer;
        c.kv_per_token = (ctxp::context_bytes(want + 1024, ratios, m.cache_format_) - ctxp::context_bytes(want, ratios, m.cache_format_)) / 1024;
        c.workspace = m.session_bytes() + shard_vh;
        if (drafter > 0 && room.device == drafter_dev) {
            c.weights += drafter;
            c.workspace += kDrafterScratch + drafter_vhead;
        }
        // the links' mailboxes, the kernels loaded late, and the page tables of the pinned experts
        c.runtime = kTpLinkReserveBytes + modules + core::pin_mapping_bytes(ram);
        // resolve_context's check on each card: the caches against what the dense tensors leave
        const uint64_t taken = dense + kTpLinkReserveBytes;
        const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, c.free > taken ? c.free - taken : 0, ratios, m.cache_format_);
        const uint64_t need = c.weights + c.kv_full + c.workspace + c.runtime + reserve;
        const std::string at = "GPU " + std::to_string(c.device);
        if (c.weights > c.free)
            refuse("out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights on " + at + ", " +
                   std::to_string(c.free >> 20) + " MiB are free");
        else if (!cp.error.empty())
            refuse(at + ": " + cp.error);
        else if (need > c.free)
            refuse("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB on " + at + ", " +
                   std::to_string(c.free >> 20) + " MiB are free");
        if (need < c.free && slot > 0) avail[r] = (int64_t) ((c.free - need) / slot);
        free_after += c.free > need ? c.free - need : 0;
        arena[r] = c.free > need + banks ? c.free - need - banks : 0;
        p.cards.push_back(c);
    }
    platform::HostMemory hm;
    const uint64_t pinnable = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
    const uint64_t pending = p.host.ple + stage + prompt_host_bytes(m.pack_), ram_reserve = platform::ram_reserve();
    std::string ram_why;
    const bool all_in_ram = ds41_tp_ram_fits(ram, req.resident_budget, pinnable, pending, ram_reserve, ram_why);
    p.host.expert_bytes = ram;
    p.host.experts = p.experts_total;
    if (!p.why.empty()) return;

    // the slots: --expert-cache's exact total, a diagnostic count a layer, or all that fit
    const int64_t fit = std::min(p.experts_total, avail[0] + avail[1]);
    const bool exact = req.expert_cache > 0;
    const int64_t count = exact ? req.expert_cache : req.diag_tier_vram >= 0 ? std::min((int64_t) req.diag_tier_vram * g.n_layers, fit) : fit;
    DsTpSlotSplit split;
    if (!ds41_tp_exact_slots(split, avail, g.n_layers, g.n_expert, (int) count, exact ? req.diag_tier_vram : -1, free_after,
                             m.tiers_.vram_reserve_mib, err)) {
        refuse(err);
        return;
    }
    for (int r = 0; r < kTpRanks; ++r) {
        model::CardMemory& c = p.cards[(size_t) r];
        for (const int64_t n : split.counts[r]) c.experts += n;
        c.experts_full = c.experts;   // sized beside a whole context's caches
        c.expert_bytes = (uint64_t) c.experts * slot;
        p.host.experts -= c.experts;
    }
    if (all_in_ram) return;
    const uint64_t room = ds41_tp_ram_room(req.resident_budget, pinnable, pending, ram_reserve);
    const std::vector<int64_t> whole[kTpRanks];
    ds_tp_detail::SolePlan sole;
    if (!plan_sole(m.pack_, req.expert_profile, arena, exact || req.diag_tier_vram >= 0 ? split.counts : whole, room, sole, err)) refuse(err);
    else if (sole.short_of > 0) refuse(ds_tp_detail::sole_refusal(ram_why, sole, ram, room));
    p.host.expert_bytes = sole.ram;
    static std::atomic<bool> told{false};   // the asked flags are planned first, the driver's alternatives after them
    if (p.why.empty() && !told.exchange(true))
        basalt::log::info("basalt deepseek41", "tensor-mode dry run: %s", ds_tp_detail::sole_text(sole, ram, room).c_str());
}

void DsModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool tensor = req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer && !tensor) {
        p.reason = "deepseek41: the dry run covers one card, gpu-mode peer and gpu-mode tensor";
        return;
    }
    if (tensor && ask.cards.size() != (size_t) kTpRanks) {
        p.reason = "deepseek41: gpu-mode tensor takes exactly two cards";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
        mutable std::optional<std::set<std::string>> bf16_gates;   // gpu-mode tensor's, read from the file once
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = !req.paths.empty() && open_pack(req.paths.front(), r.pack, r.err);
        if (req.paths.empty()) r.err = "no model path";
    });
    if (!read.ok) {
        p.reason = "deepseek41: " + read.err;
        return;
    }
    DsModel m;
    m.pack_ = read.pack;
    std::string err;
    const Geometry& g = m.pack_.geo;
    CacheFormat fmt = CacheFormat::Fp8;
    if (!ask.kv.empty() && !ctxp::cache_format(ask.kv, fmt)) {
        p.reason = "deepseek41: --kv " + ask.kv + ": fp8 or fp16";
        return;
    }
    m.cache_format_ = fmt;
    m.tiers_ = req;
    m.path_ = req.paths.front();
    m.gpus_ = req.gpus;
    m.tier_lo_ = {0, 0};
    m.tier_n_ = {g.n_layers, g.n_layers};
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
    m.tiers_.vram_reserve_mib = reserve.mib;
    const int64_t want = ask.context > 0 ? ask.context : ctxp_default();
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : ctxp::kLegacyContext;
    p.experts_total = (int64_t) g.n_layers * g.n_expert;
    for (const ExpertLayer& e : m.pack_.experts) p.experts_total_bytes += e.total_bytes(g.n_expert);
    p.host.available = ask.host_available;
    if (req.ple_io == "ram" && m.pack_.engram.present) p.host.ple = m.pack_.engram.rows * (uint64_t) m.pack_.engram.row_bytes;
    p.host.ple_mode = m.pack_.engram.present ? (req.ple_io.empty() ? "direct" : req.ple_io) : "";
    if (tensor) {
        m.ctx_ = want;
        if (!read.bf16_gates) read.bf16_gates = tp_bf16_gates(read.pack);
        m.tp_bf16_gates_ = *read.bf16_gates;
        plan_tensor(ask, m, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) reserve.mib << 20;
    // load(): every dense tensor to the card, one allocation each; the token embedding and the Engram table stay in the file
    for (const auto& [name, t] : m.pack_.tensors) c.weights += core::cuda_malloc_bytes(tensor_dev_bytes(name, t));
    const uint64_t free_w = c.free > c.weights ? c.free - c.weights : 0;
    // resolve_context(): the caches of a full context against what the weights leave
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w, ratios, fmt);
    if (c.weights > c.free) {
        p.why = "deepseek41: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (!cp.error.empty()) {
        p.why = "deepseek41: " + cp.error;
    }
    m.ctx_ = want;
    c.kv = ctxp::context_bytes(0, ratios, fmt);
    c.kv_full = ctxp::context_bytes(want, ratios, fmt);
    c.kv_per_token = (ctxp::context_bytes(want + 1024, ratios, fmt) - c.kv_full) / 1024;
    // the session's own buffers before the tier opens: its expert staging and the drafter's weights beside it (its
    // scratch comes later, within the tier's reserve)
    c.workspace = m.session_bytes();
    if (req.draft && !m.pack_.dspark.empty()) {
        uint64_t dsp = 0;
        if (dspark_weight_bytes(m.pack_, req.draft_experts, req.profile_dir, dsp, err)) c.weights += dsp;
    }
    // ExpertTier::open on what is left, with the tier's spec and reserve
    const core::ExpertTierSpec spec = m.tier_spec(0);
    const core::ExpertTier::Reserve r = m.tier_reserve(0);
    model::TierAsk t;
    // the KV floor (--kv-pool full|N), held before the tier out of the pool's budget (what the weights and the first session
    // leave above the reserve and a long chunk's prompt workspaces) and what the tier's least placement leaves
    if (p.why.empty()) {
        const uint64_t free_now = c.free > c.weights ? c.free - c.weights : 0;
        const uint64_t keep = c.reserve + prefillp::chunk_bytes(m.prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
        std::vector<model::KvFloorLaid> laid;
        const uint64_t slots = (uint64_t) (std::max(req.sessions, 1) - 1) * m.slot_buffer_bytes(0);   // out of the budget, as the start takes them
        const auto shape = m.kv_floor_shape(0);
        const uint64_t budget = free_now > keep ? free_now - keep : 0;
        if (!req.kv_floor) p.why = ctxp::pool_refusal(budget > slots ? budget - slots : 0, shape.plan.conv(1), c.device);
        if (!p.why.empty()) return;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_now > c.kv ? free_now - c.kv : 0, budget,
                                                     slots, c.kv}},
                                     laid);
        model::lay_kv_floor(c, laid[0], &t);
    }
    for (const core::ExpertTierSpec::Layer& l : spec.layers) t.blob.push_back(l.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / g.n_layers : -1;
    platform::HostMemory hm;
    t.host_available = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
    t.host_total = std::min(platform::total_physical_memory(), hm.cgroup_limit);
    t.host_buffers = p.host.ple;
    t.ram_reserve = platform::ram_reserve();
    model::TierPeers peers;   // gpu-mode peer: the second cards' blocks, each card holding the peer kernels' buffers first
    peers.cards = &req.gpus;
    peers.rooms = ask.cards;
    peers.keep = core::PeerExperts::device_overhead_bytes(spec.n_embd, spec.n_ff);
    peers.reserve = (uint64_t) spec.peer_reserve_mib << 20;
    for (size_t i = 0; i < spec.peer_reserves_mib.size(); ++i) peers.reserves.push_back((uint64_t) spec.peer_reserve_for(i) << 20);
    model::plan_tier_card(c, t, g.n_layers, "deepseek41: not enough device memory for the expert tier", p, req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
}

}  // namespace basalt::models::deepseek41
