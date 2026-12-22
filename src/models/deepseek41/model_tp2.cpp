// src/models/deepseek41/model_tp2.cpp - --gpu-mode tensor: the dense tensors placed on two cards (whole on both, or half on
// each by rows, by the product's inner dimension or by the head's 128-row stripes), the pair's links and worker, and the
// opening of the routed experts' store. What goes where is tp_shard_info and tp_shard_of, which the dry run
// (memory_plan.cpp) asks too.
#include "models/deepseek41/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tp_worker.hpp"
#include "basalt/kernels/bf16_vhead.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/tp_experts.hpp"
#include "models/deepseek41/tp_experts_bus.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>

namespace basalt::models::deepseek41 {

namespace bk = basalt::kernels;

namespace {

constexpr int kTypeF32 = 0, kTypeQ6K = 14, kTypeBF16 = 30;
constexpr uint64_t kStripeRows = 128;   // kernels::tp_head_stripe_id's stripes
constexpr int kLinks = 3;               // the pairs below: the window's, the side stream's, the drafter's

std::string dims(const std::vector<uint64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

/// The part of a `blk.<layer>.` name after the layer; empty for a global tensor.
std::string layer_suffix(const std::string& name) {
    if (model::pack_json::tensor_layer(name) < 0) return {};
    return name.substr(name.find('.', 4) + 1);
}

/// Whether the `bytes` of F32 values at `off` are all exact BF16 values. False with `read` false when the file cannot be read.
bool f32_is_bf16(int fd, uint64_t off, uint64_t bytes, bool& read) {
    std::vector<uint32_t> buf(1u << 18);
    read = true;
    for (uint64_t at = 0; at < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - at, buf.size() * 4);
        if (!platform::pread_all(fd, buf.data(), n, off + at)) return read = false;
        uint32_t any = 0;
        for (uint64_t i = 0; i < n / 4; ++i) any |= buf[(size_t) i];
        if (any & 0xffffu) return false;
        at += n;
    }
    return bytes > 0 && bytes % 4 == 0;
}

int shexp_ff(const Geometry& g) { return g.n_ff_exp * std::max(g.n_shared, 1); }

// A tensor whose halves the loader takes apart on the host: rows of `row_bytes`, each row's two halves to the two cards.
struct ColSplit {
    std::string name;
    uint64_t file_off = 0, rows = 0, row_bytes = 0, stage_off = 0;
    void* dst[kTpRanks] = {};
};

}  // namespace

std::string tp_refusal(const model::LoadRequest& req) {
    if (req.gpus.cards.size() != (size_t) kTpRanks) return "--gpu-mode tensor takes exactly two cards";
    if (req.gpus.diag_same || req.gpus.cards[0].device == req.gpus.cards[1].device)
        return "--gpu-mode tensor needs two distinct CUDA devices";
    if (req.sessions > 1) return "--gpu-mode tensor supports --max-running 1 only";
    if (req.vision) return "--gpu-mode tensor does not support --vision";
    if (req.kv_floor != 0) return "--gpu-mode tensor does not support --kv-pool N|full";
    if (req.drafter_device >= 0 && req.drafter_device != req.gpus.cards[0].device &&
        req.drafter_device != req.gpus.cards[1].device)
        return "--drafter-device must be one of the two --gpu-mode tensor cards";
    return {};
}

std::set<std::string> tp_bf16_gates(const Pack& pack) {
    std::set<std::string> out;
    const char* v = std::getenv("BASALT_TP2_ROUTER_BF16");
    if (v && std::strcmp(v, "0") == 0) return out;
    int fd = -1;
    for (const auto& [name, t] : pack.tensors) {
        if (layer_suffix(name) != "ffn_gate_inp.weight") continue;
        if (t.type == kTypeF32) {
            if (fd < 0) fd = platform::open_fd_utf8(pack.gguf_path);
            bool read = false;
            if (fd < 0 || !f32_is_bf16(fd, t.offset, t.bytes, read)) {
                log::warn("basalt deepseek41", "tp2: %s stays F32: %s", name.c_str(),
                          read ? "its values are not exact in BF16" : "its values cannot be read to check them");
                continue;
            }
        } else if (t.type != kTypeBF16) {
            continue;
        }
        out.insert(name);
    }
    if (fd >= 0) platform::close_fd(fd);
    return out;
}

bool DsModel::series_at_max_window() const {
    const char* v = std::getenv("BASALT_DS41_SERIES");
    return !(v && std::strcmp(v, "0") == 0);
}

bool tp_shard_info(const Pack& pack, bool draft, DsTpShardInfo& info, std::string& err) {
    const Geometry& g = pack.geo;
    info = DsTpShardInfo{};
    const int nf = shexp_ff(g);
    // a half also has to be whole q8_1 blocks (32 values), the activations of every product, whatever the weights' type
    bool shexp = nf > 0 && nf % 64 == 0;
    for (int l = 0; l < g.n_layers; ++l) {
        for (const char* s : {"attn_q_b.weight", "attn_sinks.weight", "attn_output_a.weight", "attn_output_b.weight", "ffn_gate_inp.weight"})
            if (!pack.find(l, s)) {
                err = "layer " + std::to_string(l) + " has no " + s;
                return false;
            }
        const int qb = pack.find(l, "attn_q_b.weight")->type, oa = pack.find(l, "attn_output_a.weight")->type;
        const int ob = pack.find(l, "attn_output_b.weight")->type;
        if (!ds41_qb_can_split(qb, kAttnHeads, kAttnHeadDim) || ds41_quant_split_align(oa) == 0 ||
            !ds41_wo_b_can_split(ob, kAttnGroups * kAttnOutRank)) {
            err = "--gpu-mode tensor cannot split layer " + std::to_string(l) + "'s attention matrices (ggml types " +
                  std::to_string(qb) + ", " + std::to_string(oa) + ", " + std::to_string(ob) + ")";
            return false;
        }
        const TensorRef *gt = pack.find(l, "ffn_gate_shexp.weight"), *up = pack.find(l, "ffn_up_shexp.weight");
        const TensorRef* dn = pack.find(l, "ffn_down_shexp.weight");
        shexp = shexp && gt && up && dn && ds41_shexp_can_split(gt->type, up->type, dn->type, nf);
    }
    info.split_shexp = shexp;
    info.local_shexp_ff = shexp ? nf / kTpRanks : nf;
    const TensorRef* head = pack.find("output.weight");
    if (!head) {
        err = "the pack has no output.weight";
        return false;
    }
    info.striped_head = bk::tp_head_striped(g.n_vocab) && ds41_quant_split_align(head->type) > 0;
    info.dspark_full_head =
        info.striped_head && draft && !pack.dspark.empty() && !tp_dspark_striped_enabled(pack, info);
    return true;
}

uint64_t tp_vhead_shard_bytes(const Pack& pack, const DsTpShardInfo& info) {
    const TensorRef* head = info.striped_head ? pack.find("output.weight") : nullptr;
    if (!head || head->type != kTypeBF16) return 0;
    const char* v = std::getenv("BASALT_BF16_VHEAD");
    if (v && v[0] == '0' && v[1] == '\0') return 0;
    const int E = (int) pack.geo.n_embd, half_v = (int) (pack.geo.n_vocab / 2);
    if (!bk::bf16_vhead_supported(E, half_v, 1)) return 0;
    const size_t proxy = bk::bf16_vproxy_bytes(E, half_v), scratch = bk::bf16_vhead_scratch_bytes();
    return proxy ? core::cuda_malloc_bytes(proxy) + core::cuda_malloc_bytes(scratch) : 0;
}

bool tp_dspark_striped_enabled(const Pack& pack, const DsTpShardInfo& info) {
    if (!info.striped_head || tp_vhead_shard_bytes(pack, info) == 0) return false;
    const char* full = std::getenv("BASALT_TP2_DSPARK_FULL");
    return !(full && full[0] != '\0' && full[0] != '0');
}

uint64_t tp_dspark_vhead_bytes(const Pack& pack, const DsTpShardInfo& info) {
    const TensorRef* head = info.dspark_full_head ? pack.find("output.weight") : nullptr;
    if (!head) return 0;
    const int E = (int) pack.geo.n_embd, V = (int) pack.geo.n_vocab;
    size_t proxy = 0, scratch = 0;
    if (head->type == kTypeBF16) {
        const char* v = std::getenv("BASALT_BF16_VHEAD");   // on unless "0", as load() reads it
        if ((v && v[0] == '0' && v[1] == '\0') || !bk::bf16_vhead_supported(E, V, 1)) return 0;
        proxy = bk::bf16_vproxy_bytes(E, V), scratch = bk::bf16_vhead_scratch_bytes();
    } else if (head->type == kTypeQ6K && bk::q6k_vhead_supported(E, V, 1)) {
        proxy = bk::q6k_vproxy_bytes(E, V), scratch = bk::q6k_vhead_scratch_bytes();
    }
    return proxy ? core::cuda_malloc_bytes(proxy) + core::cuda_malloc_bytes(scratch) : 0;
}

bool tp_shard_of(const std::string& name, const TensorRef& t, const Geometry& g, const DsTpShardInfo& info, DsTpShard& out,
                 std::string& err) {
    out = DsTpShard{};
    out.shape = t.shape;
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") {
        out.place = DsTpPlace::File;
        return true;
    }
    const std::string suf = layer_suffix(name);
    const uint64_t E = (uint64_t) g.n_embd, nf = (uint64_t) shexp_ff(g);
    std::vector<uint64_t> want;   // the shape a split reads
    if (name == "output.weight") {
        if (info.striped_head) out.place = DsTpPlace::Stripes, want = {E, (uint64_t) g.n_vocab};
    } else if (info.split_attn && suf == "attn_q_b.weight") {
        out.place = DsTpPlace::Rows, want = {(uint64_t) kAttnQRank, (uint64_t) kAttnHeads * kAttnHeadDim};
    } else if (info.split_attn && suf == "attn_sinks.weight") {
        out.place = DsTpPlace::Rows, want = {(uint64_t) kAttnHeads};
    } else if (info.split_attn && suf == "attn_output_a.weight") {   // a group is kAttnOutRank rows, the groups in order
        out.place = DsTpPlace::Rows, want = {(uint64_t) kAttnGroupIn, (uint64_t) kAttnGroups * kAttnOutRank};
    } else if (info.split_attn && suf == "attn_output_b.weight") {
        out.place = DsTpPlace::Cols, want = {(uint64_t) kAttnGroups * kAttnOutRank, E};
    } else if (info.split_shexp && (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight")) {
        out.place = DsTpPlace::Rows, want = {E, nf};
    } else if (info.split_shexp && suf == "ffn_down_shexp.weight") {
        out.place = DsTpPlace::Cols, want = {nf, E};
    }
    if (out.place == DsTpPlace::Both) {
        out.bytes = tensor_dev_bytes(name, t);
        return true;
    }
    TensorInfo ti;
    ti.shape = t.shape;
    ti.type = (uint32_t) t.type;
    const uint64_t payload = tensor_payload_bytes(ti);
    if (t.shape != want || payload == 0 || payload != t.bytes) {
        err = "--gpu-mode tensor cannot split " + name + ": ggml type " + std::to_string(t.type) + " " + dims(t.shape) + " in " +
              std::to_string(t.bytes) + " bytes, expected " + dims(want) + " in " + std::to_string(payload) + " bytes";
        return false;
    }
    out.rows = want.back();
    out.row_bytes = payload / out.rows;
    const uint64_t align = (uint64_t) std::max(ds41_quant_split_align(t.type), 0);
    const bool cols = out.place == DsTpPlace::Cols;
    const uint64_t cut = cols ? want.front() : out.rows;
    const bool whole = align > 0 && cut % 2 == 0 &&
                       (cols ? (cut / 2) % align == 0 && (cut / 2) % 32 == 0 && out.row_bytes % 2 == 0
                             : out.place != DsTpPlace::Stripes || cut % (2 * kStripeRows) == 0);
    if (!whole) {
        err = "--gpu-mode tensor cannot halve " + name + " " + dims(t.shape) + " of ggml type " + std::to_string(t.type) +
              " on whole blocks";
        return false;
    }
    (cols ? out.shape.front() : out.shape.back()) /= 2;
    out.bytes = payload / 2;
    return true;
}

/// Everything a tensor-mode start holds on the two cards, given back in one place whatever step a failure left it at.
struct DsTpState {
    int device[kTpRanks] = {-1, -1};
    core::TpWorker worker;
    core::TpLaunchGate gate;
    bk::TpLink link = bk::TpLink::P2P;
    bk::TpSync sync[kLinks][kTpRanks];   ///< decode, side stream, drafter
    std::map<std::string, DevTensor> dev[kTpRanks];
    void* vhead_proxy[kTpRanks] = {};    ///< 2-bit striped BF16 verify-head shard proxy on each card
    void* vhead_ws[kTpRanks] = {};       ///< 256 KiB verify-head scratch on each card
    int vhead_type = 0;                  ///< kTypeBF16 when both cards' shard proxies are live, else 0
    uint64_t bytes = 0;                  ///< dense bytes on each card
    std::unique_ptr<DsTpExpertStore> experts;
    std::vector<ColSplit> cols;
    std::unique_ptr<uint8_t[]> stage;    ///< the ColSplit tensors as the file holds them, until they are on the cards
    uint64_t stage_bytes = 0;

    ~DsTpState() {
        experts.reset();   // before the worker its card-1 slots were made on, and the links
        for (auto& pair : sync) bk::tp_sync_free(pair);
        for (int r = 0; r < kTpRanks; ++r) {
            const core::OnDevice here(device[r]);
            if (vhead_proxy[r]) cudaFree(vhead_proxy[r]);
            if (vhead_ws[r]) cudaFree(vhead_ws[r]);
            for (auto& [name, t] : dev[r])
                if (t.ptr) cudaFree(t.ptr);
        }
        worker.stop();
    }

    /// Runs `fn` with rank `r`'s card current: rank 1's on its worker.
    template <class F>
    void on_rank(int r, F&& fn) {
        if (r == 0) {
            const core::OnDevice here(device[0]);
            fn();
        } else {
            worker.run(std::forward<F>(fn));
        }
    }

    bool free_bytes(int r, uint64_t& free_b) {
        size_t f = 0, total = 0;
        cudaError_t ce = cudaErrorUnknown;
        on_rank(r, [&] { ce = core::gpu_mem_info(&f, &total); });
        free_b = f;
        return ce == cudaSuccess;
    }

    /// `name`'s part on both cards, recorded as each is allocated.
    bool place(const std::string& name, int type, const DsTpShard& s, void* out[kTpRanks], std::string& err) {
        for (int r = 0; r < kTpRanks; ++r) {
            DevTensor d;
            d.type = type;
            d.bytes = s.bytes;
            d.device = device[r];
            d.shape = s.shape;
            on_rank(r, [&] {
                if (cudaMalloc(&d.ptr, s.bytes) != cudaSuccess) {
                    cudaGetLastError();
                    d.ptr = nullptr;
                }
            });
            if (!d.ptr) {
                err = "out of device memory loading " + name + " on GPU " + std::to_string(device[r]);
                return false;
            }
            out[r] = d.ptr;
            dev[r].emplace(name, std::move(d));
        }
        bytes += s.bytes;
        return true;
    }

    bool upload_cols(std::string& err);
};

/// The staged tensors' halves to the two cards, a tensor at a time through one pinned buffer a card.
bool DsTpState::upload_cols(std::string& err) {
    uint64_t half = 0;
    for (const ColSplit& c : cols) half = std::max(half, c.rows * (c.row_bytes / 2));
    if (half == 0) return true;
    const core::OnDevice here(device[0]);
    uint8_t* h[kTpRanks] = {};
    bool ok = true;
    for (uint8_t*& p : h)
        if (ok && cudaHostAlloc((void**) &p, half, cudaHostAllocPortable) != cudaSuccess) {
            p = nullptr;
            ok = false;
        }
    if (!ok) err = "cannot pin " + std::to_string((2 * half) >> 20) + " MiB to split the weights between the cards";
    for (size_t i = 0; ok && i < cols.size(); ++i) {
        const ColSplit& c = cols[i];
        const size_t hb = (size_t) (c.row_bytes / 2);
        const uint8_t* src = stage.get() + c.stage_off;
        for (uint64_t row = 0; row < c.rows; ++row, src += c.row_bytes) {
            std::memcpy(h[0] + row * hb, src, hb);
            std::memcpy(h[1] + row * hb, src + hb, hb);
        }
        cudaError_t ce[kTpRanks] = {cudaErrorUnknown, cudaErrorUnknown};
        const auto put = [&](int r) { ce[r] = cudaMemcpy(c.dst[r], h[r], (size_t) c.rows * hb, cudaMemcpyHostToDevice); };
        worker.run_pair([&] { put(0); }, [&] { put(1); });
        for (int r = 0; r < kTpRanks && ok; ++r)
            if (ce[r] != cudaSuccess) {
                err = "cannot copy " + c.name + " to GPU " + std::to_string(device[r]) + ": " + cudaGetErrorString(ce[r]);
                ok = false;
            }
    }
    for (uint8_t* p : h)
        if (p) cudaFreeHost(p);
    if (!ok) (void) cudaGetLastError();
    stage.reset();
    stage_bytes = 0;
    cols.clear();
    return ok;
}

core::TpWorker& DsModel::tp_worker() const { return tp_->worker; }
core::TpLaunchGate& DsModel::tp_gate() const { return tp_->gate; }
int DsModel::tp_device(int r) const { return tp_->device[r]; }
bk::TpSync& DsModel::tp_dec(int r) const { return tp_->sync[0][r]; }
bk::TpSync& DsModel::tp_lat(int r) const { return tp_->sync[1][r]; }
bk::TpSync& DsModel::tp_dspark(int r) const { return tp_->sync[2][r]; }
void* DsModel::tp_vhead_proxy(int r) const {
    return (tp_ && r >= 0 && r < kTpRanks) ? tp_->vhead_proxy[r] : nullptr;
}
void* DsModel::tp_vhead_ws(int r) const {
    return (tp_ && r >= 0 && r < kTpRanks) ? tp_->vhead_ws[r] : nullptr;
}
int DsModel::tp_vhead_type() const { return tp_ ? tp_->vhead_type : 0; }
DsTpExpertStore* DsModel::tp_experts() const { return tp_ ? tp_->experts.get() : nullptr; }

void DsModel::attach_tp_vhead(const size_t free_b[2]) {
    if (!tp_) return;
    const uint64_t need = tp_vhead_shard_bytes(pack_, tp_shard_);
    if (need == 0) return;
    const uint64_t caches = kv_floor_shape(0).plan.conv(context());
    for (int r = 0; r < kTpRanks; ++r) {
        const uint64_t held = kv_pool_[(size_t) r].pool.taken();
        const uint64_t keep = ((uint64_t) tiers_.vram_reserve_mib << 20) + (caches > held ? caches - held : 0);
        if (free_b[r] < keep + need) {
            basalt::log::warn("basalt deepseek41", "tp2 bf16_vhead shard proxy skipped: %llu MiB do not fit on GPU %d",
                              (unsigned long long) (need >> 20), tp_device(r));
            return;
        }
    }
    const int E = (int) pack_.geo.n_embd, half_v = (int) (pack_.geo.n_vocab / 2);
    const size_t pb = bk::bf16_vproxy_bytes(E, half_v), wsb = bk::bf16_vhead_scratch_bytes();
    bool ok[kTpRanks] = {false, false};
    auto build = [&](int r) {
        const DevTensor* hd = tp_global(r, "output.weight");
        if (!hd || !hd->ptr || hd->type != kTypeBF16) return;
        void *vp = nullptr, *ws = nullptr;
        if (cudaMalloc(&vp, pb) != cudaSuccess || cudaMalloc(&ws, wsb) != cudaSuccess ||
            cudaMemset(ws, 0, wsb) != cudaSuccess) {
            if (ws) cudaFree(ws);
            if (vp) cudaFree(vp);
            (void) cudaGetLastError();
            return;
        }
        bk::bf16_vproxy_pack(hd->ptr, E, half_v, vp, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(ws);
            cudaFree(vp);
            (void) cudaGetLastError();
            return;
        }
        tp_->vhead_proxy[r] = vp;
        tp_->vhead_ws[r] = ws;
        ok[r] = true;
    };
    tp_->worker.run_pair([&] { const core::OnDevice here(tp_->device[0]); build(0); }, [&] { build(1); });
    if (ok[0] && ok[1]) {
        tp_->vhead_type = kTypeBF16;
        basalt::log::info("basalt deepseek41", "tp2 bf16_vhead shard proxy: %.1f MiB on GPU %d + GPU %d",
                          (double) (pb + wsb) / (1024.0 * 1024.0), tp_->device[0], tp_->device[1]);
    } else {
        for (int r = 0; r < kTpRanks; ++r) {
            tp_->on_rank(r, [&] {
                if (tp_->vhead_proxy[r]) { cudaFree(tp_->vhead_proxy[r]); tp_->vhead_proxy[r] = nullptr; }
                if (tp_->vhead_ws[r]) { cudaFree(tp_->vhead_ws[r]); tp_->vhead_ws[r] = nullptr; }
            });
        }
        tp_->vhead_type = 0;
        basalt::log::warn("basalt deepseek41", "tp2 bf16_vhead shard proxy allocation failed; using exact mmvq");
    }
}

const DevTensor* DsModel::tp_global(int rank, const char* name) const {
    if (!tp_ || rank < 0 || rank >= kTpRanks) return nullptr;
    const auto it = tp_->dev[rank].find(name);
    return it == tp_->dev[rank].end() ? nullptr : &it->second;
}

const DevTensor* DsModel::tp_tensor(int rank, int layer, const char* suffix) const {
    return tp_global(rank, ("blk." + std::to_string(layer) + "." + suffix).c_str());
}

void DsModel::free_tp2() {
    tp_.reset();
    tp_shard_ = {};
    tp_bf16_gates_.clear();
}

bool DsModel::load_tp2(core::LoadPlan& plan, bool ple_ram, std::string& err) {
    free_tp2();
    bool ok = false;
    try {
        ok = load_tp2_parts(plan, ple_ram, err);
    } catch (const std::exception& e) {
        err = std::string("--gpu-mode tensor: ") + e.what();
    }
    if (!ok) free_tp2();
    return ok;
}

bool DsModel::load_tp2_parts(core::LoadPlan& plan, bool ple_ram, std::string& err) {
    if (err = tp_refusal(tiers_); !err.empty()) return false;
    if (!tp_shard_info(pack_, tiers_.draft, tp_shard_, err)) return false;
    tp_ = std::make_shared<DsTpState>();
    DsTpState& s = *tp_;
    s.device[0] = device_;
    s.device[1] = tiers_.gpus.cards[1].device;
    if (s.device[0] == s.device[1]) {
        err = "--gpu-mode tensor needs two distinct CUDA devices";
        return false;
    }
    const core::OnDevice here(device_);
    // the second card's thread first: its CUDA context is then part of what every later reading of that card's free memory
    // shows as taken
    if (!s.worker.start_thread(s.device[1], err)) return false;
    if (!bk::tp_link_choose(s.device[0], s.device[1], "", s.link, err)) return false;
    // a pair each: windows on different streams never share an epoch counter
    constexpr int kElems[kLinks] = {kTpDecMaxElems, kTpLatMaxElems, kTpDsparkMaxElems};
    for (int i = 0; i < kLinks; ++i)
        if (!bk::tp_sync_alloc(s.sync[i], s.device[0], s.device[1], kElems[i], 0, s.link, err)) return false;

    tp_bf16_gates_ = tp_bf16_gates(pack_);
    const int file = plan.file_fd(embd_fd_);
    const auto read = [&](uint64_t off, uint64_t bytes, void* dst, int r, core::Conv conv = core::Conv::Copy) {
        core::LoadItem it;
        it.file = file;
        it.off = off;
        it.bytes = bytes;
        it.dev = dst;
        it.device = s.device[r];
        it.conv = conv;
        plan.add(it);
    };
    for (const auto& [name, t] : pack_.tensors) {
        DsTpShard sh;
        if (!tp_shard_of(name, t, pack_.geo, tp_shard_, sh, err)) return false;
        if (sh.place == DsTpPlace::File) continue;
        // a gate the router reads as BF16 (tp_bf16_gates), else as F32, as load() widens it: tensor_dev_bytes says when
        const bool bf16 = tp_bf16_gates_.count(name) > 0, narrow = bf16 && t.type == kTypeF32;
        if (bf16) sh.bytes = narrow ? t.bytes / 2 : t.bytes;
        const bool widen = !bf16 && sh.place == DsTpPlace::Both && t.type == kTypeBF16 && sh.bytes == 2 * t.bytes;
        void* dst[kTpRanks] = {};
        if (!s.place(name, bf16 ? kTypeBF16 : widen ? kTypeF32 : t.type, sh, dst, err)) return false;
        switch (sh.place) {
        case DsTpPlace::File: break;
        case DsTpPlace::Both: {   // one read of the file, then a copy from the first card
            read(t.offset, t.bytes, dst[0], 0, narrow ? core::Conv::Bf16High : widen ? core::Conv::Bf16ToF32 : core::Conv::Copy);
            core::LoadItem it;
            it.from = static_cast<const uint8_t*>(dst[0]);
            it.from_device = s.device[0];
            it.bytes = sh.bytes;
            it.dev = dst[1];
            it.device = s.device[1];
            it.count = 0;
            plan.add(it);
            break;
        }
        case DsTpPlace::Rows:
            for (int r = 0; r < kTpRanks; ++r) read(t.offset + (uint64_t) r * sh.bytes, sh.bytes, dst[r], r);
            break;
        case DsTpPlace::Stripes: {
            const uint64_t stripe = kStripeRows * sh.row_bytes;
            for (uint64_t at = 0; at < sh.bytes; at += stripe)
                for (int r = 0; r < kTpRanks; ++r)
                    read(t.offset + 2 * at + (uint64_t) r * stripe, stripe, static_cast<uint8_t*>(dst[r]) + at, r);
            break;
        }
        case DsTpPlace::Cols:
            s.cols.push_back({name, t.offset, sh.rows, sh.row_bytes, s.stage_bytes, {dst[0], dst[1]}});
            s.stage_bytes += t.bytes;
            break;
        }
    }
    if (!s.cols.empty()) {
        s.stage.reset(new (std::nothrow) uint8_t[(size_t) s.stage_bytes]);
        if (!s.stage) {
            err = "out of memory for " + std::to_string(s.stage_bytes >> 20) + " MiB of weights to split between the cards";
            return false;
        }
        plan.planned_ram_bytes += s.stage_bytes;
        for (const ColSplit& c : s.cols) {
            core::LoadItem it;
            it.file = file;
            it.off = c.file_off;
            it.bytes = c.rows * c.row_bytes;
            it.host = s.stage.get() + c.stage_off;
            it.part = "split weights";
            plan.add(it);
        }
        plan.after_reads([this](std::string& e) { return !tp_ || tp_->upload_cols(e); });
    }

    // the whole context's caches stand on both cards: resolve_context asks the main card, this the second
    uint64_t free1 = 0;
    if (!s.free_bytes(1, free1)) {
        err = "cannot query the free memory of GPU " + std::to_string(s.device[1]);
        return false;
    }
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    if (const ctxp::Plan p = ctxp::plan_context(tiers_.max_context, g.context_length, free1, ratios, cache_format_); !p.error.empty()) {
        err = "GPU " + std::to_string(s.device[1]) + ": " + p.error;
        return false;
    }

    if (pack_.engram.present) {   // as load() opens it: the host reads the rows for both cards
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        if (ple_ram) {
            if (!engram_ram_.open(e.path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else if (!engram_->open(e.path, e.file_offset, e.rows, 256, 1 << 20, err, e.row_bytes)) {
            return false;
        }
    }
    s.experts = std::make_unique<DsTpExpertStore>();
    basalt::log::info("basalt deepseek41",
                      "gpu-mode tensor (GPU %d + GPU %d, link %s): %zu dense tensors, %.2f GiB on each card; shared experts %s, "
                      "output head %s, %zu router gates BF16",
                      s.device[0], s.device[1], bk::tp_link_name(s.link), s.dev[0].size(),
                      (double) s.bytes / (1024.0 * 1024.0 * 1024.0), tp_shard_.split_shexp ? "split" : "whole on both",
                      tp_shard_.striped_head ? "split" : "whole on both", tp_bf16_gates_.size());
    return true;
}

bool DsModel::open_tp2_experts(core::LoadPlan& reads, std::string& err) {
    if (!tp_ || !tp_->experts) {
        err = "deepseek41: the tensor-mode store opens after load_tp2";
        return false;
    }
    DsTpState& s = *tp_;
    const core::OnDevice here(device_);
    const Geometry& g = pack_.geo;
    // the prompt path's host buffers before the RAM is sized, as the one-card tier's start opens them
    if (!prompt_host_.open(*this, 0, sessions(), false, err)) return false;
    uint64_t free_b[kTpRanks] = {};
    for (int r = 0; r < kTpRanks; ++r)
        if (!s.free_bytes(r, free_b[r])) {
            err = "deepseek41: cannot query the free memory of GPU " + std::to_string(s.device[r]);
            return false;
        }
    const uint64_t keep = ((uint64_t) tiers_.vram_reserve_mib << 20) +
                          prefillp::chunk_bytes(prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
    kv_pool_[1].pool.set_budget(free_b[1] > keep ? free_b[1] - keep : 0);
    const core::KvFloorShape kv = kv_floor_shape(0);   // both cards hold every layer's caches
    if (err = ctxp::pool_refusal(kv_pool_[1].pool.budget(), kv.plan.conv(1), s.device[1]); !err.empty()) return false;

    DsTpExpertConfig c;
    c.dev0 = s.device[0];
    c.dev1 = s.device[1];
    c.n_layers = g.n_layers;
    c.n_expert = g.n_expert;
    c.top_k = g.n_used;
    c.n_embd = g.n_embd;
    c.n_ff_exp = g.n_ff_exp;
    c.fd = experts_fd_;
    c.path = path_;
    c.experts_range = pack_.experts_range;
    c.layers = pack_.experts;
    c.clamp_exp = g.clamp_exp;
    c.resident_budget = tiers_.resident_budget;
    c.expert_profile = tiers_.expert_profile;
    c.pool_workers = tiers_.pool_workers;
    c.pool_affinity = tiers_.pool_affinity;
    c.pool_affinity_given = tiers_.pool_affinity_given;
    c.vram_reserve_mib = tiers_.vram_reserve_mib;
    c.expert_cache = tiers_.expert_cache;
    c.diag_tier_vram = tiers_.diag_tier_vram;
    c.diag_tier_frozen = tiers_.diag_tier_frozen;
    // what is still to come on each card: the rest of a whole context's caches, the indexer workspace a session has not made
    // yet, and the kernels loaded at their first launch
    const uint64_t mod_room = tier_reserve(0).modules, modules = ds_tp_detail::module_reserve_bytes(mod_room);
    const uint64_t caches = kv.plan.conv(context());
    if (std::getenv("BASALT_TP2_MOD_RESERVE_MIB"))
        log::info("basalt deepseek41", "tensor-mode experts: module reserve %llu MiB a card from BASALT_TP2_MOD_RESERVE_MIB (default %llu MiB)",
                  (unsigned long long) (modules >> 20), (unsigned long long) (mod_room >> 20));
    const uint64_t shard_vh = tp_vhead_shard_bytes(pack_, tp_shard_);
    uint64_t need[kTpRanks] = {};
    for (int r = 0; r < kTpRanks; ++r) {
        const uint64_t held = kv_pool_[(size_t) r].pool.taken();
        need[r] = modules + shard_vh + (caches > held ? caches - held : 0) +
                  (decode_iws_[(size_t) r] ? 0 : ctxp::workspace_bytes(context()));
    }
    // the drafter's own full-head verify-head proxy (0 when DSpark shares the striped shard proxies)
    need[tiers_.drafter_device == s.device[1] ? 1 : 0] += tp_dspark_vhead_bytes(pack_, tp_shard_);
    c.need_r0 = need[0];
    c.need_r1 = need[1];

    uint64_t ram = 0;
    for (const ExpertLayer& e : pack_.experts) ram += core::ram_padded(e.total_bytes(g.n_expert));
    if (!ds41_tp_ram_fits(ram, tiers_.resident_budget, platform::pinnable_memory(), reads.planned_ram_bytes, platform::ram_reserve(), err)) {
        err = "deepseek41: " + err;
        return false;
    }
    if (!s.experts->open(c, s.worker, reads, err)) return false;
    warm_token_table();   // no expert stays in the file, so the file cache is the embedding's
    return true;
}

}  // namespace basalt::models::deepseek41
