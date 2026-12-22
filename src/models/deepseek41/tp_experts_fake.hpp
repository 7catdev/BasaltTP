// src/models/deepseek41/tp_experts_fake.hpp - a CUDA runtime and the `core` calls of the TP=2 expert store made of host
// memory, and a small store over them (Rig), for the store's CPU tests. It includes the store: a test program is one source file.
//
// The made-up cards check what a real one would not report: every copy must land in mapped memory of the card its stream
// is on, and the second card's calls must come from the worker's thread.
#pragma once

#include "models/deepseek41/tp_experts.cpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace {

int g_bad = 0;
#define CHECK(c) \
    do { \
        if (!(c)) ++g_bad, std::printf("FAIL line %d: %s\n", __LINE__, #c); \
    } while (0)

constexpr uint64_t kMiB = 1ull << 20, kGran = 2 * kMiB;

// ---- the made-up cards
struct Range { uint8_t* base; uint64_t bytes; int dev; std::map<uint64_t, uint64_t> mapped; };
struct DevAlloc { size_t bytes; int dev; };
struct Op { char kind; cudaStream_t st; cudaEvent_t ev; const void* dst = nullptr; };   // r: record, w: wait, c: copy to a card, d: copy to RAM, s: synchronize
struct Fake {
    uint64_t free[2] = {0, 0};
    std::vector<Range> ranges;
    std::map<void*, DevAlloc> dev_allocs;
    std::vector<Op> ops;
    int streams = 0, events = 0, ram_spans = 0, pins = 0;
    uint64_t ram_bytes = 0;   // all the store's RAM allocations
    int copies_left = -1, outs_left = -1, unmaps_left = -1, maps_left = -1, mallocs_left = -1;
    bool events_ready = true;
    std::vector<cudaEvent_t> pending, broken;   // events that report not ready, or an error
    bool closing = false;   // the store's destructor frees both cards from the caller's thread
    std::thread::id main = std::this_thread::get_id();
} g;
std::recursive_mutex g_mu;   // both ranks call at once
thread_local int t_dev = 0;

int stream_dev(cudaStream_t s) { return (int) ((uintptr_t) s >> 16) - 1; }
cudaStream_t caller_stream(int dev) { return (cudaStream_t) (uintptr_t) (((dev + 1) << 16) | 0xffff); }
bool spend(int& left) { return left >= 0 && left-- == 0; }   // true: this call fails
void check_thread() { CHECK(g.closing || (t_dev == 1) == (std::this_thread::get_id() != g.main)); }
Range* range_of(const uint8_t* p) {
    for (Range& r : g.ranges)
        if (p >= r.base && p < r.base + r.bytes) return &r;
    return nullptr;
}
bool is_mapped(const uint8_t* p, uint64_t n, int dev) {
    const Range* r = range_of(p);
    if (!r || r->dev != dev) return false;
    uint64_t at = (uint64_t) (p - r->base);
    const uint64_t end = at + n;
    while (at < end) {
        auto it = r->mapped.upper_bound(at);
        if (it == r->mapped.begin()) return false;
        --it;
        if (at >= it->first + it->second) return false;
        at = it->first + it->second;
    }
    return true;
}
bool is_dev_alloc(const uint8_t* p, uint64_t n, int dev) {
    for (const auto& [ptr, a] : g.dev_allocs) {
        const auto* b = (const uint8_t*) ptr;
        if (a.dev == dev && p >= b && p + n <= b + a.bytes) return true;
    }
    return false;
}
cudaError_t copy(void* d, const void* s, size_t n, cudaStream_t st) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(st) == t_dev);
    if (spend(g.copies_left)) return cudaErrorInvalidValue;
    CHECK(is_mapped((const uint8_t*) d, n, t_dev) || is_dev_alloc((const uint8_t*) d, n, t_dev));
    std::memcpy(d, s, n);
    g.ops.push_back({'c', st, nullptr, d});
    return cudaSuccess;
}
cudaError_t copy_out(void* d, const void* s, size_t n, cudaStream_t st) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(st) == t_dev);
    if (spend(g.outs_left)) return cudaErrorInvalidValue;
    CHECK(is_mapped((const uint8_t*) s, n, t_dev) && !range_of((const uint8_t*) d));
    std::memcpy(d, s, n);
    g.ops.push_back({'d', st, nullptr, d});
    return cudaSuccess;
}

}  // namespace

extern "C" {
cudaError_t CUDARTAPI cudaSetDevice(int d) { return t_dev = d, cudaSuccess; }
cudaError_t CUDARTAPI cudaGetDevice(int* d) { return *d = t_dev, cudaSuccess; }
cudaError_t CUDARTAPI cudaGetDeviceCount(int* n) { return *n = 2, cudaSuccess; }
cudaError_t CUDARTAPI cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { return *v = 0, cudaSuccess; }
cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char*, int, int) { return cudaErrorInvalidValue; }
cudaError_t CUDARTAPI cudaGetLastError() { return cudaSuccess; }
const char* CUDARTAPI cudaGetErrorString(cudaError_t) { return "made-up error"; }
cudaError_t CUDARTAPI cudaMemGetInfo(size_t* f, size_t* t) {
    const std::lock_guard lk(g_mu);
    check_thread();
    return *f = (size_t) g.free[t_dev], *t = (size_t) 1 << 40, cudaSuccess;
}
cudaError_t CUDARTAPI cudaDeviceSynchronize() {
    const std::lock_guard lk(g_mu);
    check_thread();
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) {
    const std::lock_guard lk(g_mu);
    check_thread();
    return *s = (cudaStream_t) (uintptr_t) (((t_dev + 1) << 16) | ++g.streams), cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t) { return --g.streams, cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t s) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(s) == t_dev);
    g.ops.push_back({'s', s, nullptr});
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(s) == t_dev);
    g.ops.push_back({'w', s, e});
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
    const std::lock_guard lk(g_mu);
    static uintptr_t next = 0;
    return ++g.events, *e = (cudaEvent_t) ++next, cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t) { return --g.events, cudaSuccess; }
cudaError_t CUDARTAPI cudaMalloc(void** p, size_t n) {
    const std::lock_guard lk(g_mu);
    check_thread();
    if (spend(g.mallocs_left) || g.free[t_dev] < n) return cudaErrorMemoryAllocation;
    *p = std::malloc(n ? n : 1);
    if (!*p) return cudaErrorMemoryAllocation;
    g.free[t_dev] -= n;
    g.dev_allocs[*p] = {n, t_dev};
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaFree(void* p) {
    if (!p) return cudaSuccess;
    const std::lock_guard lk(g_mu);
    const auto it = g.dev_allocs.find(p);
    CHECK(it != g.dev_allocs.end());
    if (it != g.dev_allocs.end()) {
        g.free[it->second.dev] += it->second.bytes;
        g.dev_allocs.erase(it);
    }
    std::free(p);
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t s) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(s) == t_dev);
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t e) {
    const std::lock_guard lk(g_mu);
    if (std::find(g.broken.begin(), g.broken.end(), e) != g.broken.end()) return cudaErrorUnknown;
    if (std::find(g.pending.begin(), g.pending.end(), e) != g.pending.end()) return cudaErrorNotReady;
    return g.events_ready ? cudaSuccess : cudaErrorNotReady;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    const std::lock_guard lk(g_mu);
    check_thread();
    CHECK(stream_dev(s) == t_dev);
    g.ops.push_back({'r', s, e});
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    return kind == cudaMemcpyDeviceToHost ? copy_out(d, s, n, st) : copy(d, s, n, st);
}
#if CUDART_VERSION >= 13000
// refused: the store falls back to one copy a call
cudaError_t CUDARTAPI cudaMemcpyBatchAsync(void* const*, const void* const*, const size_t*, size_t, cudaMemcpyAttributes*, size_t*,
                                          size_t, cudaStream_t) {
    return cudaErrorNotSupported;
}
#endif
}

// ---- the `core` calls
namespace basalt::core {
namespace vmm {
bool supported() { return true; }
uint64_t granularity() { return kGran; }
uint8_t* reserve(uint64_t bytes, uint64_t) {
    const std::lock_guard lk(g_mu);
    check_thread();
    uint8_t* p = (uint8_t*) std::malloc((size_t) bytes);
    if (p) g.ranges.push_back({p, bytes, t_dev, {}});
    return p;
}
bool release_range(uint8_t* p, uint64_t bytes) {
    for (size_t i = 0; i < g.ranges.size(); ++i)
        if (g.ranges[i].base == p) {
            CHECK(g.ranges[i].mapped.empty() && g.ranges[i].bytes == bytes);
            g.ranges.erase(g.ranges.begin() + (ptrdiff_t) i);
            std::free(p);
            return true;
        }
    return false;
}
unsigned long long map(uint8_t* p, uint64_t bytes, bool* oom) {
    const std::lock_guard lk(g_mu);
    check_thread();
    if (oom) *oom = false;
    if (spend(g.maps_left) || g.free[t_dev] < bytes) return *oom = true, 0ull;
    Range* r = range_of(p);
    CHECK(r && r->dev == t_dev && !is_mapped(p, 1, t_dev));
    g.free[t_dev] -= bytes;
    r->mapped[(uint64_t) (p - r->base)] = bytes;
    std::memset(p, 0xEE, (size_t) bytes);   // what a new segment holds is nobody's expert
    return 1;
}
bool unmap(uint8_t* p, uint64_t bytes, unsigned long long) {
    const std::lock_guard lk(g_mu);
    check_thread();
    if (spend(g.unmaps_left)) return false;
    Range* r = range_of(p);
    CHECK(r && r->mapped.erase((uint64_t) (p - r->base)) == 1);
    g.free[r->dev] += bytes;
    return true;
}
}  // namespace vmm

RamAllocation::~RamAllocation() { reset(); }
RamAllocation::RamAllocation(RamAllocation&& o) noexcept : data_(std::exchange(o.data_, nullptr)), bytes_(o.bytes_) {}
void RamAllocation::reset() {
    if (data_) std::free(data_), --g.ram_spans;
    data_ = nullptr;
}
bool RamAllocation::allocate(uint64_t bytes, bool, bool, bool) {
    data_ = (uint8_t*) std::malloc((size_t) bytes);
    bytes_ = bytes;
    g.ram_bytes += ram_padded(bytes);
    return ++g.ram_spans, data_ != nullptr;
}
uint64_t ram_padded(uint64_t n) { return (n + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB); }
bool pin_reaches_cma(uint64_t) { return false; }
std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& spans, bool) {
    std::vector<RamPin> p(spans.size());
    for (size_t i = 0; i < p.size(); ++i) p[i].registered_bytes = spans[i].bytes(), ++g.pins;
    return p;
}
void unpin_ram(void*, const RamPin&) { --g.pins; }

int LoadPlan::file_fd(int fd) { return files_.push_back({"", fd}), (int) files_.size() - 1; }
int LoadPlan::file(const std::string& path) { return files_.push_back({path, -1}), (int) files_.size() - 1; }
void LoadPlan::add(LoadItem it) { items_.push_back(it); }

// the profile the test names ranks every layer's experts from the last to the first
bool read_expert_profile(const FileRange&, int64_t nl, int64_t ne, std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t&,
                         std::string&) {
    for (int32_t e = (int32_t) ne; e-- > 0;)
        for (int32_t l = 0; l < nl; ++l) ranked.emplace_back(l, e);
    return true;
}
}  // namespace basalt::core

namespace ds = basalt::models::deepseek41;
namespace core = basalt::core;
namespace cpu = basalt::kernels::cpu;
using namespace ds::ds_tp_detail;
using ds::kDsOwnerCpu;

namespace {
constexpr int NL = 6, NE = 128, K = 6, W = 1024, FF = 1024;
constexpr float kClamp = 0.5f;
}  // namespace

// the pack's meta: only the geometry the store reads
bool ds::open_pack(const std::string& path, Pack& p, std::string& err) {
    if (path != "pack") return err = "no such pack", false;
    p.geo.n_layers = NL, p.geo.n_expert = NE;
    p.geo.clamp_exp.assign((size_t) NL, kClamp);
    return true;
}

namespace {

uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
struct Rng {
    uint64_t s;
    uint64_t operator()() { return mix(s += 0x9e3779b97f4a7c15ull); }
    int below(int n) { return (int) ((*this)() % (uint64_t) n); }
};

// ---- the store

std::vector<ds::ExpertLayer> make_layers(uint64_t& section) {
    std::vector<ds::ExpertLayer> out;
    section = 0;
    for (int l = 0; l < NL; ++l) {
        ds::ExpertLayer el;
        el.offset = section;
        auto bytes = [&](int gu, int d) {
            cpu::NativeFmt f;
            std::string err;
            CHECK(cpu::native_fmt(gu, d, W, FF, f, err));
            return (uint64_t) f.bytes;
        };
        if (l == 0) {
            el.gu_type = 164, el.d_type = 166;
            el.blob_bytes = bytes(164, 166);
        } else {
            uint64_t at = 0;
            for (int e = 0; e < NE; ++e) {
                int gu = 163 + e % 4, d = 163 + (e / 4) % 4;   // EXL3 mul1 at 1.5 to 3 bits
                if (l == 4) gu = 192 + 2 * (e % 6), d = 200;   // STQ PAIR1
                if (l == 5 && e % 8 == 3) gu = d = 8;           // Q8_0 beside EXL3: another activation format
                el.expert_gu_type.push_back(gu), el.expert_d_type.push_back(d);
                el.expert_off.push_back(at), el.expert_bytes.push_back(bytes(gu, d));
                at += el.expert_bytes.back();
                el.blob_bytes = std::max(el.blob_bytes, el.expert_bytes.back());
            }
        }
        section += el.total_bytes(NE);
        out.push_back(el);
    }
    return out;
}

// one expert's bytes: random codewords and unit vectors, or random Q8_0 blocks
void make_blob(const ds::ExpertLayer& el, int l, int e, std::vector<uint8_t>& b) {
    Rng rnd{(uint64_t) (l * NE + e) * 1000003ull};
    b.resize((size_t) el.blob_size(e));
    for (size_t i = 0; i + 8 <= b.size(); i += 8) {
        const uint64_t v = rnd();
        std::memcpy(b.data() + i, &v, 8);
    }
    const uint16_t one = 0x3C00, small = 0x1800;
    if (el.gu_type_of(e) == 8)
        for (size_t i = 0; i < b.size(); i += 34) std::memcpy(b.data() + i, &small, 2);
    else
        for (size_t i = b.size() - cpu::exl3_vec_bytes(W, FF); i < b.size(); i += 2) std::memcpy(b.data() + i, &one, 2);
}

struct Rig {
    core::TpWorker worker;
    ds::DsTpExpertConfig cfg;
    std::unique_ptr<ds::DsTpExpertStore> s;
    std::string err;
    cudaStream_t st[2] = {caller_stream(0), caller_stream(1)};

    explicit Rig(int seg0 = 2, int seg1 = 1, bool bus = false, int bus_mib = 48) {
        g = Fake{};
        setenv("BASALT_TP2_BUS", bus ? "1" : "0", 1);
        setenv("BASALT_TP2_BUS_CAP", "0.35", 1);
        setenv("BASALT_TP2_BUS_MIB", std::to_string(bus_mib).c_str(), 1);
        CHECK(worker.start_thread(1, err));
        uint64_t section = 0;
        cfg.n_layers = NL, cfg.n_expert = NE, cfg.top_k = K, cfg.n_embd = W, cfg.n_ff_exp = FF;
        cfg.layers = make_layers(section);
        cfg.path = "pack";
        cfg.fd = 7;
        cfg.experts_range = core::FileRange("pack", 4096, section);
        cfg.pool_workers = 3;
        cfg.vram_reserve_mib = 64;
        cfg.need_r0 = 32 * kMiB, cfg.need_r1 = 16 * kMiB;
        const uint64_t b = bus ? (uint64_t) (2 * bus_mib) : 0;
        g.free[0] = (uint64_t) (seg0 * 128 + 64 + 32 + 8 + b) * kMiB;
        g.free[1] = (uint64_t) (seg1 * 128 + 64 + 16 + 8 + b) * kMiB;
        s = std::make_unique<ds::DsTpExpertStore>();
    }
    ~Rig() {
        g.closing = true;
        s.reset();
        CHECK(g.ranges.empty() && g.dev_allocs.empty() && g.streams == 0 && g.events == 0 && g.ram_spans == 0 && g.pins == 0);
    }
    void settle() { s->sync_async_ops(worker); }
    bool open(core::LoadPlan& plan) { return s->open(cfg, worker, plan, err); }
    // open, the reads of the plan, attach
    bool start() {
        core::LoadPlan plan;
        if (!open(plan)) return false;
        if (cfg.resident_budget == 0) CHECK(plan.items().size() == (size_t) NL && s->sole_count() == 0);
        // the items in the pack's order, each one or more whole experts, every expert read once
        std::vector<uint8_t> b;
        size_t i = 0, solo = 0;
        for (int l = 0; l < NL; ++l) {
            const ds::ExpertLayer& el = cfg.layers[(size_t) l];
            if (cfg.resident_budget == 0) CHECK(plan.items()[i].off == 4096 + el.offset && plan.items()[i].bytes == el.total_bytes(NE));
            for (int e = 0; e < NE; ++e) {
                const uint64_t off = 4096 + el.blob_offset(e), n = el.blob_size(e);
                CHECK(i < plan.items().size());
                if (i >= plan.items().size()) return false;
                const core::LoadItem& it = plan.items()[i];
                CHECK(off >= it.off && off + n <= it.off + it.bytes && (it.host != nullptr) != (it.dev != nullptr));
                if (it.dev) CHECK(it.off == off && it.bytes == n && is_mapped((const uint8_t*) it.dev, n + kReadPast, it.device));
                solo += it.dev != nullptr;
                make_blob(el, l, e, b);
                std::memcpy((it.dev ? (uint8_t*) it.dev : it.host) + (off - it.off), b.data(), b.size());
                if (off + n == it.off + it.bytes) ++i;
            }
        }
        CHECK(i == plan.items().size() && solo == (size_t) s->sole_count());
        g.free[0] -= cfg.need_r0, g.free[1] -= cfg.need_r1;   // the session's own allocations
        return s->attach(worker, err);
    }
    int64_t total() const { return s->resident_count(0) + s->resident_count(1); }
    std::vector<std::pair<int, const uint8_t*>> placement() const {
        std::vector<std::pair<int, const uint8_t*>> p;
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e) {
                const int o = s->owner(l, e);
                p.emplace_back(o, o == kDsOwnerCpu ? nullptr : s->resident_dev(o, l, e));
            }
        return p;
    }
    // one owner for each expert, every lookup agreeing with it, no two spans of a card sharing bytes, each card's copy equal
    // to the RAM's, and an expert without a RAM copy on a card
    void check(bool contents = true) {
        std::vector<std::pair<const uint8_t*, const uint8_t*>> at[2];
        int64_t n[2] = {0, 0};
        ds::DsTpExpertStore::LayerLookup lk[2];
        for (int l = 0; l < NL; ++l) {
            for (int r = 0; r < 2; ++r) s->snapshot_layer(r, l, lk[r]);
            for (int e = 0; e < NE; ++e) {
                const int o = s->owner(l, e);
                const uint64_t bytes = cfg.layers[(size_t) l].blob_size(e);
                CHECK(o == 0 || o == 1 || o == kDsOwnerCpu);
                for (int r = 0; r < 2; ++r) {
                    const uint8_t* p = s->resident_dev(r, l, e);
                    CHECK((p != nullptr) == (o == r));
                    CHECK(lk[r].dev_ptr[(size_t) e] == p && lk[r].is_local[(size_t) e] == (o == r) &&
                          lk[r].is_cpu[(size_t) e] == (o == kDsOwnerCpu));
                    if (!p) continue;
                    ++n[r];
                    CHECK(is_mapped(p, bytes + kReadPast, r));
                    at[r].push_back({p, p + align256(bytes)});
                    if (contents && s->host_blob(l, e)) CHECK(std::memcmp(p, s->host_blob(l, e), (size_t) bytes) == 0);
                }
                CHECK(s->host_blob(l, e) || o != kDsOwnerCpu);
            }
        }
        for (int r = 0; r < 2; ++r) {
            CHECK(n[r] == s->resident_count(r));
            std::sort(at[r].begin(), at[r].end());
            for (size_t i = 1; i < at[r].size(); ++i) CHECK(at[r][i - 1].second <= at[r][i].first);
        }
    }
    int find(int l, int owner, int skip = 0) const {
        for (int e = 0; e < NE; ++e)
            if (s->owner(l, e) == owner && skip-- == 0) return e;
        return -1;
    }
    int promote() { return s->promote_pending(st[0], st[1], worker); }
};

}  // namespace
