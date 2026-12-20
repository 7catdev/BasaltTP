// One authoritative placement owner[l*NE+e] in {0(R0), 1(R1), 2(CPU)} generates all tables (moe_plan, ring, masks,
// doorbell snapshot). Dev1 CUDA calls run on TpWorker; dev0's on caller.
#include "models/mistral5/tp_experts.hpp"

#include "models/mistral5/tp_experts_sparse.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The promotion policy of the single-card tier (model.cpp's ExpertTierSpec), per (layer, expert) on both cards.
constexpr int kAdmitUses = 2;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kDefaultPromoteCap = 1024;   // uncapped default (override via BASALT_M5_TP_PROMOTE_CAP for A/B)
constexpr int64_t kSegBytes = 128ll << 20;   // the caches' segments: what a prompt borrows at a time
constexpr uint8_t kCpu = 2;
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};

struct Copy { int32_t slot; int layer; const uint8_t* blob; uint64_t bytes; };   // a promotion's H2D copy

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    if (err.empty()) err = std::string("mistral5 TP=2 experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}
bool refuse(std::string& err, const std::string& why) { err = "mistral5 TP=2 experts: " + why; return false; }
cudaError_t record(cudaEvent_t ev, cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cs);
    return cudaEventRecordWithFlags(ev, st, cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
}
// Asymmetric 9/16 (56.25%) hotness skew toward GPU 1: GPU 0 also serves CPU doorbell, logits gather, sampling, and
// host sync (+210-237 us/cycle measured on symmetric 50/50). Set BASALT_M5_TP_SYM_SNAKE=1 for symmetric A/B.
int snake(int rr) {
    static const bool sym = [] { const char* e = std::getenv("BASALT_M5_TP_SYM_SNAKE"); return e && e[0] == '1'; }();
    if (sym) return (rr % 4 == 0 || rr % 4 == 3) ? 1 : 0;
    static constexpr uint16_t kMask = 0x55ADu;   // 9 bits set -> GPU 1 at {0,2,3,5,7,8,10,12,14}, GPU 0 at {1,4,6,9,11,13,15}
    return (kMask >> (rr & 15)) & 1;
}
}  // namespace

struct TpExpertStore::Impl {
    Config cfg;
    int NL = 0, NM = 0, NE = 0, k = 0, width = 0, rows_cap = 0, pairs = 0;
    bool mtp = false;
    int dev[2] = {0, 1};
    std::vector<int32_t> rank;          // [l * NE + r] -> the expert of hotness rank r (empty: natural order)
    std::vector<cpu::NativeFmt> fmt;    // [l]
    // the RAM tier: every expert, one span a layer
    std::vector<core::RamAllocation> ram;
    std::vector<core::RamPin> pins;
    std::vector<uint8_t> pinned;        // [l] the span is page-locked (async copies from it)
    uint64_t ram_total = 0;
    // the cards' caches: each layer's slots by depth (hottest first), each slot's layer and expert (-1: empty)
    core::ExpertCache cache[2];
    int64_t total_slots[2] = {0, 0}, main_slots[2] = {0, 0};
    std::vector<std::vector<int32_t>> lslots[2];
    std::vector<int32_t> slot_layer[2], slot_exp[2];
    // the placement and the policy's counts
    std::vector<uint8_t> owner, on_gpu;   // on_gpu: the tables' snapshot (the doorbell's view), written by place() only
    std::vector<int32_t> slot;
    std::vector<uint16_t> looks, uses;
    std::vector<uint64_t> stamp;
    uint64_t tick = 0, token = 0, floor_bytes = 0, gen = 0, dirty_mask = ~0ull;
    bool shrunk[2] = {false, false}, inflight[2] = {false, false}, wait_copy[2] = {false, false};
    std::vector<std::pair<int, int>> evicted[2];   // (layer, expert) a lend took off each card
    std::vector<Copy> pending[2];
    // device tables (each rank's on its card; the ring table on dev0) and their pinned staging
    unsigned long long *d_tab[2] = {}, *h_tab[2] = {}, *d_ring = nullptr, *h_ring = nullptr;
    uint8_t *d_mask[2] = {}, *h_mask[2] = {};
    cudaEvent_t up_ev[2] = {};          // the last upload has read the staging
    cudaEvent_t copy_done_ev[2] = {};   // recorded on copy_st[r] after promotion H2D copies
    cudaEvent_t win_ev = nullptr;       // end of the last window on dev0 (doorbell rings done before mutating on_gpu)
    bool win_armed = false;
    // the windows' choices: device [NL][pairs] on dev0, two pinned host buffers (one being written, one to learn)
    int32_t* d_log = nullptr;
    int32_t* h_log[2] = {};
    int log_rows[2] = {0, 0}, log_last = -1;
    bool log_closed[2] = {false, false};
    uint64_t log_seq[2] = {0, 0}, log_next = 0;
    std::vector<uint8_t> kept[2], log_on[2];   // log_on: the snapshot the logged window ran with (its hits and misses)
    cudaEvent_t log_ev[2] = {};
    std::vector<cudaEvent_t> done_ev[2];
    cudaStream_t copy_st[2] = {};
    // the doorbell (rank 0): mapped bell, inputs [rows_cap][width], choices [pairs], the host's rows [pairs][width]
    MoeBell *bell = nullptr, *bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float *x_m = nullptr, *x_dev = nullptr, *out_m = nullptr, *out_dev = nullptr;
    int32_t *ids_m = nullptr, *ids_dev = nullptr;
    uint8_t* acts = nullptr;
    size_t act_stride = 0;
    std::vector<uint8_t> quant;
    std::vector<int32_t> ids_snap;
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    bool sparse_down_on = false;
    uint8_t* unperm_scr[2] = {};
    size_t down_off = 0, down_bytes = 0;
    std::unique_ptr<cpu::ExpertPool> pool;
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    std::atomic<int64_t> hits{0}, lookups{0}, offloaded{0};

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_all(); }
            server.join();
        }
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(dev[r]);
            if (copy_st[r]) cudaStreamSynchronize(copy_st[r]), cudaStreamDestroy(copy_st[r]);
            for (cudaEvent_t e : done_ev[r]) if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : {up_ev[r], copy_done_ev[r], log_ev[r], r == 0 ? win_ev : nullptr}) if (e) cudaEventDestroy(e);
            for (void* d : {(void*) d_tab[r], (void*) d_mask[r], (void*) unperm_scr[r],
                            r == 0 ? (void*) d_ring : nullptr, r == 0 ? (void*) d_log : nullptr,
                            r == 0 ? (void*) seq : nullptr})
                if (d) cudaFree(d);
            cache[r].close();
        }
        for (void* h : {(void*) h_tab[0], (void*) h_tab[1], (void*) h_ring, (void*) h_mask[0], (void*) h_mask[1],
                        (void*) h_log[0], (void*) h_log[1], (void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m})
            if (h) cudaFreeHost(h);
        if (acts) platform::free_aligned(acts);
        if (pins.size() == ram.size())
            for (size_t l = 0; l < ram.size(); ++l) core::unpin_ram(ram[l].data(), pins[l]);
    }

    size_t tab_n() const { return (size_t) NL * NE; }
    int ranked(int l, int r) const { return rank.empty() ? r : rank[(size_t) l * NE + r]; }
    uint64_t blob_bytes(int l) const { return cfg.layers[(size_t) l].blob_bytes; }
    const uint8_t* host_blob(int l, int e) const { return ram[(size_t) l].data() + (size_t) e * blob_bytes(l); }
    bool live(int r, int32_t s) const { return cache[r].valid() && s >= 0 && s < cache[r].slots(); }

    template <class F>
    void on_rank(int r, TpWorker& worker, F&& f) {
        if (r == 0) { const core::OnDevice on(dev[0]); f(); }
        else worker.run(std::function<void()>(f));
    }

    void fail(const std::string& why) {
        { std::lock_guard<std::mutex> lk(err_mu); if (error.empty()) error = why; }
        basalt::log::error("basalt mistral5", "TP=2 experts: %s", why.c_str());
        if (bell) std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }
    uint64_t all_layers_mask() const { return NL < 64 ? ((1ull << NL) - 1ull) : ~0ull; }
    void assign(int l, int e, int r, int32_t s) { const size_t idx = (size_t) l * NE + e; owner[idx] = (uint8_t) r; slot[idx] = s; slot_exp[r][(size_t) s] = e; dirty_mask |= (1ull << l); ++gen; }
    void evict(int l, int e) { const size_t idx = (size_t) l * NE + e; if (owner[idx] == kCpu) return; slot_exp[owner[idx]][(size_t) slot[idx]] = -1; owner[idx] = kCpu; slot[idx] = -1; dirty_mask |= (1ull << l); ++gen; }

    // Incremental per-layer table rebuild (only layers in `mask`).
    void place(TpWorker& worker, uint64_t mask) {
        worker.run_pair(
            [&] {
                const core::OnDevice on(dev[0]);
                if (win_armed && win_ev) { (void) cudaEventSynchronize(win_ev); win_armed = false; }
                if (up_ev[0]) (void) cudaEventSynchronize(up_ev[0]);
            },
            [&] {
                if (up_ev[1]) (void) cudaEventSynchronize(up_ev[1]);
            });
        const size_t mtp_base = mtp ? (size_t) NM * NE : tab_n();
        int mtp_off = 0;
        for (int l = 0; l < NL; ++l) {
            if (((mask >> l) & 1ull) == 0) continue;
            const size_t base = (size_t) l * NE;
            for (int e = 0; e < NE; ++e) {
                const size_t idx = base + e;
                int o = owner[idx];
                if (o != kCpu && !live(o, slot[idx])) evict(l, e), o = kCpu;
                for (int r = 0; r < 2; ++r) h_tab[r][idx] = o == r ? (unsigned long long) cache[r].device_slot(slot[idx]) : 0ull;
                h_ring[idx] = o != kCpu ? 1ull : 0ull;
                // Audit H3: draft_chain_tp2 never rings CPU for MTP experts, so Rank 0 claims only GPU 0 residents on MTP layer.
                h_mask[0][idx] = idx >= mtp_base ? (o == 0 ? 1 : 0) : (o != 1 ? 1 : 0);
                h_mask[1][idx] = o == 1 ? 1 : 0;
                on_gpu[idx] = o != kCpu ? 1 : 0;
                if (idx >= mtp_base && o == kCpu) ++mtp_off;
            }
        }
        if (mtp_off > 0 && !shrunk[0] && !shrunk[1])
            basalt::log::warn("basalt mistral5", "TP=2 experts: %d/%d MTP experts off-card (skipped during drafting)", mtp_off, NE);
    }

    bool upload(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, uint64_t mask, bool bg_copy = false) {
        const int lim = bg_copy ? NM : NL;
        const size_t full_n = (size_t) lim * NE;
        const uint64_t all = bg_copy ? (NM < 64 ? ((1ull << NM) - 1ull) : ~0ull) : all_layers_mask();
        const bool full = (mask & all) == all || std::popcount(mask & all) >= 3;
        bool ok[2] = {true, true};
        std::string e[2];
        auto copy_rank = [&](int r, cudaStream_t st) {
            if (!bg_copy && wait_copy[r] && copy_done_ev[r])
                ok[r] = cuda_ok(cudaStreamWaitEvent(st, copy_done_ev[r], 0), "copy wait", e[r]);
            if (!ok[r]) return;
            if (full) {
                const size_t tb = full_n * sizeof(unsigned long long);
                ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r], h_tab[r], tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                        (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring, h_ring, tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                        cuda_ok(cudaMemcpyAsync(d_mask[r], h_mask[r], full_n, cudaMemcpyHostToDevice, st), "mask", e[r]);
            } else {
                const size_t row_tb = (size_t) NE * sizeof(unsigned long long);
                for (int l = 0; l < lim && ok[r]; ++l) {
                    if (((mask >> l) & 1ull) == 0) continue;
                    const size_t off = (size_t) l * NE;
                    ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r] + off, h_tab[r] + off, row_tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                            (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring + off, h_ring + off, row_tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                            cuda_ok(cudaMemcpyAsync(d_mask[r] + off, h_mask[r] + off, (size_t) NE, cudaMemcpyHostToDevice, st), "mask", e[r]);
                }
            }
            if (ok[r]) ok[r] = cuda_ok(cudaEventRecord(up_ev[r], st), "upload event", e[r]);
            if (ok[r] && bg_copy) ok[r] = cuda_ok(cudaEventRecord(copy_done_ev[r], st), "bg copy_done", e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); copy_rank(0, bg_copy ? copy_st[0] : st0); },
                        [&] { copy_rank(1, bg_copy ? copy_st[1] : st1); });
        if (ok[0] && ok[1]) {
            dirty_mask &= ~mask;
            if (bg_copy) inflight[0] = inflight[1] = wait_copy[0] = wait_copy[1] = true;
            else wait_copy[0] = wait_copy[1] = false;
            return true;
        }
        err = ok[0] ? e[1] : e[0];
        return false;
    }

    bool ready(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, bool force) {
        const uint64_t mask = force ? all_layers_mask() : (dirty_mask & all_layers_mask());
        if (mask == 0 && !wait_copy[0] && !wait_copy[1]) return true;
        if (mask != 0) { place(worker, mask); return upload(st0, st1, worker, err, mask); }
        bool ok[2] = {true, true};
        std::string e[2];
        worker.run_pair(
            [&] { const core::OnDevice on(dev[0]); if (wait_copy[0] && copy_done_ev[0]) ok[0] = cuda_ok(cudaStreamWaitEvent(st0, copy_done_ev[0], 0), "copy wait", e[0]); },
            [&] { if (wait_copy[1] && copy_done_ev[1]) ok[1] = cuda_ok(cudaStreamWaitEvent(st1, copy_done_ev[1], 0), "copy wait", e[1]); });
        if (ok[0] && ok[1]) wait_copy[0] = wait_copy[1] = false; else err = ok[0] ? e[1] : e[0];
        return ok[0] && ok[1];
    }

    void settle(TpWorker& worker) {
        for (int r = 0; r < 2; ++r) {
            if (!inflight[r]) continue;
            cudaError_t ce = cudaSuccess;
            on_rank(r, worker, [&] { ce = cudaStreamSynchronize(copy_st[r]); });
            if (ce != cudaSuccess) fail("GPU " + std::to_string(dev[r]) + " expert copies: " + cudaGetErrorString(ce));
            inflight[r] = wait_copy[r] = false;
        }
    }

    void issue(TpWorker& worker) {
        if (pending[0].empty() && pending[1].empty()) return;
        auto issue_r = [&](int r) {
            if (pending[r].empty()) return;
            int last = -1;
            for (const Copy& c : pending[r]) {
                cudaError_t ce = c.layer != last ? cudaStreamWaitEvent(copy_st[r], done_ev[r][(size_t) c.layer], 0) : cudaSuccess;
                last = c.layer;
                if (ce == cudaSuccess)
                    ce = sparse_down_on
                             ? tp_ex_sparse::copy_and_unpermute_one(cache[r].device_slot(c.slot), c.blob, down_off,
                                                                    down_bytes, unperm_scr[r], width, cfg.n_ff_exp, copy_st[r])
                             : cudaMemcpyAsync(cache[r].device_slot(c.slot), c.blob, c.bytes, cudaMemcpyHostToDevice, copy_st[r]);
                if (ce != cudaSuccess) return fail(std::string("promotion copy: ") + cudaGetErrorString(ce));
            }
            if (const cudaError_t ce = cudaEventRecord(copy_done_ev[r], copy_st[r]); ce != cudaSuccess)
                return fail(std::string("copy done event: ") + cudaGetErrorString(ce));
            inflight[r] = wait_copy[r] = true;
            pending[r].clear();
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); issue_r(0); }, [&] { issue_r(1); });
    }

    // ---- the policy: lookups, recency and promotions ------------------------------------------------------------------

    // The live slot of layer l on card r a promotion takes: an empty one, else the coldest not used this pass.
    // Iterate in REVERSE (coldest depth first) so ties at looks==0,stamp==0 evict the coldest profile expert, not #1 hottest!
    bool victim(int r, int l, uint64_t pass0, int32_t& vs, uint16_t& vl, uint64_t& vt, bool& empty) const {
        bool found = false;
        const auto& ls = lslots[r][(size_t) l];
        for (auto it = ls.rbegin(); it != ls.rend(); ++it) {
            const int32_t s = *it;
            if (!live(r, s)) continue;
            const int32_t x = slot_exp[r][(size_t) s];
            if (x < 0) {
                vs = s, vl = 0, vt = 0, empty = true;
                return true;
            }
            const size_t idx = (size_t) l * NE + x;
            if (stamp[idx] >= pass0) continue;
            if (!found || core::policy::yields_before(looks[idx], stamp[idx], vl, vt)) {
                vs = s, vl = looks[idx], vt = stamp[idx], empty = false;
                found = true;
            }
        }
        return found;
    }

    // Expert e of layer l (in RAM, earned its slot) onto the card with the colder victim (rank 1 on a tie).
    bool promote(int l, int e, uint64_t pass0, int max_per_card) {
        int32_t vs[2];
        uint16_t vl[2];
        uint64_t vt[2];
        bool em[2] = {false, false}, has[2];
        for (int r = 0; r < 2; ++r) has[r] = (int) pending[r].size() < max_per_card && victim(r, l, pass0, vs[r], vl[r], vt[r], em[r]);
        if (!has[0] && !has[1]) return false;
        int r = has[0] ? 0 : 1;
        if (has[0] && has[1]) r = em[0] != em[1] ? (em[0] ? 0 : 1) : (core::policy::yields_before(vl[0], vt[0], vl[1], vt[1]) ? 0 : 1);
        if (!em[r] && (int) looks[(size_t) l * NE + e] < (int) vl[r] + kAdmitMargin) return false;
        if (!em[r]) evict(l, slot_exp[r][(size_t) vs[r]]);
        assign(l, e, r, vs[r]);
        pending[r].push_back(Copy{vs[r], l, host_blob(l, e), blob_bytes(l)});
        return true;
    }

    // One closed window's kept rows through the counts: deduplicated per layer (matching ExpertTier::lookup/promote so
    // an expert seen on 2 rows of the same window does not immediately thrash a profile-seeded resident).
    void learn_one(int b) {
        const int rows = log_rows[b];
        int kept_n = 0;
        for (int r = 0; r < rows; ++r) kept_n += kept[b][(size_t) r] != 0;
        if (kept_n == 0) return;
        if (core::policy::crosses(token, (uint64_t) kept_n, (uint64_t) kVictimHalfLife))
            for (uint16_t& u : looks) u >>= 1;
        token += (uint64_t) kept_n;
        const uint64_t pass0 = tick + 1;
        static const int win_cap = [] {
            if (const char* e = std::getenv("BASALT_M5_TP_PROMOTE_CAP"); e && e[0]) return std::max(0, std::atoi(e));
            return kDefaultPromoteCap;
        }();
        int claims = 0;
        const int cap = std::min(kClaimsPerRow * std::max(kept_n, 1), win_cap);
        const int per_card = std::max(1, (cap + 1) / 2);
        std::vector<int> uniq, cand;
        for (int l = 0; l < NM; ++l) {
            const int32_t* ids = h_log[b] + (size_t) l * pairs;
            uniq.clear();
            cand.clear();
            for (int r = 0; r < rows; ++r) {
                if (!kept[b][(size_t) r]) continue;
                ++tick;
                for (int j = 0; j < k; ++j) {
                    const int e = ids[r * k + j];
                    if (e < 0 || e >= NE) continue;
                    const size_t idx = (size_t) l * NE + e;
                    stamp[idx] = tick;
                    lookups.fetch_add(1, std::memory_order_relaxed);
                    (log_on[b][idx] ? hits : offloaded).fetch_add(1, std::memory_order_relaxed);
                    if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) uniq.push_back(e);
                }
            }
            for (const int e : uniq) {
                const size_t idx = (size_t) l * NE + e;
                core::policy::count_look(looks[idx]);
                if (owner[idx] == kCpu && !cfg.diag_tier_frozen && pinned[(size_t) l] &&
                    core::policy::count_use(uses[idx], kAdmitUses))
                    cand.push_back(e);
            }
            for (const int e : cand)
                if (claims < cap && owner[(size_t) l * NE + e] == kCpu && promote(l, e, pass0, per_card)) ++claims;
        }
    }

    // The closed windows' logs, oldest first.
    void learn() {
        for (;;) {
            int b = -1;
            for (int i = 0; i < 2; ++i)
                if (log_closed[i] && log_rows[i] > 0 && (b < 0 || log_seq[i] < log_seq[b])) b = i;
            if (b < 0) return;
            if (const cudaError_t ce = cudaEventSynchronize(log_ev[b]); ce != cudaSuccess)
                return fail(std::string("choice log: ") + cudaGetErrorString(ce));
            learn_one(b);
            log_rows[b] = 0;
            log_closed[b] = false;
        }
    }

    void close_logs() {
        for (int b = 0; b < 2; ++b) log_closed[b] = log_rows[b] > 0;
    }

    // ---- the doorbell: rank 0's CPU pool computes the pairs whose expert is in RAM -------------------------------------

    void run(int layer, int rows) {
        const size_t base = (size_t) layer * NE;
        const int n_pairs = rows * k;
        for (int p = 0; p < n_pairs; ++p)
            ids_snap[(size_t) p] = std::atomic_ref<int32_t>(ids_m[p]).load(std::memory_order_relaxed);
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int e = ids_snap[(size_t) p], r = p / k;
            if (e < 0 || e >= NE || on_gpu[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = host_blob(layer, e);
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * act_stride;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = fmt[(size_t) layer];
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * act_stride);
        if (nj > 0 && pool->start_split_multi_native(f, jobs.data(), nj)) pool->finish_split_multi_native();
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                const int layer = (int) (w >> 8 & 0xffu), rows = (int) (w >> 16);
                if (layer < NL && rows <= rows_cap) run(layer, rows);
                else fail("the doorbell rang for layer " + std::to_string(layer) + " with " + std::to_string(rows) + " rows");
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) seen = wk, busy = now;
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] { return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) || ring.load(std::memory_order_acquire) != 0; });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_one(); }
    }

    bool free_bytes(TpWorker& worker, uint64_t out[2]) {
        bool ok = true;
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] { size_t f = 0, t = 0; ok = core::gpu_mem_info(&f, &t) == cudaSuccess && ok; out[r] = f; });
        return ok;
    }

    // Slots each card holds beside its fixed bytes, the reserve and the RAM tier's page tables; then the slot layout.
    bool size_caches(TpWorker& worker, std::string& err) {
        uint64_t fr[2];
        if (!free_bytes(worker, fr)) return refuse(err, "cannot read the cards' free memory");
        const uint64_t side = floor_bytes + core::pin_mapping_bytes(ram_total) + tab_n() * 10 + (uint64_t) NL * pairs * 4;
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        int64_t avail[2], mtp_n[2] = {0, 0};
        for (int r = 0; r < 2; ++r) avail[r] = fr[r] > need[r] + side ? (int64_t) ((fr[r] - need[r] - side) / cfg.slot_bytes) : 0;
        // the drafter's layer: every expert, half on each card (in proportion to what they hold when they hold less)
        if (mtp && avail[0] + avail[1] > 0) {
            const int64_t all = std::min<int64_t>(NE, avail[0] + avail[1]), half = NE / 2;
            mtp_n[0] = avail[0] >= half && avail[1] >= NE - half ? half : std::min(avail[0], all * avail[0] / (avail[0] + avail[1]));
            mtp_n[1] = std::min(avail[1], all - mtp_n[0]);
            mtp_n[0] = std::min(avail[0], all - mtp_n[1]);
        }
        // the main layers: each card's room spread by the layer weights (a fixed count a layer split 50/50 when asked)
        const int fixed = cfg.diag_tier_vram >= 0 ? cfg.diag_tier_vram : (cfg.expert_cache > 0 ? cfg.expert_cache : -1);
        std::vector<float> wts;
        if ((int) cfg.layer_weights.size() >= NM) wts.assign(cfg.layer_weights.begin(), cfg.layer_weights.begin() + NM);
        std::vector<int64_t> counts[2];
        const int64_t nm = std::max(NM, 1);
        for (int r = 0; r < 2; ++r) {
            const int64_t room = std::max<int64_t>(0, avail[r] - mtp_n[r]);
            int64_t per = fixed >= 0 ? (r == 0 ? (fixed + 1) / 2 : fixed / 2) : room / nm;
            if (fixed >= 0 && per * nm > room) {
                basalt::log::warn("basalt mistral5", "TP=2 experts: GPU %d holds %lld of the %lld asked a layer", dev[r],
                                  (long long) (room / nm), (long long) per);
                per = room / nm;
            }
            per = std::min<int64_t>(per, NE);
            counts[r] = (wts.empty() || fixed >= 0) ? std::vector<int64_t>((size_t) NM, per)
                                                    : core::policy::layer_slots(per, wts, std::min<int64_t>(per, cfg.top_k), NE);
        }
        for (size_t l = 0; l < (size_t) NM; ++l)   // NE experts a layer across both cards at most
            while (counts[0][l] + counts[1][l] > NE) --counts[counts[0][l] > counts[1][l] ? 0 : 1][l];
        // main layers depth-interleaved (a shrink trims the coldest depth of every layer), the drafter's layer last
        for (int r = 0; r < 2; ++r) {
            int64_t maxd = 0, sum = 0;
            for (int64_t c : counts[r]) maxd = std::max(maxd, c), sum += c;
            total_slots[r] = sum + mtp_n[r];
            lslots[r].assign((size_t) NL, {});
            slot_layer[r].assign((size_t) total_slots[r], -1);
            slot_exp[r].assign((size_t) total_slots[r], -1);
            int32_t s = 0;
            for (int64_t d = 0; d < maxd; ++d)
                for (int l = 0; l < NM; ++l)
                    if (d < counts[r][(size_t) l]) lslots[r][(size_t) l].push_back(s), slot_layer[r][(size_t) s++] = l;
            main_slots[r] = s;
            for (int64_t i = 0; i < mtp_n[r]; ++i) lslots[r][(size_t) NM].push_back(s), slot_layer[r][(size_t) s++] = NM;
        }
        for (int r = 0; r < 2; ++r) {
            bool ok = true;
            std::string e;
            on_rank(r, worker, [&] {
                if (total_slots[r] == 0) return;
                cache[r].set_segment_bytes(kSegBytes);
                ok = cache[r].open(total_slots[r], NL, NE, (int64_t) cfg.slot_bytes, e);
            });
            if (!ok) return refuse(err, "GPU " + std::to_string(dev[r]) + " cache: " + e);
            basalt::log::info("basalt mistral5", "TP=2 experts: GPU %d holds %lld slots (%.2f GiB), %lld a main layer on "
                              "average, %lld of the drafter's", dev[r], (long long) total_slots[r],
                              (double) total_slots[r] * cfg.slot_bytes / 1073741824.0, (long long) (main_slots[r] / nm),
                              (long long) mtp_n[r]);
        }
        return true;
    }

    // ---- lend / reclaim -----------------------------------------------------------------------------------------------

    // Plan host-side compaction moves for card r so both GPUs can execute D2D copies + shrink in parallel.
    void plan_compact(int r, int64_t keep_slots, std::vector<std::pair<int32_t, int32_t>>& moves) {
        moves.clear();
        for (int l = 0; l < NL; ++l) {
            std::vector<int32_t> keep_s, free_s;
            std::vector<int> res;
            for (const int32_t s : lslots[r][(size_t) l]) {
                if (s < keep_slots) keep_s.push_back(s);
                if (live(r, s) && slot_exp[r][(size_t) s] >= 0) res.push_back(slot_exp[r][(size_t) s]);
            }
            std::stable_sort(res.begin(), res.end(), [&](int a, int b) {
                const size_t ia = (size_t) l * NE + a, ib = (size_t) l * NE + b;
                return looks[ia] != looks[ib] ? looks[ia] > looks[ib] : stamp[ia] > stamp[ib];
            });
            const size_t n_keep = std::min(res.size(), keep_s.size());
            for (size_t i = n_keep; i < res.size(); ++i) evicted[r].emplace_back(l, res[i]), evict(l, res[i]);
            for (const int32_t s : keep_s)
                if (slot_exp[r][(size_t) s] < 0) free_s.push_back(s);
            size_t fi = 0;
            for (size_t i = 0; i < n_keep; ++i) {
                const int32_t from = slot[(size_t) l * NE + res[i]];
                if (from < keep_slots) continue;
                moves.emplace_back(from, free_s[fi]);
                slot_exp[r][(size_t) from] = -1;
                assign(l, res[i], r, free_s[fi++]);
            }
        }
    }

    bool exec_compact_shrink(int r, int64_t keep_bytes, const std::vector<std::pair<int32_t, int32_t>>& moves) {
        bool ok = true;
        if (!moves.empty()) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(moves.size()); srcs.reserve(moves.size()); lens.reserve(moves.size());
            for (const auto& [from, to] : moves)
                dsts.push_back(cache[r].device_slot(to)), srcs.push_back(cache[r].device_slot(from)), lens.push_back((size_t) cfg.slot_bytes);
            if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                for (size_t i = 0; i < dsts.size(); ++i)
                    ok = ok && cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDeviceToDevice, copy_st[r]) == cudaSuccess;
            ok = cudaStreamSynchronize(copy_st[r]) == cudaSuccess && ok;
            if (!ok) fail("moving experts on GPU " + std::to_string(dev[r]) + " before a lend");
        }
        if (std::string e; ok && !cache[r].shrink(keep_bytes, e)) { basalt::log::warn("basalt mistral5", "TP=2 experts: GPU %d lend: %s", dev[r], e.c_str()); ok = false; }
        shrunk[r] = true;
        return ok;
    }

    bool shrink_cache(int r, int64_t keep_bytes, TpWorker& worker) {
        bool ok = true; std::string e;
        on_rank(r, worker, [&] { ok = cache[r].shrink(keep_bytes, e); });
        if (!ok) basalt::log::warn("basalt mistral5", "TP=2 experts: GPU %d lend: %s", dev[r], e.c_str());
        shrunk[r] = true;
        return ok;
    }

    int32_t empty_slot(int r, int l) const {
        for (const int32_t s : lslots[r][(size_t) l]) if (live(r, s) && slot_exp[r][(size_t) s] < 0) return s;
        return -1;
    }

    bool refill(TpWorker& worker, std::string& err) {
        std::vector<int32_t> filled[2];
        auto put = [&](int r, int l, int e) {
            const int32_t s = empty_slot(r, l);
            if (s < 0) return false;
            assign(l, e, r, s); filled[r].push_back(s); return true;
        };
        for (int r = 0; r < 2; ++r) {
            for (const auto& [l, e] : evicted[r]) if (owner[(size_t) l * NE + e] == kCpu) put(r, l, e);
            evicted[r].clear();
        }
        for (int l = 0; l < NL; ++l)
            for (int rr = 0; rr < NE; ++rr)
                if (const int e = ranked(l, rr); owner[(size_t) l * NE + e] == kCpu && !put(snake(rr), l, e)) put(1 - snake(rr), l, e);
        return fill(worker, filled, err);
    }

    bool fill(TpWorker& worker, const std::vector<int32_t> slots[2], std::string& err) {
        bool ok[2] = {true, true}; std::string e[2];
        auto go = [&](int r) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(slots[r].size()); srcs.reserve(slots[r].size()); lens.reserve(slots[r].size());
            int64_t batched = 0;
            for (const int32_t s : slots[r]) {
                const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                if (x < 0) continue;
                if (pinned[(size_t) l])
                    dsts.push_back(cache[r].device_slot(s)), srcs.push_back(host_blob(l, x)), lens.push_back((size_t) blob_bytes(l)), ++batched;
                else if (!(ok[r] = cache[r].fill_slot_queued(s, host_blob(l, x), e[r], (int64_t) blob_bytes(l)))) return;
            }
            std::vector<void*> unp;
            if (!dsts.empty()) {
                if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                    for (size_t i = 0; i < dsts.size() && ok[r]; ++i)
                        ok[r] = cuda_ok(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, copy_st[r]), "fill", e[r]);
                if (ok[r] && sparse_down_on)
                    ok[r] = cuda_ok(tp_ex_sparse::unpermute_slots_inplace(dsts, down_off, unperm_scr[r], width, cfg.n_ff_exp, copy_st[r]), "fill unpermute", e[r]);
                if (ok[r]) ok[r] = cuda_ok(cudaStreamSynchronize(copy_st[r]), "fill sync", e[r]);
                if (ok[r]) cache[r].note_filled(batched);
            }
            if (ok[r]) ok[r] = cache[r].sync_queued(e[r]);
            if (ok[r] && sparse_down_on) {
                for (const int32_t s : slots[r])
                    if (slot_exp[r][(size_t) s] >= 0 && !pinned[(size_t) slot_layer[r][(size_t) s]]) unp.push_back(cache[r].device_slot(s));
                if (!unp.empty())
                    ok[r] = cuda_ok(tp_ex_sparse::unpermute_slots_inplace(unp, down_off, unperm_scr[r], width, cfg.n_ff_exp, copy_st[r]), "fill unpermute", e[r]) &&
                            cuda_ok(cudaStreamSynchronize(copy_st[r]), "fill unpermute sync", e[r]);
            }
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); go(0); }, [&] { go(1); });
        for (int r = 0; r < 2; ++r) if (!ok[r]) return refuse(err, "filling GPU " + std::to_string(dev[r]) + ": " + e[r]);
        return true;
    }

    // Tables, log, doorbell, streams and events; every host buffer portable (both cards' contexts read it).
    bool alloc_tables(TpWorker& worker, std::string& err) {
        const unsigned portable = cudaHostAllocPortable, mapped = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t tb = tab_n() * sizeof(unsigned long long), lb = (size_t) NL * pairs * sizeof(int32_t);
        const size_t xb = (size_t) rows_cap * width * sizeof(float), ob = (size_t) pairs * width * sizeof(float);
        struct Host { void** p; size_t bytes; unsigned flags; void** dev; };
        const Host hosts[] = {{(void**) &h_tab[0], tb, portable, nullptr},      {(void**) &h_tab[1], tb, portable, nullptr},
                              {(void**) &h_ring, tb, portable, nullptr},        {(void**) &h_mask[0], tab_n(), portable, nullptr},
                              {(void**) &h_mask[1], tab_n(), portable, nullptr}, {(void**) &h_log[0], lb, portable, nullptr},
                              {(void**) &h_log[1], lb, portable, nullptr},      {(void**) &bell, sizeof(MoeBell), mapped, (void**) &bell_dev},
                              {(void**) &x_m, xb, mapped, (void**) &x_dev},     {(void**) &ids_m, (size_t) pairs * 4, mapped, (void**) &ids_dev},
                              {(void**) &out_m, ob, mapped, (void**) &out_dev}};
        bool ok[2] = {true, true};
        std::string e[2];
        on_rank(0, worker, [&] {
            for (const Host& h : hosts)
                ok[0] = ok[0] && cuda_ok(cudaHostAlloc(h.p, h.bytes, h.flags), "pinned staging", e[0]) &&
                        (!h.dev || cuda_ok(cudaHostGetDevicePointer(h.dev, *h.p, 0), "mapped staging", e[0]));
            ok[0] = ok[0] && cuda_ok(cudaMalloc(&d_ring, tb), "ring table", e[0]) &&
                    cuda_ok(cudaMalloc(&d_log, lb), "choice log", e[0]) && cuda_ok(cudaMemset(d_log, 0xff, lb), "choice log", e[0]) &&
                    cuda_ok(cudaMalloc(&seq, sizeof(uint32_t)), "bell sequence", e[0]) &&
                    cuda_ok(cudaMemset(seq, 0, sizeof(uint32_t)), "bell sequence", e[0]);
            for (cudaEvent_t* ev : {&log_ev[0], &log_ev[1], &win_ev})
                ok[0] = ok[0] && cuda_ok(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "event", e[0]);
        });
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] {
                ok[r] = ok[r] && cuda_ok(cudaMalloc(&d_tab[r], tb), "table", e[r]) &&
                        cuda_ok(cudaMalloc(&d_mask[r], tab_n()), "mask", e[r]) &&
                        cuda_ok(cudaStreamCreateWithFlags(&copy_st[r], cudaStreamNonBlocking), "copy stream", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&up_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&copy_done_ev[r], cudaEventDisableTiming), "copy event", e[r]);
                done_ev[r].assign((size_t) NL, nullptr);   // created on the rank's own card
                for (cudaEvent_t& ev : done_ev[r])
                    ok[r] = ok[r] && cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "layer event", e[r]);
            });
        if (!ok[0] || !ok[1]) err = ok[0] ? e[1] : e[0];
        else *bell = MoeBell{};
        return ok[0] && ok[1];
    }
};

TpExpertStore::TpExpertStore() : impl_(std::make_unique<Impl>()) {}
TpExpertStore::~TpExpertStore() = default;

bool TpExpertStore::open(const Config& cfg, TpWorker& worker, core::LoadPlan& reads, std::string& err) {
    Impl& p = *impl_;
    p.cfg = cfg;
    p.NL = cfg.n_layers, p.NM = cfg.n_moe, p.NE = cfg.n_expert, p.k = cfg.top_k, p.width = cfg.n_latent;
    p.rows_cap = cfg.window_rows;
    p.pairs = p.rows_cap * p.k;
    p.mtp = p.NL == p.NM + 1;
    p.dev[0] = cfg.dev0, p.dev[1] = cfg.dev1;
    p.floor_bytes = (uint64_t) std::max(cfg.vram_reserve_mib, 0) << 20;
    uint64_t max_blob = 0;
    for (const ExpertLayer& el : cfg.layers) max_blob = std::max(max_blob, el.blob_bytes);
    if (p.NL <= 0 || p.NL > 64 || (p.NL != p.NM && !p.mtp) || (int) cfg.layers.size() != p.NL || p.NE <= 0 ||
        p.k <= 0 || p.k > 16 || p.rows_cap < kRows || p.rows_cap > kBatchCap || cfg.slot_bytes < max_blob ||
        !worker.active())
        return refuse(err, "the geometry or the worker does not fit the store");
    // the hotness order: the profile's ranking (its slice when the drafter's layer is left out), else natural order
    if (!cfg.expert_profile.empty()) {
        uint64_t bytes = 0;
        if (!platform::file_size(cfg.expert_profile, bytes))
            return refuse(err, "cannot read the expert profile " + cfg.expert_profile);
        const int total = cfg.profile_layers > 0 ? cfg.profile_layers : p.NL;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        if (!core::read_expert_profile(core::FileRange{cfg.expert_profile, 0, bytes}, total, p.NE, ranked, slots, err) ||
            !core::build_expert_rank(ranked, total, cfg.profile_layers > 0 ? cfg.profile_layer_lo : 0, p.NL, p.NE, p.rank, err))
            return false;
    }
    // the CPU pool and its formats
    p.act_stride = cpu::native_act_stride();
    for (const ExpertLayer& el : cfg.layers) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(el.gu_type, el.d_type, p.width, cfg.n_ff_exp, f, err)) return false;
        if (cfg.clamp > 0) cpu::native_fmt_gateless(f, cfg.clamp);
        p.act_stride = std::max(p.act_stride, f.act_bytes);
        p.fmt.push_back(f);
    }
    p.act_stride = (p.act_stride + 63) / 64 * 64;
    const cpu::PoolAffinity aff = cfg.pool_affinity_given ? cfg.pool_affinity : cpu::PoolAffinity::All;
    p.pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(cfg.pool_workers, cfg.pool_affinity_given, aff), aff);
    // the RAM tier: every expert of every layer, one span a layer, read in the start's one pass
    for (int l = 0; l < p.NL; ++l) p.ram_total += core::ram_padded(p.blob_bytes(l) * (uint64_t) p.NE);
    const bool huge = !core::pin_reaches_cma(p.ram_total);
    p.ram.resize((size_t) p.NL);
    const int file = reads.file_fd(cfg.fd);
    for (int l = 0; l < p.NL; ++l) {
        const uint64_t span = p.blob_bytes(l) * (uint64_t) p.NE;
        if (!p.ram[(size_t) l].allocate(span, true, huge, /*all_devices=*/true))
            return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(p.ram_total >> 20) + " MiB)");
        core::LoadItem it;
        it.file = file;
        it.off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset;
        it.bytes = span;
        it.host = p.ram[(size_t) l].data();
        reads.add(it);
    }
    reads.planned_ram_bytes += p.ram_total;
    const size_t tn = p.tab_n();
    p.owner.assign(tn, kCpu), p.on_gpu.assign(tn, 0), p.slot.assign(tn, -1);
    p.looks.assign(tn, 0), p.uses.assign(tn, 0), p.stamp.assign(tn, 0);
    for (int b = 0; b < 2; ++b) p.kept[b].assign((size_t) p.rows_cap, 0);
    p.quant.assign((size_t) p.rows_cap, 0);
    p.ids_snap.assign((size_t) p.pairs, -1);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) p.NE, -1);
    return p.size_caches(worker, err);
}

bool TpExpertStore::attach(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    p.pins = core::pin_ram_spans(p.ram, /*mapped=*/false);
    p.pinned.assign((size_t) p.NL, 0);
    int unpinned = 0;
    for (size_t l = 0; l < (size_t) p.NL; ++l) {
        p.pinned[l] = l < p.pins.size() && (p.pins[l].registered_bytes > 0 || p.ram[l].allocation_pinned());
        unpinned += !p.pinned[l];
    }
    if (unpinned)
        basalt::log::warn("basalt mistral5", "TP=2 experts: %d of %d RAM layers not pinned (never promoted)", unpinned, p.NL);
    p.acts = (uint8_t*) platform::alloc_aligned(p.act_stride * (size_t) p.rows_cap, 64);
    if (!p.acts) return refuse(err, "cannot allocate the CPU activations");
    if (!p.alloc_tables(worker, err)) return false;
    std::vector<int32_t> filled[2];
    for (int l = 0; l < p.NL; ++l) {
        size_t used[2] = {0, 0};
        for (int rr = 0; rr < p.NE; ++rr)
            for (const int r : {snake(rr), 1 - snake(rr)}) {
                const std::vector<int32_t>& ls = p.lslots[r][(size_t) l];
                if (used[r] >= ls.size()) continue;
                p.assign(l, p.ranked(l, rr), r, ls[used[r]]); filled[r].push_back(ls[used[r]++]); break;
            }
    }
    if (!p.fill(worker, filled, err)) return false;
    std::vector<uint64_t> bbs((size_t) p.NL);
    for (int l = 0; l < p.NL; ++l) bbs[(size_t) l] = p.blob_bytes(l);
    p.sparse_down_on = tp_ex_sparse::enable_sparse_down(p.dev[0], p.dev[1], p.NL, p.NE, p.width, p.cfg.n_ff_exp, bbs,
                                                        p.ram, p.fmt, worker, p.unperm_scr, p.down_off, p.down_bytes);
    const uint64_t all = p.all_layers_mask();
    p.place(worker, all);
    if (!p.upload(nullptr, nullptr, worker, err, all)) return false;
    bool synced[2] = {true, true};
    for (int r = 0; r < 2; ++r) p.on_rank(r, worker, [&] { synced[r] = cudaStreamSynchronize(nullptr) == cudaSuccess; });
    if (!synced[0] || !synced[1]) return refuse(err, "the tables did not upload");
    p.server = std::thread([&p] { p.serve(); });
    int64_t n[3] = {0, 0, 0};
    for (const uint8_t o : p.owner) ++n[o];
    basalt::log::info("basalt mistral5", "TP=2 experts: %lld on GPU %d, %lld on GPU %d, %lld through rank 0's doorbell "
                      "(%d pool workers, RAM tier %.1f GiB)", (long long) n[0], p.dev[0], (long long) n[1], p.dev[1],
                      (long long) n[2], p.pool->workers(), (double) p.ram_total / 1073741824.0);
    return true;
}

const unsigned long long* TpExpertStore::tab(int rank, int layer) const { return impl_->d_tab[rank & 1] + (size_t) layer * impl_->NE; }
const unsigned long long* TpExpertStore::ring_tab_r0(int layer) const { return impl_->d_ring + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::own_mask(int rank, int layer) const { return impl_->d_mask[rank & 1] + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::resident_dev(int rank, int l, int e) const {
    const Impl& p = *impl_;
    const size_t idx = (size_t) l * p.NE + e;
    return rank >= 0 && rank <= 1 && p.owner[idx] == rank ? p.cache[rank].device_slot(p.slot[idx]) : nullptr;
}
const uint8_t* TpExpertStore::host_blob(int l, int e) const { return impl_->host_blob(l, e); }
bool TpExpertStore::host_pinned(int l, int) const { return (size_t) l < impl_->pinned.size() && impl_->pinned[(size_t) l]; }

bool TpExpertStore::begin_window(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.wake();
    p.close_logs();   // the windows before have run: their logs may be learned
    return p.ready(st0, st1, worker, err, false);
}

void TpExpertStore::ring_r0(int l, int rows, const float* x, const int32_t* ids, cudaStream_t st0) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, ring_tab_r0(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, st0);
}

void TpExpertStore::log_ids_r0(int l, int rows, const int32_t* ids, cudaStream_t side0) {
    Impl& p = *impl_;
    const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * p.pairs, ids, (size_t) rows * p.k * sizeof(int32_t), cudaMemcpyDeviceToDevice, side0);
    if (ce != cudaSuccess) p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void TpExpertStore::mark_done(int rank, int l, cudaStream_t side) {
    Impl& p = *impl_;
    if (const cudaError_t ce = record(p.done_ev[rank & 1][(size_t) l], side); ce != cudaSuccess)
        p.fail(std::string("rank ") + std::to_string(rank & 1) + " layer event: " + cudaGetErrorString(ce));
}

TpExpertStore::DoorbellR0 TpExpertStore::doorbell_r0() const { return {impl_->out_dev, impl_->bell_dev, impl_->seq}; }

void TpExpertStore::merge_r0(int l, int rows, const int32_t* ids, float* out, cudaStream_t st0, const void* warm, size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, ring_tab_r0(l), p.out_dev, out, p.width, p.bell_dev, p.seq, st0, warm, warm_bytes);
    mark_done(0, l, st0);
}

void TpExpertStore::issue_copies(TpWorker& worker) { impl_->learn(); impl_->issue(worker); }

bool TpExpertStore::prepare_behind_draft(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    const uint64_t main_mask = p.NM < 64 ? ((1ull << p.NM) - 1ull) : ~0ull;
    const uint64_t mask = p.dirty_mask & main_mask;
    if (mask == 0) return true;
    p.place(worker, mask);
    return p.upload(nullptr, nullptr, worker, err, mask, /*bg_copy=*/true);
}

void TpExpertStore::end_window_r0(int rows, cudaStream_t st0) {
    Impl& p = *impl_;
    // a free buffer, else the older one (its window's choices are dropped)
    const int b = p.log_rows[0] <= 0 ? 0 : p.log_rows[1] <= 0 ? 1 : (p.log_seq[0] < p.log_seq[1] ? 0 : 1);
    p.log_rows[b] = std::min(rows, p.rows_cap);
    p.log_closed[b] = false;
    p.log_seq[b] = ++p.log_next;
    p.log_last = b;
    std::fill(p.kept[b].begin(), p.kept[b].end(), (uint8_t) 0);
    p.log_on[b] = p.on_gpu;
    cudaError_t ce = cudaMemcpyAsync(p.h_log[b], p.d_log, (size_t) p.NL * p.pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, st0);
    if (ce == cudaSuccess) ce = record(p.log_ev[b], st0);
    if (ce == cudaSuccess) ce = record(p.win_ev, st0);
    if (ce == cudaSuccess) p.win_armed = true;
    if (ce != cudaSuccess) p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

void TpExpertStore::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    const int b = p.log_last;
    if (b < 0 || p.log_rows[b] <= 0) return;
    for (int r = std::max(row0, 0); r < row0 + kept && r < p.log_rows[b]; ++r) p.kept[b][(size_t) r] = 1;
}

bool TpExpertStore::prompt_begin(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.settle(worker); p.close_logs(); p.learn(); p.issue(worker); p.settle(worker);
    return !failed(err) && p.ready(st0, st1, worker, err, true);
}

bool TpExpertStore::lend(uint64_t need_r0, uint64_t need_r1, TpWorker& worker) {
    Impl& p = *impl_;
    p.settle(worker);
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return false;
    const uint64_t need[2] = {need_r0, need_r1};
    int64_t keep[2] = {-1, -1};
    for (int r = 0; r < 2; ++r) {   // decided for both cards before either gives anything back
        const uint64_t want = need[r] + p.floor_bytes;
        if (need[r] == 0 || fr[r] >= want) continue;
        const int64_t short_b = (int64_t) (want - fr[r]);
        if (!p.cache[r].valid() || !p.cache[r].segmented() || short_b > p.cache[r].mapped_bytes()) return false;
        keep[r] = p.cache[r].seg_start_below(p.cache[r].mapped_bytes() - short_b + 1);   // the last start at or below
        if (keep[r] < 0) return false;
    }
    std::vector<std::pair<int32_t, int32_t>> moves[2];
    for (int r = 0; r < 2; ++r)
        if (keep[r] >= 0) p.plan_compact(r, p.cache[r].slots_after_shrink(keep[r]), moves[r]);
    bool ok0 = true, ok1 = true;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); if (keep[0] >= 0) ok0 = p.exec_compact_shrink(0, keep[0], moves[0]); },
        [&] { if (keep[1] >= 0) ok1 = p.exec_compact_shrink(1, keep[1], moves[1]); });
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    return ok0 && ok1;
}

void TpExpertStore::lend_all(TpWorker& worker) {
    Impl& p = *impl_;
    p.settle(worker);
    for (size_t idx = 0; idx < p.tab_n(); ++idx) {
        if (const uint8_t o = p.owner[idx]; o != kCpu) {
            p.evicted[o].emplace_back((int) (idx / p.NE), (int) (idx % p.NE));
            p.evict((int) (idx / p.NE), (int) (idx % p.NE));
        }
    }
    for (int r = 0; r < 2; ++r)
        if (p.cache[r].valid() && p.cache[r].segmented()) p.shrink_cache(r, 0, worker);
    p.dirty_mask = p.all_layers_mask(); ++p.gen;
}
bool TpExpertStore::reclaim(TpWorker& worker, std::string& err, bool restore) {
    Impl& p = *impl_;
    p.settle(worker); p.dirty_mask = p.all_layers_mask(); ++p.gen;
    bool ok0 = true, ok1 = true;
    std::string e0, e1;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); if (p.cache[0].valid() && p.cache[0].segmented()) ok0 = p.cache[0].grow(INT64_MAX, e0); },
        [&] { if (p.cache[1].valid() && p.cache[1].segmented()) ok1 = p.cache[1].grow(INT64_MAX, e1); });
    if (!ok0 || !ok1) return refuse(err, "GPU " + std::to_string(p.dev[!ok0 ? 0 : 1]) + " reclaim: " + (!ok0 ? e0 : e1));
    p.shrunk[0] = p.shrunk[1] = false;
    if (restore) return p.refill(worker, err);
    p.evicted[0].clear(); p.evicted[1].clear();
    return true;
}
void TpExpertStore::shrink(TpWorker& worker) { lend_all(worker); }
void TpExpertStore::grow(TpWorker& worker) {
    if ((impl_->shrunk[0] || impl_->shrunk[1]))
        if (std::string err; !reclaim(worker, err, true)) basalt::log::error("basalt mistral5", "TP=2 experts: %s", err.c_str());
}
uint64_t TpExpertStore::generation() const { return impl_->gen; }
bool TpExpertStore::sparse_down() const { return impl_->sparse_down_on; }
size_t TpExpertStore::down_off() const { return impl_->down_off; }
bool TpExpertStore::off_card() const { return impl_->server.joinable(); }
bool TpExpertStore::frozen() const { return impl_->cfg.diag_tier_frozen; }
uint64_t TpExpertStore::free_floor() const { return impl_->floor_bytes; }
bool TpExpertStore::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: TP=2 experts: " + impl_->error;
    return true;
}
int64_t TpExpertStore::gpu_slots(int rank) const { return rank < 0 ? gpu_slots(0) + gpu_slots(1) : impl_->cache[rank & 1].valid() ? impl_->cache[rank & 1].slots() : 0; }
uint64_t TpExpertStore::gpu_bytes(int rank) const { return rank < 0 ? gpu_bytes(0) + gpu_bytes(1) : impl_->cache[rank & 1].valid() ? (uint64_t) impl_->cache[rank & 1].bytes() : 0; }
uint64_t TpExpertStore::ram_bytes() const { return impl_->ram_total; }
int64_t TpExpertStore::hits() const { return impl_->hits.load(std::memory_order_relaxed); }
int64_t TpExpertStore::lookups() const { return impl_->lookups.load(std::memory_order_relaxed); }
int64_t TpExpertStore::offloaded() const { return impl_->offloaded.load(std::memory_order_relaxed); }
std::string TpExpertStore::info_words(const char* kv_str) const {
    std::string s = "expert_slots=" + std::to_string(gpu_slots(-1)) + " expert_slots_primary=" + std::to_string(gpu_slots(0)) +
                    " ram_experts_mib=" + std::to_string(ram_bytes() >> 20);
    return kv_str && *kv_str ? s + " " + kv_str : s;
}
std::vector<model::ModelSession::CardExperts> TpExpertStore::experts_by_card() const { return {{impl_->dev[0], gpu_slots(0), gpu_bytes(0)}, {impl_->dev[1], gpu_slots(1), gpu_bytes(1)}}; }

}  // namespace basalt::models::mistral5
