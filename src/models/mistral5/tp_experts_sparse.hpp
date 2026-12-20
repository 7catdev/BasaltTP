// src/models/mistral5/tp_experts_sparse.hpp - Sparse col-major RAM W_down helpers for TpExpertStore (#3406).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/tp_worker.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

namespace basalt::models::mistral5::tp_ex_sparse {

inline bool env_enabled() {
    const char* e = std::getenv("BASALT_M5_TP_NO_SPARSE_DOWN");
    return !(e && e[0] == '1');
}

// Permutes every RAM layer's W_down in place into 32-column-major groups after initial VRAM seeding, allocates a
// single-expert GPU unpermute scratch per card, and enables NativeFmt::sparse_down on all layers.
inline bool enable_sparse_down(int dev0, int dev1, int NL, int NE, int width, int n_ff_exp,
                               const std::vector<uint64_t>& blob_bytes, std::vector<core::RamAllocation>& ram,
                               std::vector<kernels::cpu::NativeFmt>& fmt, TpWorker& worker, uint8_t* unperm_scr[2],
                               size_t& down_off_out, size_t& down_bytes_out) {
    (void) dev1;
    if (!env_enabled() || !kernels::cpu::cpu_avx512_ok() || !kernels::cpu::mxfp4_sparse_down_fits(width, n_ff_exp))
        return false;
    const size_t db = core::mxfp4_down_bytes(width, n_ff_exp);
    const size_t up_b = (size_t) n_ff_exp * (size_t) (width / 32) * 17;
    for (int l = 0; l < NL; ++l)
        if (blob_bytes[(size_t) l] != up_b + db) return false;

    bool ok0 = false, ok1 = false;
    worker.run_pair(
        [&] { const core::OnDevice on(dev0); ok0 = cudaMalloc((void**) &unperm_scr[0], db) == cudaSuccess; },
        [&] { ok1 = cudaMalloc((void**) &unperm_scr[1], db) == cudaSuccess; });
    if (!ok0 || !ok1) {
        if (unperm_scr[0]) { const core::OnDevice on(dev0); cudaFree(unperm_scr[0]); unperm_scr[0] = nullptr; }
        if (unperm_scr[1]) worker.run([&] { cudaFree(unperm_scr[1]); unperm_scr[1] = nullptr; });
        (void) cudaGetLastError();
        return false;
    }

    const int n_thr = std::min(16, std::max(1, (int) std::thread::hardware_concurrency()));
    std::atomic<int> next_l{0};
    std::vector<std::thread> ths;
    ths.reserve((size_t) n_thr);
    for (int t = 0; t < n_thr; ++t) {
        ths.emplace_back([&] {
            for (;;) {
                const int l = next_l.fetch_add(1, std::memory_order_relaxed);
                if (l >= NL) break;
                uint8_t* base = ram[(size_t) l].data();
                const uint64_t bb = blob_bytes[(size_t) l];
                for (int e = 0; e < NE; ++e)
                    kernels::cpu::mxfp4_permute_down_colmajor(base + (size_t) e * bb + up_b, width, n_ff_exp);
            }
        });
    }
    for (std::thread& th : ths) th.join();
    for (kernels::cpu::NativeFmt& f : fmt) f.sparse_down = true;
    down_off_out = up_b;
    down_bytes_out = db;
    basalt::log::info("basalt mistral5", "TP=2 experts: AVX-512 sparse col-major W_down enabled (%d layers, %d threads)",
                      NL, n_thr);
    return true;
}

inline cudaError_t copy_and_unpermute_one(uint8_t* dst_slot, const uint8_t* host_blob, size_t down_off,
                                          size_t down_bytes, uint8_t* scratch, int width, int n_ff_exp,
                                          cudaStream_t st) {
    cudaError_t ce = cudaMemcpyAsync(dst_slot, host_blob, down_off, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync(scratch, host_blob + down_off, down_bytes, cudaMemcpyHostToDevice, st);
    if (ce == cudaSuccess)
        ce = core::unpermute_mxfp4_down_gpu(scratch, dst_slot + down_off, width, n_ff_exp, st);
    return ce;
}

inline cudaError_t unpermute_slots_inplace(const std::vector<void*>& dsts, size_t down_off, uint8_t* scratch, int width,
                                           int n_ff_exp, cudaStream_t st) {
    for (void* d : dsts) {
        if (const cudaError_t ce = core::unpermute_mxfp4_down_inplace_gpu(static_cast<uint8_t*>(d) + down_off, scratch,
                                                                          width, n_ff_exp, st);
            ce != cudaSuccess)
            return ce;
    }
    return cudaSuccess;
}

}  // namespace basalt::models::mistral5::tp_ex_sparse
