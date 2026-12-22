// src/models/deepseek41/tp_experts_cpu.hpp - the CPU batches of one layer's misses for the TP=2 expert store
// (tp_experts.cpp): which pairs of a window the CPU owns, their quantized activations, and the pool's jobs.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/tp_experts_bus.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::ds_tp_detail {

struct CpuMissBatch {
    int n_expert = 0, top_k = 0;
    size_t width = 0, act_stride = 0;
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> miss;             // the pairs left to compute
    bool running = false;                  // `jobs` are with the pool's workers: they and `acts` stay as they are

    CpuMissBatch() = default;
    CpuMissBatch(const CpuMissBatch&) = delete;
    CpuMissBatch& operator=(const CpuMissBatch&) = delete;
    ~CpuMissBatch() { platform::free_aligned(acts_); }

    void open(int experts, int k, int n_embd, size_t stride) {
        n_expert = experts, top_k = k, width = (size_t) n_embd, act_stride = stride;
        job_of_.assign((size_t) experts, -1);
    }

    /// The pairs of `ids` [T * top_k] whose expert the CPU owns (`own`: the layer's owners), into `miss`, with room for
    /// their rows' activations. False with `why` when a pick is out of range or the memory is not there.
    bool take(const uint8_t* own, const float* x, const int32_t* ids, int T, float* out, std::string& why) {
        miss.clear();
        for (int32_t i = 0; i < T * top_k; ++i) {
            const int32_t e = ids[i];
            if (e < 0) continue;
            if (e >= n_expert) return why = "picked expert " + std::to_string(e), false;
            if (own[e] == kDsOwnerCpu) miss.push_back(i);
        }
        if (miss.empty()) return true;
        x_ = x, ids_ = ids, out_ = out, rows_ = miss.back() / top_k + 1;
        if (rows_ > act_rows_) {
            platform::free_aligned(acts_);
            act_rows_ = 0;
            acts_ = (uint8_t*) platform::alloc_aligned(act_stride * (size_t) rows_, 64);
            if (!acts_) return why = "cannot allocate the CPU activations of " + std::to_string(rows_) + " rows", false;
            act_rows_ = rows_;
        }
        return true;
    }

    /// The next of the misses one batch can hold, as `jobs`; the others stay in `miss`. `fmt`: the layer's experts' formats,
    /// `host(e)`: expert e's blob in RAM.
    template <class Host>
    const kernels::cpu::NativeFmt& next(const kernels::cpu::NativeFmt* fmt, Host&& host) {
        const kernels::cpu::NativeFmt& f = fmt[ids_[miss.front()]];
        quant_.assign((size_t) rows_, 0);
        jobs.clear();
        size_t later = 0;
        for (const int32_t p : miss) {
            const int e = ids_[p], t = p / top_k;
            const kernels::cpu::NativeFmt& fe = fmt[e];
            if (fe.gu_act != f.gu_act || exl3_family(fe.gu_type) != exl3_family(f.gu_type)) {
                miss[later++] = p;
                continue;
            }
            uint8_t* act = acts_ + (size_t) t * act_stride;
            if (!quant_[(size_t) t]) kernels::cpu::native_quant_act(f, x_ + (size_t) t * width, act), quant_[(size_t) t] = 1;
            int32_t& j = job_of_[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == kernels::cpu::MAXT) {
                j = (int32_t) jobs.size();
                jobs.emplace_back();
                jobs.back().blob = host(e);
                jobs.back().fmt = &fe;
            }
            kernels::cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = act;
            job.out[job.nt++] = out_ + (size_t) p * width;
        }
        miss.resize(later);
        std::fill(job_of_.begin(), job_of_.end(), -1);
        return f;
    }

private:
    const float* x_ = nullptr;
    const int32_t* ids_ = nullptr;
    float* out_ = nullptr;
    int rows_ = 0, act_rows_ = 0;
    uint8_t* acts_ = nullptr;
    std::vector<int32_t> job_of_;          // [e] the job that still takes rows of expert e
    std::vector<uint8_t> quant_;           // [row] its activation is ready for the batch
};

}  // namespace basalt::models::deepseek41::ds_tp_detail
