// src/models/mistral5/tp_worker.hpp - dedicated CUDA Rank 1 worker thread and 2-rank launch barrier for Mistral 5 TP=2.
//
// All CUDA operations on dev1 (allocations, table uploads, graph capture/launch, promotion copy waits, sync) execute on
// TpWorker's persistent thread so dev1's CUDA context stays pinned to one thread and Rank 0 / Rank 1 launch in parallel.
#pragma once

#include "basalt/platform/compiler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace basalt::models::mistral5 {

class TpWorker {
public:
    TpWorker() = default;
    ~TpWorker() { stop(); }
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    bool start_thread(int dev, std::string& err) {
        stop();
        dev_ = dev;
        stop_ = false;
        has_job_ = false;
        busy_ = false;
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool init_done = false;
        cudaError_t init_err = cudaSuccess;
        th_ = std::thread([this, &init_mu, &init_cv, &init_done, &init_err] {
            const cudaError_t ce = cudaSetDevice(dev_);
            {
                std::lock_guard<std::mutex> lk(init_mu);
                init_err = ce;
                init_done = true;
            }
            init_cv.notify_one();
            if (ce != cudaSuccess) return;
            for (;;) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [this] { return stop_ || has_job_; });
                    if (stop_ && !has_job_) return;
                    fn = std::move(job_);
                    has_job_ = false;
                }
                if (fn) fn();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    busy_ = false;
                }
                done_cv_.notify_all();
            }
        });
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return init_done; });
        if (init_err != cudaSuccess) {
            if (th_.joinable()) th_.join();
            err = std::string("TP=2 worker cudaSetDevice(") + std::to_string(dev) +
                  ") failed: " + cudaGetErrorString(init_err);
            return false;
        }
        return true;
    }

    void stop() {
        if (!th_.joinable()) return;
        join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        th_.join();
    }

    int device() const { return dev_; }
    bool active() const { return th_.joinable(); }

    void launch(std::function<void()> fn) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this] { return !busy_; });
            job_ = std::move(fn);
            has_job_ = true;
            busy_ = true;
        }
        cv_.notify_one();
    }

    void join() {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return !busy_; });
    }

    void run(std::function<void()> fn) {
        launch(std::move(fn));
        join();
    }

    template <class F0, class F1>
    void run_pair(F0&& f0, F1&& f1) {
        launch(std::forward<F1>(f1));
        f0();
        join();
    }

private:
    int dev_ = -1;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void()> job_;
    bool has_job_ = false;
    bool busy_ = false;
    bool stop_ = false;
};

/// Two-rank low-latency host barrier placed right before paired GPU graph/window launches so neither rank
/// spins inside its first GPU all-reduce while the peer is still doing host preparation.
struct TpLaunchGate {
    alignas(64) std::atomic<uint64_t> rank_ep[2] = {{0}, {0}};
    alignas(64) std::atomic<uint32_t> aborted{0};
    uint64_t host_ep[2] = {0, 0};

    bool arrive(int rank) {
        const uint64_t ep = ++host_ep[rank];
        rank_ep[rank].store(ep, std::memory_order_release);
        const int peer = 1 - rank;
        while (rank_ep[peer].load(std::memory_order_acquire) < ep) {
            if (aborted.load(std::memory_order_acquire) != 0u) return false;
            platform::cpu_relax();
        }
        return aborted.load(std::memory_order_acquire) == 0u;
    }

    void abort() { aborted.store(1u, std::memory_order_release); }

    void reset() {
        rank_ep[0].store(0, std::memory_order_relaxed);
        rank_ep[1].store(0, std::memory_order_relaxed);
        host_ep[0] = host_ep[1] = 0;
        aborted.store(0u, std::memory_order_release);
    }
};

}  // namespace basalt::models::mistral5
