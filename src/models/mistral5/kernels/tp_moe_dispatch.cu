// src/models/mistral5/kernels/tp_moe_dispatch.cu - a TP=2 decode window's MoE dispatch in one launch
// (tp_moe_route_plan_ring_q8, basalt/models/mistral5/kernels.hpp): the router's top-k, the latent's q8_1 codes, the
// grouped expert plan, the choice log, whether a pair is off the cards, and rank 0's ring to the host.
//
// Every value is the bits of the kernels it replaces: router_select_kernel (src/kernels/cuda/router.cu, the sigmoid
// gate: the same ranks, ties to the lower expert, and the same weight arithmetic a row), native_quantize_q8_1 (q8_1_put),
// moe_plan_kernel<512> (src/kernels/cuda/expert_plan.cu: the same scan, and plan_entries' entries for its one chunk) and
// moe_ring_kernel (moe_ring.cu: the same payload and the same single-round-trip publish).
//
// Block 0 (512 threads, a thread an expert) routes, plans and rings; blocks 1.. quantize the latent, a warp a 32-value
// block, beside it (the codes are the launch's widest work, and they depend on nothing block 0 makes). Block 0 runs every
// row of the window at once: each thread holds its expert's score for every row in registers, warp r finds row r's
// threshold (the k-th largest warp maximum), the candidates at or above it go to row r's list in shared memory, and warp
// r ranks row r's list - a fixed number of barriers for the whole window where router_select_kernel takes four a row.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "q8_1_put.cuh"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kExp = 512;            // experts: a thread each
constexpr int kWarps = kExp / 32;    // the block's warps (and a row's warp maxima)
constexpr int kMaxK = 16;            // slots a row at most
constexpr int kMaxWidth = 1024;      // the latent's width at most
constexpr int kPairWarps = kRows * kMaxK / 32;   // the warps that hold a pair (a thread a pair)
constexpr int kXmIt = kRows * kMaxWidth / kExp;  // a thread's values of the latent at most (the ring's staging)
constexpr size_t kPlanSmem = kExp * sizeof(unsigned long long) + 2 * kExp * sizeof(int32_t) +
                             (size_t) kPairWarps * kExp * sizeof(int32_t);   // blob, count, first, wcnt

// The dynamic shared memory: the router's candidate lists (rows x 512 entries of a score and an expert), then the plan's
// arrays in the same bytes.
size_t dispatch_smem(int rows) { return std::max(kPlanSmem, (size_t) rows * kExp * (sizeof(float) + sizeof(int))); }

__device__ __forceinline__ float sigmoid_gate(float x) { return 1.f / (1.f + expf(-x)); }   // router.cu's score(x, 1)

// Thread 0, after the block's barrier: the payload is out (system-scope relaxed stores), then the system fence, the
// ticket, and one read of it back from host memory - a non-posted read whose completion flushes the posted payload ahead
// of the ring. `stopped` is the abort word, loaded (relaxed) before the payload: its round trip overlaps the payload and
// it is consumed only here, so the publish costs one exposed PCIe round trip.
__device__ __forceinline__ void ring_publish(MoeBell* bell, uint32_t ticket, uint32_t stopped, uint32_t word) {
    __threadfence_system();
    bk::doorbell_store_relaxed(&bell->ticket, ticket);
    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_system);
    const uint32_t back = bk::doorbell_load_acquire(&bell->ticket);
    if (stopped) return;   // released: no ring (moe_merge and the latent merge see abort and take nothing)
    if (back == ticket) bk::doorbell_store_release(&bell->ring, word);
    else bk::doorbell_store_release(&bell->abort, 1u);
}

__global__ void __launch_bounds__(kExp, 1)
tp_moe_dispatch_kernel(const float* rlog, const float* bias, float scale, const float* lat, int rows, int k, int width,
                       int layer, const unsigned long long* tab, const unsigned long long* ring_tab, int32_t* ids, float* rw,
                       int32_t* d_log, Q81* exq, unsigned long long* ex_ptr, int32_t* ex_start, int32_t* ex_ng,
                       int32_t* ex_dst, int32_t* ex_tok, uint8_t* layer_has_cpu, float* x_m, int32_t* ids_m, MoeBell* bell,
                       uint32_t* seq) {
    bk::pdl_wait();
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    if (blockIdx.x > 0) {   // ---- the latent's q8_1 codes (native_quantize_q8_1's bits): a warp a 32-value block
        const int blk = (blockIdx.x - 1) * kWarps + warp;
        if (blk < rows * (width >> 5)) q8_1_put(lat[(size_t) blk * 32 + lane], exq, (int64_t) blk * 32 + lane);
        bk::pdl_launch_dependents();
        return;
    }
    extern __shared__ unsigned long long dyn[];
    __shared__ float wmax[kRows][kWarps];   // each row's warp maxima of the biased scores
    __shared__ float thr[kRows];
    __shared__ int ncand[kRows];
    __shared__ uint8_t rnk[kRows][kExp];    // a chosen expert's rank in its row (0xff: not chosen)
    __shared__ uint8_t offe[kExp];          // the expert is off the cards (ring_tab[e] == 0)
    __shared__ float sel[kRows][kMaxK];     // the chosen experts' unbiased scores, in rank order
    __shared__ int32_t sid[kRows * kMaxK];  // the window's choices
    __shared__ int wsum[kWarps][2];
    __shared__ uint32_t off_rows;           // the rows with a pair off the cards
    const int n = rows * k;

    // Every global load block 0 needs, at once: the thread's expert's logits, bias and table entries.
    const float be = bias ? bias[e] : 0.f;
    const unsigned long long my_blob = tab[e];
    const bool my_off = ring_tab != nullptr && ring_tab[e] == 0ull;
    float s[kRows], b[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) s[r] = r < rows ? rlog[(size_t) r * kExp + e] : 0.f;

    // ---- 1. the router's scores, every row: router_select_token's s and b, then each warp's largest b (four rows at a
    // time, so their shuffles interleave; a row past `rows` is computed and never read)
#pragma unroll
    for (int r0 = 0; r0 < kRows; r0 += 4) {
        if (r0 >= rows) break;
        float m[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + q;
            float sv = sigmoid_gate(s[r]);
            float bv = bias ? sv + be : sv;
            if (isnan(bv)) {
                bv = -INFINITY;
                sv = 0.f;
            }
            s[r] = sv;
            b[r] = r < rows ? bv : -INFINITY;
            m[q] = b[r];
            rnk[r][e] = 0xff;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int q = 0; q < 4; ++q) m[q] = fmaxf(m[q], __shfl_xor_sync(0xffffffffu, m[q], o));
        if (lane == 0)
#pragma unroll
            for (int q = 0; q < 4; ++q) wmax[r0 + q][warp] = m[q];
    }
    if (e < kRows) ncand[e] = 0;
    if (e == 0) off_rows = 0;
    offe[e] = my_off;
    __syncthreads();

    // ---- 1b. warp r: row r's threshold, the k-th largest warp maximum (ties to the lower warp)
    if (warp < rows && lane < kWarps) {
        const float v = wmax[warp][lane];
        int rk = 0;
#pragma unroll
        for (int j = 0; j < kWarps; ++j) rk += (wmax[warp][j] > v) | ((wmax[warp][j] == v) & (j < lane));
        if (rk == k - 1) thr[warp] = v;
    }
    __syncthreads();

    // ---- 1c. the candidates of each row (b at or above its threshold) into its list, in no particular order
    float* lb = reinterpret_cast<float*>(dyn);
    int* le = reinterpret_cast<int*>(lb + (size_t) rows * kExp);
#pragma unroll
    for (int r = 0; r < kRows; ++r)
        if (r < rows && b[r] >= thr[r]) {
            const int i = atomicAdd(&ncand[r], 1);
            lb[r * kExp + i] = b[r];
            le[r * kExp + i] = e;
        }
    __syncthreads();

    // ---- 1d. warp r ranks row r's list: an entry's rank is the entries ahead of it (higher b, or equal and a lower
    // expert); below k it is chosen
    if (warp < rows) {
        const int r = warp, nc = ncand[r];
        const float* L = lb + r * kExp;
        const int* E = le + r * kExp;
        for (int j = lane; j < nc; j += 32) {
            const float bj = L[j];
            const int ej = E[j];
            int rank = 0;
#pragma unroll 4
            for (int i = 0; i < nc; ++i) rank += (L[i] > bj) | ((L[i] == bj) & (E[i] < ej));
            if (rank < k) {
                rnk[r][ej] = (uint8_t) rank;
                sid[r * k + rank] = ej;
                ids[r * k + rank] = ej;
                if (d_log) d_log[r * k + rank] = ej;
            }
        }
    }
    __syncthreads();

    // ---- 1e. the chosen experts' unbiased scores into their slots; the plan's tables (the lists are read: their bytes
    // become the plan's); the rows with a pair off the cards (moe_ring's test, ring_tab[id] == 0)
    uint8_t my_rank[kRows];   // read all, then write (the stores could alias the loads)
#pragma unroll
    for (int r = 0; r < kRows; ++r) my_rank[r] = r < rows ? rnk[r][e] : 0xff;
#pragma unroll
    for (int r = 0; r < kRows; ++r)
        if (my_rank[r] != 0xff) sel[r][my_rank[r]] = s[r];
    unsigned long long* blob = dyn;
    int32_t* count = reinterpret_cast<int32_t*>(blob + kExp);
    int32_t* first = count + kExp;
    int32_t* wcnt = first + kExp;   // [kPairWarps][512]
    blob[e] = my_blob;
    count[e] = 0;
#pragma unroll
    for (int v = 0; v < kPairWarps; ++v) wcnt[v * kExp + e] = 0;
    if (e < n && offe[sid[e]]) atomicOr(&off_rows, 1u << (e / k));
    __syncthreads();

    // ---- 1f. thread r: row r's weights (router_select_token's arithmetic); 3. the plan's counts (moe_plan_kernel<512>)
    if (e < rows) {
        const float* sl = sel[e];
        float* w = rw + (size_t) e * k;
        float v[kMaxK], sum = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j) v[j] = j < k ? sl[j] : 0.f;
#pragma unroll
        for (int j = 0; j < kMaxK; ++j)
            if (j < k) sum += v[j];
        if (isfinite(sum)) {
            const float denom = sum + 1e-20f;
#pragma unroll
            for (int j = 0; j < kMaxK; ++j)
                if (j < k) w[j] = v[j] / denom * scale;
        } else {
            int n_inf = 0;
            for (int j = 0; j < k; ++j) n_inf += isinf(sl[j]);
            if (n_inf > 0) {
                const float w_inf = scale / (float) n_inf;
                for (int j = 0; j < k; ++j) w[j] = isinf(sl[j]) ? w_inf : 0.f;
            } else {
                double dsum = 0.0;
                for (int j = 0; j < k; ++j) dsum += (double) sl[j];
                const double denom = dsum + 1e-20;
                for (int j = 0; j < k; ++j) w[j] = (float) ((double) sl[j] / denom) * scale;
            }
        }
    }
    const int x = e < n ? sid[e] : -1;   // the thread's pair's expert
    if (x >= 0 && blob[x]) atomicAdd(&count[x], 1);
    __syncthreads();
    const int c = count[e];
    int sc = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, sc, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            sc += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[warp][0] = sc;
        wsum[warp][1] = used;
    }
    __syncthreads();
    // the warps before this one: their entries and groups (integer sums, any order)
    int at = lane < warp ? wsum[lane & (kWarps - 1)][0] : 0, g = lane < warp ? wsum[lane & (kWarps - 1)][1] : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        at += __shfl_xor_sync(0xffffffffu, at, o);
        g += __shfl_xor_sync(0xffffffffu, g, o);
    }
    first[e] = at + sc - c;
    if (c > 0) {
        ex_ptr[g + used - 1] = my_blob;
        ex_start[g + used - 1] = at + sc - c;
    }
    if (e == kExp - 1) {   // the totals
        ex_start[g + used] = at + sc;
        ex_start[g + used + 1] = at + sc;
        *ex_ng = g + used;
    }
    // plan_entries (expert_plan.cuh) for its one chunk (n <= 256 pairs, so warps below kPairWarps): a pair takes its
    // expert's first entry plus the pairs before it on that expert, in this warp (match) and in the warps before
    const int xp = x >= 0 && blob[x] ? x : -1;
    const unsigned m = __match_any_sync(0xffffffffu, xp);
    const int lower = __popc(m & ((1u << lane) - 1u));
    if (xp >= 0 && lower == 0) wcnt[warp * kExp + xp] = __popc(m);
    __syncthreads();
    if (xp >= 0) {
        int p = first[xp] + lower;
        for (int v = 0; v < warp; ++v) p += wcnt[v * kExp + xp];
        ex_dst[p] = e;
        ex_tok[p] = e / k;
    }

    // ---- 4, 5. the layer's bit for both ranks' merges, then the dependents may start
    const uint32_t offr = off_rows;
    if (e == 0 && layer_has_cpu) *layer_has_cpu = offr ? 1 : 0;
    bk::pdl_launch_dependents();
    if (!bell || !offr) return;

    // ---- 6. rank 0's ring (moe_ring_kernel's payload and publish): the off rows' values loaded at once, then out
    uint32_t ticket = 0, stopped = 0;
    if (e == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_relaxed(&bell->abort);
    }
    const int nx = rows * width;
    float xv[kXmIt];
#pragma unroll
    for (int it = 0; it < kXmIt; ++it) {
        const int i = e + it * kExp;
        xv[it] = i < nx && (offr >> (i / width) & 1u) ? lat[i] : 0.f;
    }
    if (e < n) cuda::atomic_ref<int32_t, cuda::thread_scope_system>(ids_m[e]).store(sid[e], cuda::memory_order_relaxed);
#pragma unroll
    for (int it = 0; it < kXmIt; ++it) {
        const int i = e + it * kExp;
        if (i < nx && (offr >> (i / width) & 1u))
            cuda::atomic_ref<float, cuda::thread_scope_system>(x_m[i]).store(xv[it], cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (e == 0) ring_publish(bell, ticket, stopped, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

}  // namespace

void tp_moe_route_plan_ring_q8(const float* rlog, const float* bias, float weight_scale, const float* lat, int rows,
                               int k, int width, int layer, const unsigned long long* tab,
                               const unsigned long long* ring_tab, int32_t* ids, float* rw, int32_t* d_log, void* exq,
                               unsigned long long* ex_ptr, int32_t* ex_start, int32_t* ex_ng, int32_t* ex_dst,
                               int32_t* ex_tok, uint8_t* layer_has_cpu, float* x_m, int32_t* ids_m, MoeBell* bell,
                               uint32_t* seq, void* stream) {
    {   // once a device: the 16-row lists with the static arrays pass the default 48 KiB. A call with rows == 0 (any
        // other argument) does this alone and launches nothing: the warm-up before a graph capture (model_tp2.cpp)
        static std::atomic<uint64_t> wide{0};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
        if (!(wide.load(std::memory_order_acquire) >> dev & 1ull)) {
            if (cudaFuncSetAttribute(tp_moe_dispatch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int) dispatch_smem(kRows)) != cudaSuccess)
                throw std::runtime_error("mistral5 tp_moe_route_plan_ring_q8: the 16-row lists' shared memory");
            wide.fetch_or(1ull << dev, std::memory_order_acq_rel);
        }
    }
    if (rows <= 0) return;
    if (rows > kRows || k < 1 || k > kMaxK || width <= 0 || width > kMaxWidth || width % 32 || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 tp_moe_route_plan_ring_q8: rows <= 16, k in [1, 16], width a multiple of 32 "
                                 "up to 1024, layer < 256");
    if (!rlog || !lat || !tab || !ids || !rw || !exq || !ex_ptr || !ex_start || !ex_ng || !ex_dst || !ex_tok)
        throw std::runtime_error("mistral5 tp_moe_route_plan_ring_q8: a null buffer");
    if (bell && (!ring_tab || !x_m || !ids_m || !seq))
        throw std::runtime_error("mistral5 tp_moe_route_plan_ring_q8: the ring needs ring_tab, x_m, ids_m and seq");
    const size_t smem = dispatch_smem(rows);
    const int qblocks = (rows * (width >> 5) + kWarps - 1) / kWarps;   // the quantizing blocks
    bk::launch_pdl(tp_moe_dispatch_kernel, dim3(1 + qblocks), dim3(kExp), smem, (cudaStream_t) stream, rlog, bias,
                   weight_scale, lat, rows, k, width, layer, tab, ring_tab, ids, rw, d_log, static_cast<Q81*>(exq), ex_ptr,
                   ex_start, ex_ng, ex_dst, ex_tok, layer_has_cpu, x_m, ids_m, bell, seq);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 tp_moe_route_plan_ring_q8: ") + cudaGetErrorString(err));
}

}  // namespace basalt::models::mistral5
