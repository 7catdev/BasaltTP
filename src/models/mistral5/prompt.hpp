// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;
struct TpPrompt;

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 3, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent]. The buffers hold max_pairs pairs (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down = false,
                     const float* rw = nullptr);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks (chunk s holds up to pass_rows(s) rows), each with its own streams and rows (use),
    /// run block by block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in
    /// once a pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    int pass_rows(int s) const { return pass_rows_[(size_t) s]; }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    /// `ldx` (0: K) allows strided FP32 inputs (e.g. K-split lat_up).
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st,
              int64_t ldx = 0);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// A MoE layer's latent rows `lat` [rows][n_latent] rounded to its experts' MXFP8 input planes (lat_planes()).
    void latent(const float* lat, int rows, cudaStream_t st);
    const void* lat_planes() const { return xq_lat_; }
    /// The routed experts of MoE layer `l` on the planes latent() wrote: choices `ids` [rows][k] (expert_products) into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    /// Any peer-card work for layer `l` keeps running in parallel until wait_peer(l, st) before latent_combine_peer.
    void experts(int l, const int32_t* ids, const float* rw, int rows, float* out, cudaStream_t st);
    void wait_peer(int l, cudaStream_t st);
    bool has_peer_sum(int l) const { return (size_t) l < layer_peer_.size() && layer_peer_[(size_t) l] >= 0; }
    const int32_t* ids_main() const { return ids_main_; }
    const float* peer_sum() const { return peer_sum_; }

    /// Pack paired-head SDSA indexer key and query panels into dead prompt scratch (w_->go or w_->upd, zero extra
    /// permanent VRAM). Returns true and sets k_panels/q_panels when rows >= 32 and scratch fits; false otherwise.
    bool prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                            uint32_t*& k_panels, float*& q_panels, cudaStream_t st);
    // TP=2 prefill (prompt_tp2.cpp)
    bool init_tp2(std::string& err);
    void destroy_tp2();
    bool begin_tp2(int rows, bool& windows, std::string& err);
    bool end_tp2(std::string& err);
    bool run_tp2_pass(Session& sess, const int32_t* tokens, int& rows, int64_t pos0,
                      const std::function<bool()>& stop_fn, bool& windows, std::string& err);

private:
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                 cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int l);
    cudaError_t alloc_all();
    bool restore_tier(cudaStream_t st, std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    TpPrompt* tp_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    void* xq_ = nullptr;                             // MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    void* xq_lat_ = nullptr;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    std::vector<int> pass_rows_;
    bool hold_ = false;
    // the copies of one layer in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
    // Peer-resident prefill: each second card with verified P2P runs its own resident experts in parallel with the main card,
    // writing its disjoint (row, slot) outputs straight into the main card's `out` over P2P (0-ULP identical, zero weight copies).
    struct PeerRun {
        int dev = -1;
        int max_rows = 0;               // rows per peer mini-batch (0: inactive, falls back to staging)
        cudaEvent_t done = nullptr;     // on peer device
        void* xq_lat = nullptr;         // MXFP8 latent planes [max_rows][n_latent] on peer
        int32_t* ids = nullptr;         // [max_rows * n_used] on peer
        float* rw = nullptr;            // [max_rows * n_used] on peer
        float* ex_rows = nullptr;       // [max_rows * n_used][n_latent] local HBM on peer
        float* sum = nullptr;           // [max_rows][n_latent] local reduced weighted sum on peer
        ExpertBufs eb;                  // on peer, sized for max_rows * n_used pairs
        const void** up_ptrs = nullptr; // [n_moe * n_expert] on peer
        const void** dn_ptrs = nullptr; // [n_moe * n_expert] on peer
        std::vector<void*> bufs;
    };
    void open_peers(int rows);
    void free_peers();
    std::vector<PeerRun> peer_runs_;    // [peers.size()]
    cudaEvent_t peer_ready_ = nullptr;  // on main device
    int32_t* ids_main_ = nullptr;       // on main device [rows_ * n_used]
    int32_t* ids_peer_ = nullptr;       // on main device [rows_ * n_used]
    float* peer_sum_ = nullptr;         // on main device [rows_][n_latent]
    uint8_t* peer_mask_ = nullptr;      // on main device [n_moe * n_expert]
    std::vector<int> layer_peer_;       // [n_moe] active peer card index for layer l, or -1
};

}  // namespace basalt::models::mistral5
