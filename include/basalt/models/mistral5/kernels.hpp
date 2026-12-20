// include/basalt/models/mistral5/kernels.hpp - the Mistral 5 kernels: the wide residual (three fp32 streams, each block
// reading a sigmoid-weighted sum of them and writing its update back with a retention), the gated DeltaProduct mixer
// (causal convolution, three Householder steps a token over an fp32 state, the gated group norm), the sparse MQA (cache
// rows, the FP8 indexer, its top-k, the attention over the chosen keys) and the glue between the products.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them: the kernels that
// run a window's rows and a prompt chunk's rows are the same, and each row reduces in its own fixed order. `stream` may be
// null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct TpSync;
}

namespace basalt::models::mistral5 {

constexpr int kRows = 16;            ///< rows of a decode window
constexpr int kBatchCap = 128;       ///< rows of a batch window (every running slot's window side by side) at most
constexpr int kStreams = 3;          ///< residual streams
constexpr int kSdsaHeadDim = 256;    ///< the sparse attention's head width (keys and values)
constexpr int kSdsaMaxHeads = 16;    ///< its query heads
constexpr int kIdxDim = 128;         ///< the indexer's head width
constexpr int kIdxMaxHeads = 8;      ///< its heads at most
constexpr int kGdpK = 128;           ///< the DeltaProduct's key width
constexpr int kGdpV = 64;            ///< its value width
constexpr int kGdpMaxN = 4;          ///< its Householder steps a token at most

// ---- the wide residual ------------------------------------------------------------------------------------------------

/// streams[r][s] = bf16 table[tokens[r]] widened, for every stream s (the table may be mapped host memory).
void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream);
/// out[r] = bf16 table[tokens[r]] widened.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);
/// streams[r][s] = x[r] for every stream s.
void replicate_streams(const float* x, int rows, int width, float* streams, void* stream);
/// A read of the streams through a norm: out[r] = rms(sum_s sigmoid(logit[s]) streams[r][s]) * norm, and with `out_q`
/// its q8_1 codes (the bits of basalt::kernels::native_quantize_q8_1 of out). With `out_bf16` (prompt path), also writes
/// BF16 values directly so callers skip a separate to_bf16 pass.
struct StreamRead {
    const float* logit = nullptr;
    const float* norm = nullptr;
    float* out = nullptr;
    void* out_q = nullptr;
    uint16_t* out_bf16 = nullptr;
};
/// A sublayer's write, then up to two reads: with `write`, streams[r][s] = streams[r][s] (1 - max_forget
/// sigmoid(-retain[s])) + 2 sigmoid(write[s]) (update[r] + update2[r]) (update2 may be null); then reads[0..n_reads)
/// of the streams as written. Rows of up to 4,096 values, a multiple of 32.
void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);
/// Same as stream_step for prompt chunks, reading update directly from split BF16 halves [rows][width/2] (zero D2D unpack).
void stream_step_bf16_halves(float* streams, const uint16_t* u_lo, const uint16_t* u_hi, const float* write,
                             const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps,
                             int rows, int width, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// y = relu(cap tanh(x / cap))^2 over n values (the squared ReLU of the dense MLP and the shared expert).
void relu2(const float* x, float* y, int64_t n, float cap, void* stream);
/// relu2 and the q8_1 codes of y in `yq` (the bits of basalt::kernels::native_quantize_q8_1 of y); n a multiple of 32.
/// `y` may be null to skip writing FP32 outputs when only `yq` is consumed.
void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream);
/// out[r] = rms(sum_j w[r][j] e[r * k + j]) * norm (j in slot order): the routed experts' latent sum through its norm.
void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream);
/// Same as latent_combine, skipping pairs where ids_main[r * k + j] < 0 and adding peer_sum[r] before RMSNorm.
void latent_combine_peer(const float* e, const float* w, const int32_t* ids_main, const float* peer_sum, int rows, int k,
                         int width, const float* norm, float eps, float* out, void* stream);
/// Peer card weighted latent sum: out[r] = sum_{j: ids_peer[r * k + j] >= 0} w[r][j] * e[r * k + j].
void latent_peer_sum(const float* e, const float* w, const int32_t* ids_peer, int rows, int k, int width, float* out,
                     void* stream);
/// Split routed expert ids [n] by on_peer [n_expert] (0 = main card, non-zero = peer card): ids_main holds main ids (-1
/// for peer), ids_peer holds peer ids (-1 for main).
void split_peer_ids(const int32_t* ids, const uint8_t* on_peer, int32_t* ids_main, int32_t* ids_peer, int n, void* stream);
/// y = a + b over n values.
void add(const float* a, const float* b, float* y, int64_t n, void* stream);
/// lo[i] = bf16(x[i] - hi[i]) in place over hi[i] = bf16(x[i]): x's BF16 split hi + lo (about 16 significant bits), for
/// products of FP32 rows on the BF16 tensor cores at near-FP32 precision.
void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream);
/// out[r] = [rms(e[r]) * we | rms(h[r]) * wh]: the MTP block's input before its projection (e, h of `width` values).
void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream);

// ---- the experts off the card: a decode window's hand-off to the host through mapped memory

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};
constexpr int kMoePairs = kRows * 16;   ///< a session window's (row, slot) pairs at most (a batch window's: rows x 16)
/// `rows` at most kBatchCap, rows * k at most 16 * kBatchCap. When a pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to ids_m and the
/// experts' inputs x[r] of the rows with such a pair to x_m (width floats each, mapped), then the ticket and the ring.
/// `peer_only`: the ring asks for the second card's pairs alone (a drafter's layer, whose table marks only those).
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only = false);
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`. With
/// `warm`, while some pair waits on the host, more blocks pull `warm_bytes` from `warm` into L2 (the next weights to read).
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm = nullptr,
               size_t warm_bytes = 0);
/// Fused single-CTA TP=2 MoE decode dispatch (rows <= kRows, n_expert == 512, k <= 16, width <= 1024, width % 32 == 0),
/// one launch with the bits of router_select (sigmoid gate) + native_quantize_q8_1 + moe_plan + the choice log + moe_ring:
///   1. top-k over `rlog` [rows][512] + `bias` [512] (may be null) -> `ids`, `rw` [rows][k] (and `d_log`, if not null);
///   2. `lat` [rows][width] -> `exq` (q8_1 blocks);
///   3. the grouped plan (`ex_ptr`, `ex_start`, `ex_ng`, `ex_dst`, `ex_tok`) of `ids` over the card's `tab` [512];
///   4. `*layer_has_cpu` (if not null) = 1 when some pair has ring_tab[id] == 0 (ring_tab may be null: 0), the same on
///      both ranks when both pass the same table;
///   5. its dependents may launch before 6 (pdl_launch_dependents);
///   6. with `bell` (rank 0) and a pair off the cards: moe_ring's hand-off of `ids_m`, `x_m` (the rows with such a pair),
///      the ticket and the ring (one PCIe round trip: the ticket's read-back).
void tp_moe_route_plan_ring_q8(const float* rlog, const float* bias, float weight_scale, const float* lat, int rows,
                               int k, int width, int layer, const unsigned long long* tab,
                               const unsigned long long* ring_tab, int32_t* ids, float* rw, int32_t* d_log, void* exq,
                               unsigned long long* ex_ptr, int32_t* ex_start, int32_t* ex_ng, int32_t* ex_dst,
                               int32_t* ex_tok, uint8_t* layer_has_cpu, float* x_m, int32_t* ids_m, MoeBell* bell,
                               uint32_t* seq, void* stream);

// ---- the gated DeltaProduct ---------------------------------------------------------------------------------------------

/// The shapes of one DeltaProduct layer.
struct GdpShape {
    int heads = 24, n = 3;    ///< heads, Householder steps a token
    int conv = 4;             ///< the causal convolution's taps
    int q_cols() const { return heads * kGdpK; }
    int k_cols() const { return heads * n * kGdpK; }
    int v_cols() const { return heads * n * kGdpV; }
    int conv_cols() const { return q_cols() + k_cols() + v_cols(); }
    int out_cols() const { return heads * kGdpV; }
    int rec_n() const { return 16; }   ///< floats of a head's prompt record of a row: its decay, betas and inner products (gdp_gram), at most 15
};
/// The causal depthwise convolution of the projection's first conv_cols() columns (row r at proj + r * ld) and SiLU,
/// into out [rows][conv_cols]: each channel over its last `conv` inputs, the ones before the call from `state`
/// ([conv - 1][conv_cols], oldest first, left as it is). w is [conv_cols][conv]. With `in_copy`, the rows' inputs are
/// also copied there ([rows][conv_cols]).
void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream);
/// The convolution states of `layers` layers (`in_stride` floats apart in `in`, conv_cols() rows of `ld` floats; the states
/// one after another) moved on by `rows` inputs.
void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream);
/// The rows' scan inputs made ready in place: in `conv` (gdp_conv's output) each head's q and each step's k L2-normed (a
/// 1e-6 floor under the squared norm); in `ab` (rows `ld_ab` apart) the decay input of head h to its decay
/// exp(-exp(a_log[h]) softplus(ab[r][h] + dt_bias[h])) and the
/// step inputs ab[r][heads + h * n + j] to their betas sigmoid(.). Run once a row, before any scan of it.
void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream);
/// gdp_conv (with `in_copy`) and gdp_prep of the rows in one launch, the same bits.
void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream);
/// The recurrence over the call's rows in order from `state` (fp32 [heads][kGdpV][kGdpK]), the state after the last row
/// into `state_out` (it may be `state`): each row decays the state by its decay, then for each step j moves it toward v_j
/// along k_j by beta_j; the row's output is state . q / sqrt(kGdpK) into out [rows][heads][kGdpV] (null: none). conv and
/// ab as gdp_prep leaves them.
void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream);
/// A prompt slice's records for gdp_scan_prompt: per row and head the decay, the betas, the inner products k_i . k_j (i < j,
/// pair order (0,1), (0,2) .. (n-2,n-1)) and k_j . q of the rows gdp_prep left in `conv`, in 16 floats at
/// ab + r * ld_ab + heads * (1 + n) + h * rec_n (ld_ab at least heads * (1 + n + rec_n), a multiple of 4).
void gdp_gram(const float* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream);
/// gdp_scan of a prompt slice from the inner products gdp_gram wrote: the same recurrence, each row's dots with the state
/// reduced together in one pass and the steps' coupling from the inner products, so a row costs one reduction chain rather
/// than one a step (the sums associate differently from gdp_scan's).
void gdp_scan_prompt(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream);
/// A batch window's segment: its rows (row0 .. row0 + rows of the window) and its session's DeltaProduct buffers (layer 0's;
/// GdpOff adds a layer's offset, the same for every session).
struct GdpSeg {
    const float* conv_state = nullptr;   // the convolution histories
    float *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;   // the window's records
    const float* state = nullptr;        // the kept states
    float* state_win = nullptr;          // the window's final states
    int row0 = 0, rows = 0;
};
struct GdpOff {
    int64_t conv_state = 0, rec = 0, ab = 0, state = 0;
};
/// gdp_conv_prep of a batch window's `rows` rows (proj and ab_in the window's rows), each segment's on its session's
/// history into its records (the prepared decays and betas into rec_ab): each row the bits of its own window's.
void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream);
/// gdp_scan of each segment's records from its kept state into its window's state, its rows' outputs into out at row0.
void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream);
/// y[r][h] = rms(x[r][h] * silu(gate[r][h])) * w[h] per head of kGdpV values (the gated group norm, eps); gate rows `ld`
/// apart. With `yq`, also y's q8_1 codes (the bits of basalt::kernels::native_quantize_q8_1 of y).
void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream);

// ---- the sparse MQA ---------------------------------------------------------------------------------------------------

/// A cache row's format: the release's FP8 (E4M3 codes, a power-of-two scale per 128 values), int8 (an absmax/127 scale per
/// 128 values), or BF16 (the MTP block's).
enum class KvFmt : int { Fp8 = 0, Int8 = 1, Bf16 = 2 };
/// Bytes of one cached position: key then value, 256 values each, then 4 fp32 scales (key's two, value's two) unless BF16.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::Bf16 ? 4 * (size_t) kSdsaHeadDim : 2 * (size_t) kSdsaHeadDim + 16; }
/// Bytes of one indexer key: 128 E4M3 codes and an fp32 power-of-two scale.
constexpr size_t kIdxRowBytes = kIdxDim + 4;

/// One SDSA layer's caches: rows by position.
struct SdsaCache {
    uint8_t* kv = nullptr;       ///< position p's row at kv + p * kv_stride()
    uint8_t* idx = nullptr;      ///< position p's indexer key at idx + p * idx_stride()
    KvFmt fmt = KvFmt::Fp8;
    /// The cell stride: a position's cells of every cache side by side in one range (core::PooledKv::add_cells), each
    /// cache's rows `cs` bytes apart; 0: each cache's rows packed on their own.
    int64_t cs = 0;
};
constexpr int64_t kv_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kv_row_bytes(c.fmt); }
constexpr int64_t idx_stride(const SdsaCache& c) { return c.cs ? c.cs : (int64_t) kIdxRowBytes; }

/// The rows' keys and values (k, v: 256 values each at row r * ld) into their positions' cache rows.
void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream);

/// The indexer's inputs of the rows: k = layernorm(kw[r][0..128)) (weights, biases, eps) to the positions' indexer rows;
/// q (rows of `heads` x kIdxDim, from the q product) rounded per (row, head) to E4M3 with a power-of-two scale into qf
/// [rows][heads][kIdxDim] (the codes' values), and the head weights qw[r][h] = kw[r][kIdxDim + h] * scale(r, h) *
/// head_scale. kw rows `ld_kw` apart.
void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream);
/// Each row's scores over keys 0..pos[r]: sum_h qw[r][h] relu(qf[r][h] . key) * key scale, into scores [rows][ld].
/// Only rows whose pos[r] + 1 exceeds top_k are scored. `max_keys` bounds pos[r] + 1 (the grid).
void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream);
/// Each scored row's top_k keys (the larger score first; the lower position wins a tie) into sel [rows][top_k], in
/// position order; a row with at most top_k keys takes keys 0..pos[r]. `max_keys` bounds pos[r] + 1. A long row among few
/// is selected in two stages over several blocks, with the same result as one block.
void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream);
/// Bytes of scratch for idx_topk with at most `rows` rows and `max_keys` keys: the candidates of a long row split over blocks.
size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys);
/// Bytes of attention scratch for `rows` rows attending to at most top_k of at most `max_keys` keys.
size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys);
/// Each row's attention over its keys (sel's top_k when pos[r] + 1 > top_k, else 0..pos[r]): q [rows][heads][256] at
/// `ld_q` floats a row, scores q . k * scale, softmax in fp32, into out [rows][heads][256]. The keys go in fixed chunks,
/// each a block, merged in order by a second kernel. With `row_kv` (device [rows]) row r reads its keys and values at
/// row_kv[r] (c's format and stride), not at c.kv: the rows of several conversations in one launch, each as alone.
void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv = nullptr);
/// sdsa_attend writing its output directly as q8_1 blocks into out_q8 (bit-identical to native_quantize_q8_1 of out).
void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv = nullptr);
/// The same attention for a prompt chunk's rows: a block per row over all its keys in one online softmax (the same tiles,
/// no chunk split), no scratch.
void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream);

// ---- [vision] the image encoder's glue (its products run on cuBLAS). Rows are patches in raster order of the patch grid.

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
/// The fused q|k|v product [rows][3 * heads * hd] to BF16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Softmax of each of `rows` rows of n fp32 scores to BF16 probabilities.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
/// silu(gu[r][0..f)) * gu[r][f..2f) to BF16 [rows][f].
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);

// ---- 2-GPU tensor parallelism (src/models/mistral5/kernels/tp_ops.cu) -------------------------------------------------

/// Gather `n_rows` MXFP8 rows (`row_bytes` each) from vocab-sharded head halves `h0` ([0, r0)) and `h1` ([r0, V)) into
/// `dst[0..n_rows)`. Both pointers must be device-accessible from the stream's device (e.g. UVA P2P). `striped_128`:
/// the halves hold striped 128-row blocks (basalt::kernels::tp_head_stripe_rank / tp_head_stripe_local), r0 unused.
void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, int64_t row_bytes, const int32_t* ids,
                     int64_t n_rows, uint8_t* dst, void* stream, bool striped_128 = false);

/// Masked weighted latent sum: out[r][c] = sum_{j=0..k-1 : ids[r*k+j] >= 0 && (!own_mask || own_mask[ids[r*k+j]] != 0)}
/// w[r*k+j] * e[(r*k+j)*width + c] in slot order. Skipped slots in `e` are never read.
void latent_masked_sum(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask, int rows, int k,
                       int width, float* out, void* stream);

/// Fused TP=2 MoE latent combine + deterministic 2-GPU FP32 all-reduce + RMSNorm:
/// computes each rank's masked weighted latent partial, exchanges [rows][width] over `sync`, sums `rank0 + rank1`
/// deterministically, applies RMSNorm * `norm` (eps), and writes `out [rows][width]`. Graph-capture & PDL safe.
void tp_latent_combine_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                      int rows, int k, int width, const float* norm, float eps, float* out,
                                      const basalt::kernels::TpSync& sync, void* stream);

/// Same as `tp_latent_combine_allreduce_norm`, with optional fused Rank 0 CPU doorbell wait + host-row merge
/// (when `bell != nullptr`, any slot with `ring_tab[id] == 0` waits on `bell->done` and reads `host_rows` via `.cv`,
/// eliminating the separate `moe_merge` kernel launch and intermediate global copy). With `skip_if_zero`, both ranks
/// skip the whole exchange (no epoch) when the device byte is 0: the latent already went out with the attention's
/// all-reduce (tp_ar_attn_moe_stream_step); the fused path only (rows * width within the inbox, width <= 4096).
void tp_latent_merge_allreduce_norm(const float* e, const float* w, const int32_t* ids, const uint8_t* own_mask,
                                    int rows, int k, int width, const float* norm, float eps, float* out,
                                    const unsigned long long* ring_tab, const float* host_rows, MoeBell* bell,
                                    const uint32_t* seq, const basalt::kernels::TpSync& sync, void* stream,
                                    const void* pf_ptr = nullptr, size_t pf_bytes = 0,
                                    const uint8_t* skip_if_zero = nullptr);

/// Broadcasts `n` (1..128) device `int32_t` from Rank 0 (`val[0..n)`) to Rank 1 (`val[0..n)`) over `sync`'s 4-slot ring
/// in one exchange (a verify window's picks to Rank 1's MTP rows).
void tp_broadcast_i32(int32_t* val, const basalt::kernels::TpSync& sync, void* stream, int n = 1);

/// A verify window's accepted row by exact match: *a_out = the first row r < rows - 1 with pick[r] != tok[r + 1], else
/// rows - 1; out [width] = h's row *a_out ([rows][width]). One block; graph-capture & PDL safe.
void tp_accept_row(const int32_t* pick, const int32_t* tok, int rows, const float* h, int width, float* out,
                   int32_t* a_out, void* stream);

/// Fused TP=2 FP32 all-reduce (+ optional elementwise add of `update2`) + 3-stream residual update + RMSNorm reads
/// (+ optional fused Q8_1 quantization). Replaces `tp_allreduce_f32`/`tp_add_allreduce_f32` + `stream_step` in one
/// launch with zero intermediate `update` global round-trip and stream loads overlapped behind P2P flight time.
void tp_ar_stream_step(float* streams, const float* update, const float* update2, const float* write,
                       const float* retain, float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                       int width, const basalt::kernels::TpSync& sync, void* stream,
                       const void* pf_ptr = nullptr, size_t pf_bytes = 0);

/// D3, the decode fusions (session_tp2.cpp): the up projection's fused ReLU^2 q8_1 epilogue
/// (basalt::kernels::native_mxfp8_mmvq_relu2_q8_1) unless BASALT_M5_TP_NO_D3=1 (read once).
bool tp_d3_enabled();
/// D3's producer-fused all-reduce, opt-in: BASALT_M5_TP_D3=1 (read once; and not BASALT_M5_TP_NO_D3=1). Off by default:
/// on 2 x RTX 5070 Ti over P2P the producer's per-block system fence and small BF16 runs cost more than the fused
/// exchange saves (tp_ops_test BASALT_BENCH_AR=1: 7-14% slower a GEMV + all-reduce pair at 1..9 rows).
bool tp_ar_d3_push_on();
/// Whether tp_ar_stream_step's exchange of these rows and reads over `sync` may be split into a producer GEMV that
/// pushes its BF16 wire itself (basalt::kernels::native_mxfp8_mmvq_tp_push, bf16_gemv_fp32_mmvf_add_tp_push) and
/// tp_ar_stream_step_consume: tp_ar_d3_push_on, a P2P pair on the BF16 wire (tp_dec_ar_wire_mode: no fp32 or fp8 pin
/// or BASALT_M5_TP_DEC_AR), 1..16 rows, tp_ar_stream_step's fused shape (width % 128 == 0 up to 4096, rows x width
/// within the inbox) and FP32 reads only. Both ranks get the same answer.
bool tp_ar_d3_ok(int rows, int width, const StreamRead* reads, int n_reads, const basalt::kernels::TpSync& sync);
/// tp_ar_stream_step's consumer half after such a producer: `update_bf16` holds this rank's [rows][width] BF16 partial
/// (the producer's local copy), the peer's is in this rank's inbox; no push, no signal, just the wait, the rank-0-first
/// sum, the stream step and the reads: the bits of tp_ar_stream_step on the BF16 wire fed the producer's FP32 output
/// (both ranks the same). Requires tp_ar_d3_ok's shape (not its switch: the tests run it either way).
void tp_ar_stream_step_consume(float* streams, const uint16_t* update_bf16, const float* write, const float* retain,
                               float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width,
                               const basalt::kernels::TpSync& sync, void* stream, const void* pf_ptr = nullptr,
                               size_t pf_bytes = 0);

/// tp_ar_stream_step (no update2) with the MoE latent's all-reduce in the same exchange when `layer_has_cpu` is null or
/// its device byte is 0: the slot carries [update (the BASALT_M5_TP_DEC_AR wire) | the masked weighted latent sum of
/// tp_latent_combine_allreduce_norm, FP32], and `lat_out` [rows][lat_width] = rms_norm(lat_r0 + lat_r1) * lat_norm, the
/// bits of tp_latent_combine_allreduce_norm. When the byte is not 0 only `update` goes and `lat_out` is untouched (then
/// tp_latent_merge_allreduce_norm(..., skip_if_zero = layer_has_cpu) does the latent). Both ranks must read the same
/// byte. Graph-capture & PDL safe; both ranks write the same bits.
void tp_ar_attn_moe_stream_step(float* streams, const float* update, const float* write, const float* retain,
                                float max_forget, const StreamRead* reads, int n_reads, float eps, int rows,
                                int width, const float* ex_rows, const float* rw, const int32_t* ids,
                                const uint8_t* own_mask, int k, int lat_width, const float* lat_norm, float* lat_out,
                                const uint8_t* layer_has_cpu, const basalt::kernels::TpSync& sync, void* stream);

/// Batched multi-layer DeltaProduct state settle scan: updates `state[l]` in place over `rows` recorded steps for all
/// `n_layers` GDP layers in one launch (replaces the 32-launch loop in `settle_tp2` when drafts reject).
void gdp_scan_layers(const float* rec_conv, int64_t conv_layer_stride, const float* rec_ab, int64_t ab_layer_stride,
                     int64_t ld_ab, float* state, int64_t state_layer_stride, int n_layers, int rows,
                     const GdpShape& s, void* stream);

/// Fused elementwise add + deterministic 2-GPU FP32 all-reduce:
/// `out[i] = (a_r0[i] + b_r0[i]) + (a_r1[i] + b_r1[i])`, in-place safe (`out` may alias `a` or `b`). `n_elems % 4 == 0`.
void tp_add_allreduce_f32(const float* a, const float* b, float* out, int n_elems,
                          const basalt::kernels::TpSync& sync, void* stream);

/// Fused MTP step all-reduce: exchanges `sdsa_partial` [rows][width_e] and masked MoE latent partial [rows][width_l] in
/// one epoch (`width_e + width_l <= 4096`; rows > 1: a CTA per row, rows * (width_e + width_l) within the inbox),
/// writing `res_out = x_in + (sdsa_r0 + sdsa_r1)` and `lat_out = rms_norm(lat_r0 + lat_r1, lat_norm, eps)` per row, each
/// row's bits those of a 1-row call. Graph-capture & PDL safe.
void tp_mtp_sdsa_moe_ar(const float* x_in, const float* sdsa_partial, float* res_out, const float* ex_rows,
                        const float* rw, const int32_t* ids, const uint8_t* own_mask, int k, int width_e, int width_l,
                        const float* lat_norm, float eps, float* lat_out, const basalt::kernels::TpSync& sync,
                        void* stream, int rows = 1);

/// Strided FP32->BF16 conversion for K-split prefill GEMMs: y[r * cols + c] = bf16(x[r * ldx + c]).
void f32_to_bf16_strided(const float* x, int64_t ldx, uint16_t* y, int rows, int64_t cols, void* stream);

/// Bulk BF16->FP32 conversion: y[i] = float(x[i]).
void bf16_to_f32_bulk(const uint16_t* x, float* y, int64_t n, void* stream);

/// RMSNorm over split BF16 halves `lo`/`hi` (`rows` x `width`), writing rank's `width/2` half directly as BF16.
void rms_norm_bf16_halves_kshard(const uint16_t* lo, const uint16_t* hi, const float* norm, int rows, int width,
                                 int rank, float eps, uint16_t* out_bf16, void* stream);

/// 2-GPU P2P reduction of sharded draft-head `MxScreenPartial` (16 bytes per rank) into identical `(out_id, out_prob)`
/// on both ranks over `sync`'s 4-slot ring. Graph-capture & PDL safe.
void tp_draft_screen_reduce(const void* local_partial, int32_t* out_id, float* out_prob,
                            const basalt::kernels::TpSync& sync, void* stream);

/// SM-balanced TP=2 DeltaProduct prompt recurrence (bit-identical to `gdp_scan_prompt`, finer value-row blocking for
/// sharded head counts like 12 heads on 70 SMs).
void gdp_scan_prompt_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, void* stream);

/// Same as `stream_step_bf16_halves`, reading split block-scaled INT8 halves (32-elem blocks: signed int8 codes
/// [rows][W/2], uint16_t BF16 scales [rows][W/64] passed as 16B-aligned uint8_t*).
void stream_step_fp8_halves(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                            const uint8_t* hi_scales, const float* write, const float* retain, float max_forget,
                            const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

/// RMSNorm over split block-scaled INT8 halves (`rows` x `width`), writing rank's `width/2` half directly as BF16.
void rms_norm_fp8_halves_kshard(const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                                const uint8_t* hi_scales, const float* norm, int rows, int width, int rank, float eps,
                                uint16_t* out_bf16, void* stream);

/// Fused gdp_conv_prep + gdp_gram for prompt slices (rows >= 1, conv == 4): computes causal depthwise conv + SiLU +
/// L2-norm for q/k, writes `out` (and optional `in_copy`), computes decay/betas and Gram inner products (k_i . k_j,
/// k_j . q) directly in registers/SMEM without re-reading `out` from HBM, and writes both `ab[0..heads*(1+n))` and
/// `ab[heads*(1+n) + h*16 .. +16)` identically to `gdp_conv_prep` followed by `gdp_gram`.
void gdp_conv_prep_gram_prompt(const float* proj, int64_t ld, const float* w, const float* state, int rows,
                               const GdpShape& s, float* out, float* in_copy, float* ab, int64_t ld_ab,
                               const float* a_log, const float* dt_bias, void* stream);

/// Fused gdp_gate_norm writing directly into MXFP8 activation planes `act` (E4M3 codes [rows][heads*kGdpV], then
/// UE8M0 per-32 scales at `((rows * heads * kGdpV + 15) & ~15)`), matching `gdp_gate_norm` followed by
/// `basalt::prefill::mxfp8::quantize_tokens` bit-for-bit.
void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows,
                         const GdpShape& s, void* act, void* stream);

/// Chunk-16 Tensor-Core WY DeltaProduct prompt scan (sm_120a): exact chunked WY reformulation of the N-step
/// Householder recurrence using Tensor Cores for intra-chunk and inter-chunk matrix products, targeting >2x speedup
/// over serial `gdp_scan_prompt_tp2` at `rows = 16384, heads = 12, n = 3`.
/// Controlled in callers (and internally falls back to `gdp_scan_prompt_tp2` if `rows < 64` or `n != 3`).
/// When `scratch != nullptr`, uses caller-owned device scratch (`scratch_bytes`) in strips with zero internal `cudaMalloc`.
void gdp_scan_tc_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                     int rows, const GdpShape& s, float* out, void* stream, void* scratch = nullptr,
                     size_t scratch_bytes = 0);

}  // namespace basalt::models::mistral5
