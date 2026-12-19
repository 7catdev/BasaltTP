# Mistral 5 Nano True 2-GPU Tensor Parallelism (`--gpu-mode tensor`) Design

Status: Phase 1 Design Spec (Branch: `m5-tp2`, branched from `v090-unified`)
Target Hardware: 2x NVIDIA GeForce RTX 5070 Ti (16 GiB GDDR7 each, ~896 GB/s per card, ~1,792 GB/s aggregate, Blackwell `sm_120`, bidirectional P2P over PCIe PHB)
Target Model: `Mistral-5-Nano-Preview-MXFP4.basalt` (95B total, ~7B active, 72 sublayers / 44 blocks + 1 MTP block)

---

## 1. Motivation & Performance Target

In `--gpu-mode peer` (`m5-final-tuned`), GPU 0 executes 100% of dense weights (`4.29 GiB`), KV caches, and ~89 resident experts/layer while GPU 1 serves only peer-homed experts over a host-mediated CPU doorbell (`moe_ring` / `moe_merge`). Prior `nsys` profiling showed GPU 0 at 87.2% active (66% dense `mx_mmvq` + ops, 21% `moe_merge` wait) and GPU 1 at only 14.2% active.

**Reference peer baseline (`--spec 8 --kv int8 --max-context 65536`):**
- Decode: `conv 194.8` / `struct 341.4` / `prose 180.3 tok/s`
- Prefill: `pp16384 10,047 tok/s`, `pp65536 9,884 tok/s`

**TP=2 Gate 3 targets (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8`):**
- Decode: `conv > 235`, `struct > 400`, `prose > 215 tok/s`
- Prefill: `pp16384 > 12,500 tok/s`
- Balanced dual-GPU utilization in `nsys` across both dense projections and routed experts.

---

## 2. Model Geometry & Alignment Audit

From `Mistral-5-Nano-Preview-MXFP4.basalt` (`mistral5.*` GGUF metadata):
- `n_embd = 3072`, `n_ff = 12288`, `n_vocab = 262144`, `kStreams = 3`
- `layer_pattern` (72 sublayers -> 44 blocks):
  - **32 GDP blocks (`M`)**: `gdp.heads = 24`, `gdp.n = 3`, `gdp.conv = 4`, `kGdpK = 128`, `kGdpV = 64`
    - `conv_cols = 24*128 + 24*3*128 + 24*3*64 = 16896`, `out_cols = 24*64 = 1536`, `in_rows = 18432`
  - **8 SDSA blocks (`*`)**: `n_head = 16`, `head_dim = 256`, `n_head_kv = 1` (MQA), `idx_heads = 4`, `idx_dim = 128`, `top_k = 2048`
  - **4 Dense MLP blocks (`-`)**: `n_ff = 12288`
  - **28 Shortcut MoE layers (`E`)** (attached to 20 GDP + 8 SDSA blocks): `n_expert = 512`, `n_used = 10`, `n_latent = 768`, `n_ff_exp = 4096`, `shexp = 4096`, expert blob = `3,342,336 B` (`3.188 MiB`, MXFP4 `[up | down]`)
  - **1 MTP block (`mtp.`)**: `eh_proj` `[3072][6144]`, 1 SDSA (`16` Q heads, BF16 KV cache), 1 MoE (layer 28, `512` experts, `shexp = 4096`), `draft_head` (subset vocab or full `262144`) + 2-bit `mx_screen`.

### MXFP8 (`type 46`), Q8_1, BF16 & P2P Alignment Table

MXFP8 (`block_mxfp8`) stores **132 bytes per 128 K-elements** (4 UE8M0 scales + 128 E4M3 codes). Every MXFP8 matrix requires `rows % 16 == 0` and `K % 128 == 0` (also `K % 32 == 0` for Q8_1). `tp_allreduce_f32` requires `n_elems % 4 == 0` and 16-byte alignment. `tp_head.cu` requires `r0 % 4 == 0`, `r1 % 4 == 0`, `ld_dst % 4 == 0`.

| Tensor / Op | Full Shape `[rows][K]` | Type | Shard Axis | Local Shape per Rank | Alignment Check |
| --- | --- | --- | --- | --- | --- |
| `gdp_in` (4 sections: Q, K, V, gate) | `[18432][3072]` | MXFP8 | Row (12/24 heads per section) | `[9216][3072]` (`Q:1536, K:4608, V:2304, G:768`) | `rows%16=0`, `K%128=0`, `conv_cols=8448` (`8448%128=0`) |
| `gdp_ab` (2 sections: a, b) | `[96][3072]` | BF16 | Row (12/24 heads per section) | `[48][3072]` (`a:12, b:36`) | `K%2=0`, `rows%4=0` |
| `gdp_conv` (3 sections: Q, K, V) | `[16896][4]` | F32 | Row (12/24 heads per section) | `[8448][4]` | exact per-head |
| `gdp_a_log`, `gdp_dt_bias`, `gdp_norm` | `[24]`, `[24]`, `[1536]` | F32 | Split half | `[12]`, `[12]`, `[768]` | exact per-head |
| `gdp_out` | `[3072][1536]` | MXFP8 | **K-split** | `[3072][768]` | `768 % 128 = 0` (`6` superblocks/row), `rows%16=0` |
| `sdsa.qkv` (Q split + KV replicated) | `[4608][3072]` | MXFP8 | Row (`Q: 8/16 heads`, `KV: 512` repl) | `[2560][3072]` (`Q:2048, K:256, V:256`) | `2560 % 16 = 0`, `K % 128 = 0` |
| `sdsa.out` | `[3072][4096]` | MXFP8 | **K-split** | `[3072][2048]` | `2048 % 128 = 0` (`16` superblocks/row), `rows%16=0` |
| `sdsa.idx_q`, `idx_kw`, norms | `[512][3072]`, `[144][3072]` | MXFP8/BF16 | Replicated | full | identical |
| `ffn_up` (Dense MLP) | `[12288][3072]` | MXFP8 | Row-split | `[6144][3072]` | `6144 % 16 = 0`, `6144 % 32 = 0` (`relu2_q8_1`) |
| `ffn_down` (Dense MLP) | `[3072][12288]` | MXFP8 | **K-split** | `[3072][6144]` | `6144 % 128 = 0` (`48` superblocks/row) |
| `shexp_up` (28 + MTP) | `[4096][3072]` | MXFP8 | Row-split | `[2048][3072]` | `2048 % 16 = 0`, `2048 % 32 = 0` (`relu2_q8_1`) |
| `shexp_down` (28 + MTP) | `[3072][4096]` | MXFP8 | **K-split** | `[3072][2048]` | `2048 % 128 = 0` (`16` superblocks/row) |
| `moe_router`, `moe_lat_down` | `[512][3072]`, `[768][3072]` | BF16 | Replicated | full | identical local routing & latent |
| `moe_lat_up` | `[3072][768]` | BF16 | **K-split** | `[3072][384]` | `384 % 2 = 0`, `384 * 4 = 1536 B` (16B-aligned offset) |
| `output` (LM Head) | `[262144][3072]` | MXFP8 | Row-split (Vocab) | `[131072][3072]` | `131072 % 16 = 0`, `131072 % 4 = 0`, `K % 128 = 0` |
| `mtp.eh_proj` | `[3072][6144]` | MXFP8 | Replicated (`18.56 MiB`) | `[3072][6144]` | saves 1 all-reduce per draft step |
| All-reduce payloads | `[R][3072]`, `[R][768]`, `[1][3840]` | F32 | P2P All-Reduce | `3072%4=0`, `768%4=0`, `3840%4=0` | 256B-aligned buffers (`device_take`) |

**Validation check at load time:** `--gpu-mode tensor` requires exactly 2 GPUs (both `sm_120`), and verifies `gdp.heads % 2 == 0`, `(gdp.heads / 2 * kGdpV) % 128 == 0`, `n_head % 2 == 0`, `(n_head / 2 * head_dim) % 128 == 0`, `(n_ff / 2) % 128 == 0`, `(sh_ff / 2) % 128 == 0`, `(n_latent / 2) % 16 == 0`, `(n_vocab / 2) % 16 == 0`, AND every local prompt MXFP8 matrix satisfies `w_rows % 128 == 0` (`moe_mxfp8.cu:628`, `kBR=128`: `9216, 2560, 6144, 2048, 3072` all pass).

**Phase 1/2 explicit scope refusals in `--gpu-mode tensor`:**
- `--max-running > 1` (`slots > 1`): cleanly refused until single-slot TP=2 passes all gates (`tp_head` supports `T <= 16`).
- `--vision`: cleanly refused in `--gpu-mode tensor` (use single GPU or peer mode for image encoding).
- `--draft-vocab none`: cleanly refused in `--gpu-mode tensor` when `--spec >= 2` (uses shipped subset draft vocab `mistral5-mtp.txt` with replicated `dhead_` + `head_screen_`).
- Unpinned `token_embd` VRAM fallback: refused in `--gpu-mode tensor` unless host pinning succeeds (so both GPUs map `token_embd` via `cudaHostAllocPortable`).

---

## 3. Shared TP=2 Infrastructure Promotion (Layering Compliance)

`tools/check_model_layering.py` enforces two strict rules:
1. A model target (`model_mistral5`) must NOT link another model's library (`model_qwen4exp_kernels`).
2. Shared code (`src/` outside `src/models/`, `include/` outside `include/basalt/models/`) must NOT name model identifiers or link model sources.

Therefore, we promote the model-agnostic TP=2 primitives cleanly into shared libraries with zero code duplication:
- `include/basalt/kernels/tp_allreduce.hpp` (model-agnostic core promoted from `qwen4exp`, scrubbed of all model names/comments to satisfy `tools/check_model_layering.py`)
- `src/kernels/cuda/tp_sync.cuh`, `src/kernels/cuda/tp_allreduce.cu`, `src/kernels/cuda/tp_head.cu` (compiled into shared `kernels` static library; `tp_head.cu` keeps only model-agnostic `tp_push_logits_f32`, `tp_wait_logits`, `tp_head_push`, `tp_head_finish` as plain non-PDL launches)
- `include/basalt/core/tp_prompt_coord.hpp` (promoted into `namespace basalt::core`, with `qwen4exp` forwarding alias)
- `src/models/qwen4exp/kernels/tp_qwen4.cu` retains `qwen4exp`-specific `tp_moe_combine_allreduce_f32`, `tp_gather_i8_rows`, `tp_dflash2_push_lp`, `tp_dflash2_merge_lp`; `include/basalt/models/qwen4exp/kernels/tp_allreduce.hpp` becomes a thin forwarding header.
- **Two clean shared extensions** (benefiting `mistral5` without altering `qwen4exp` memory or code paths):
  1. `native_mxfp8_mmvq_strided(..., int ld_y)` in `src/kernels/cuda/native_mmvq_mx.cu`: exposes the existing `y_col_stride` parameter of `mx_mmvq_stage` so Rank 0's vocab-sharded LM head writes directly to `logits_[t * n_vocab + 0..r0)` with zero copy.
  2. Optional FP32 all-gather mode (`tp_sliced_begin_f32` / `tp_sliced_slice_f32` / `tp_sliced_end_f32`, allocated ONLY when `sliced_f32` is requested so `qwen4exp` VRAM is 0 bytes changed) alongside existing BF16 `tp_sliced_begin` (`3 B/elem`), allowing us to benchmark both BF16 AG and FP32 AG head-to-head for `pp16384` parity and link efficiency.
- All new `mistral5` TP=2 CUDA kernels (`gather_rows_tp2`, fused latent/add all-reduce helpers) live in a dedicated `src/models/mistral5/kernels/tp_ops.cu` (never appending to `ops.cu`, which is already at the 1000-line ceiling).

---

## 4. Dense Sharding & Weight Loading

### 4.1 Per-Rank Geometry & Weight Layout
Each rank (`r ∈ {0, 1}`) owns a `RankWeights` struct on device `devs_[r]` (`dev0` / `dev1`) with local sharded geometry `Geometry geo_local_`:
- `geo_local_.gdp.heads = geo.gdp.heads / 2` (`12`) -> all existing `gdp_conv_prep`, `gdp_scan`, `gdp_gram`, `gdp_scan_prompt`, `gdp_gate_norm`, `gdp_conv_commit` kernels operate unmodified on `geo_local_.gdp`!
- `geo_local_.n_head = geo.n_head / 2` (`8`) -> all existing `sdsa_attend_q8_1` and `sdsa_attend_rows` kernels operate unmodified on `geo_local_.n_head`!
- `geo_local_.n_ff = geo.n_ff / 2` (`6144`), `shexp_up.rows = 2048`, `shexp_down.K = 2048`, `lat_up.K = 384`, `head.rows = 131072`.

### 4.2 Fast Single-Pass Sharded Loading (`Mistral5Model::plan`)
All dense weights load in the single `core::LoadPlan` pass:
- **Contiguous row-split** (`ffn_up`, `shexp_up`, `output`): Rank 0 reads `[0, bytes/2)` to `dev0`; Rank 1 reads `[bytes/2, bytes)` to `dev1` directly via `LoadItem`.
- **Multi-section row-split** (`gdp_in` 4 sections: Q/K/V/gate; `gdp_ab` 2 sections: a/b; `gdp_conv` 3 sections: Q/K/V; `sdsa.qkv` 2 sections: half-Q + replicated KV): queued as 2-4 contiguous multi-MB `LoadItem`s per rank directly from disk (replicated KV/small tensors use `LoadItem::from` + `from_device = dev0` or `append_reusing` to avoid reading disk twice).
- **K-split tensors** (`gdp_out`, `sdsa.out`, `ffn_down`, `shexp_down`, `moe_lat_up`; total `868.5 MiB` across all layers):
  - Allocate only half-sized VRAM buffers (`bytes / 2`) on `dev0` and `dev1` during `plan()` so `gpu_mem_info` reflects exact TP=2 VRAM before expert tier sizing.
  - Queue the full file read once into temporary host staging (`kshard_stage_`).
  - In `reads.after_reads(...)`, split each row `[0, row_bytes/2)` -> `dev0` and `[row_bytes/2, row_bytes)` -> `dev1` (via compacted temporary buffer + `cudaMemcpyAsync` on each device, then immediately `std::vector<uint8_t>{}.swap(...)` to release host RAM before `attach()`).
- **Token embedding (`token_embd`, `1.50 GiB` BF16)**: allocated once in portable page-locked mapped host memory (`cudaHostAllocMapped | cudaHostAllocPortable` via `core::set_peer_portable(true)`). Both GPU 0 and GPU 1 obtain device pointers via `cudaHostGetDevicePointer` on their respective devices and gather embeddings locally with zero VRAM cost!

---

## 5. Routed MoE Architecture (512 Experts, Top-10, Latent=768)

### 5.1 Disjoint Even/Odd Hotness Partitioning (`TpExpertStore`)
Instead of fighting `ExpertTier`'s single-main + peer-doorbell assumptions, TP=2 uses a clean, dedicated `TpExpertStore` (reusing `core::ExpertCache` on both GPUs, `core::read_expert_profile` + `core::build_expert_rank`, `core::load_ram`, and `kernels::cpu::ExpertPool`):

1. **Host RAM Tier (all 29 layers x 512 experts = 46.22 GiB)**: loaded once via `LoadPlan` and pinned (`core::pin_ram`), identical to `ExpertTier`.
2. **Symmetric Dual-GPU Segmented VRAM Caches (`core::ExpertCache` on `dev0` and `dev1`)**:
   - Both GPUs use `set_segment_bytes(128 MiB)` so `PromptPath` can borrow tail segments symmetrically on both cards.
   - Per-layer slot counts `n0[l]` and `n1[l]` follow `kLayerSlotWeights[29]`:
     - Layer 28 (MTP, when `mtp_`): **fixed `n0[28] = 256`, `n1[28] = 256` -> 512/512 (100% VRAM resident across both GPUs, zero misses!)**.
     - Main layers `0..27`: proportional to `kLayerSlotWeights[0..27]`, clamped to `n0[l] + n1[l] <= 512`.
     - On 2x 16 GB RTX 5070 Tis at 64K context: **~126 slots/layer on GPU 0 + ~126 slots/layer on GPU 1 = ~252/512 combined (~96%+ VRAM hit rate)**; early layers `0..5` reach **~350/512 (~175/GPU)**!
3. **Interleaved Hotness Seeding**:
   - Using `mistral5-72x512.prof` (descending routing frequency per layer):
     - Profile ranks `0, 2, 4, ...` -> GPU 0 (`R0[l]`)
     - Profile ranks `1, 3, 5, ...` -> GPU 1 (`R1[l]`)
     - Remaining cold experts (`rank >= n0[l] + n1[l]`) -> CPU DDR5 pool (served by Rank 0).
   - **Invariants**:
     - Strictly disjoint: `R0[l] ∩ R1[l] = ∅`
     - Balanced load: ~4.8 hits/token on Rank 0, ~4.8 hits/token on Rank 1, ~0.4 misses/token on Rank 0 CPU pool.
     - Union `R0[l] ∪ R1[l]` equals the exact top `n0[l] + n1[l]` hottest experts.

### 5.2 Three-Table Ownership & Partition of Unity
To guarantee every routed expert `(l, e)` is computed and summed by **EXACTLY ONE** rank with zero double-counting and zero drops:

| Expert Home | `tab_r0[l][e]` (GPU 0 `moe_plan`) | `ring_tab_r0[l][e]` (GPU 0 `moe_ring`/`moe_merge`) | `tab_r1[l][e]` (GPU 1 `moe_plan`) | Summed By |
| --- | --- | --- | --- | --- |
| `e ∈ R0` (GPU 0 VRAM) | `dev0_addr` (!= 0) | `1` (skip CPU) | `0` (skip GPU 1) | **Rank 0** |
| `e ∈ R1` (GPU 1 VRAM) | `0` (skip GPU 0) | `1` (skip CPU) | `dev1_addr` (!= 0) | **Rank 1** |
| `e ∈ CPU` (RAM tail) | `0` (skip GPU 0) | `0` (ring & merge CPU!) | `0` (skip GPU 1) | **Rank 0** |

- **Rank 0 partial latent sum** (`latent_partial_sum`): sums `w[r][j] * ex_rows[r*k + j]` for slot `j` iff `tab_r0[l][e] != 0 || ring_tab_r0[l][e] == 0` (equivalently `e ∉ R1`).
- **Rank 1 partial latent sum** (`latent_partial_sum`): sums `w[r][j] * ex_rows[r*k + j]` for slot `j` iff `tab_r1[l][e] != 0` (equivalently `e ∈ R1`).
- Because `moe_ring` and `moe_merge` already treat `tab[e] == 0` as "ring/merge" and `tab[e] != 0` as "skip", **zero changes are needed to `moe_ring.cu`**!
- **Atomic Dynamic LRU Promotion (between windows)**:
  - Rank 0 records `d_log` -> `h_log` at window end (identical to `TierExperts`).
  - During `issue_copies` (overlapped with window `W`), host inspects ONLY CPU misses (`e ∉ R0 ∪ R1`).
  - When a miss qualifies (`kAdmitUses = 2`, `kAdmitMargin = 2`, `kVictimHalfLife = 256`), host compares the coldest victim on GPU 0 vs GPU 1 (breaking ties by alternating rank), queues the H2D copy on that rank's copy stream behind `done_ev[r][l]` (`cudaEventRecordExternal` inside captured graphs!).
  - At `begin_window` for window `W+1`, host settles BOTH copy streams and atomically uploads updated `tab_r0`, `ring_tab_r0`, and `tab_r1` on both streams BEFORE launching window `W+1`. Both ranks ALWAYS observe the exact same disjoint partition.

### 5.3 Fused MoE + Shared Expert All-Reduce Sequence (Decode)
In each of the 28 main MoE blocks:
1. `stream_step`: commits previous block's update into replicated 3-stream residual, outputs identical `w.xr` (MoE input) and `w.xa` (mixer input + `w.xq`).
2. Both ranks run `router_bf16` + `lat_down` (`[rows, 768]`) locally -> bit-identical `ids`, `rw`, `w.lat`.
3. Rank 0 runs `moe_ring` with `ring_tab_r0` (only rings CPU doorbell if any pair is in the ~3-4% cold tail; otherwise immediate no-op!).
4. Fork `side_` on BOTH ranks:
   - Rank 0 runs `moe_local` on `tab_r0` (~4.8 experts/row) on `side_0`.
   - Rank 1 runs `moe_local` on `tab_r1` (~4.8 experts/row) on `side_1`.
5. Main stream on BOTH ranks (parallel with `side_`):
   - Runs 50% sharded `gdp` (12 heads) or `sdsa` (8 heads) -> `w.upd` partial `[rows, 3072]`.
   - **All-Reduce #1 (`tp_allreduce_f32`, `[rows, 3072]`)**: deterministic `rank0 + rank1` -> identical `w.upd` on both ranks.
   - `stream_step`: commits mixer update, outputs identical `w.xf` + `w.xq`.
   - `shared_expert`: row-sharded `shexp_up` (`2048`) -> local `relu2_q8_1` -> K-sharded `shexp_down` (`2048`) -> `w.upd` partial `[rows, 3072]`.
6. Join `side_` on BOTH ranks:
   - Rank 0 calls `moe_merge` with `ring_tab_r0` (merges CPU tail if any; instant skip otherwise) + records `done_ev[0][l]` (external event).
   - Rank 1 records `done_ev[1][l]` (external event).
   - Both ranks compute partial weighted latent sum `[rows, 768]` (Phase 2: `latent_partial_sum` + `tp_allreduce_f32` + `latent_norm`; Phase 3 optimization: fuse into single kernel `tp_latent_sum_allreduce_norm`!).
   - **All-Reduce #2 (`tp_allreduce_f32`, `[rows, 768]`, only 24 KB at `rows=8`!)**: deterministic `rank0 + rank1` -> identical `[rows, 768]` latent sum on both ranks.
   - Both ranks apply `lat_norm` -> identical `w.latn` `[rows, 768]`.
   - Both ranks run **K-sharded `lat_up`** (`BF16 [3072][384]`, `ldx = 768`: Rank 0 reads `w.latn + 0`, Rank 1 reads `w.latn + 384`) -> `w.routed` partial `[rows, 3072]`.
   - Both ranks compute `w.upd += w.routed` (local partial sum of shared expert + routed MoE; Phase 3: fused directly into all-reduce!).
   - **All-Reduce #3 (`tp_allreduce_f32`, `[rows, 3072]`)**: deterministic `rank0 + rank1` -> identical combined `sh_out + routed_out` on both ranks, passed as `pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain}` to the next block's `stream_step`!

**Total decode all-reduces per main forward:**
- 4 Dense MLPs x 1 = 4
- 12 Mixer-only blocks x 1 = 12
- 28 Mixer+MoE blocks x 3 = 84
- **Total = 100 all-reduces** (+ 1 head gather via `tp_head.cu`). At ~7-9 us per P2P all-reduce, total P2P sync overhead is ~0.8 ms/window vs ~5.5 ms saved on dense bandwidth + peer doorbell wait!

---

## 6. MTP Drafter (`--spec 4..8`) Decision

### Quantitative Comparison (`--spec 8` = 7 sequential drafts/window)

| Metric | Option A: Rank-0-Only MTP | Option B: TP=2 Sharded MTP (Chosen) |
| --- | --- | --- |
| Dense MTP + draft head VRAM | 127 MiB on GPU 0, 0 on GPU 1 | 100 MiB on GPU 0, 100 MiB on GPU 1 |
| 512 MTP Experts (layer 28) VRAM | **1,632 MiB on GPU 0** (unbalanced, steals 512 main slots from GPU 0!) | **816 MiB on GPU 0 + 816 MiB on GPU 1** (100% resident, perfectly balanced!) |
| Weights read per GPU / draft step | ~122 MB | **~79 MB** |
| P2P syncs per draft step | 0 | **2** (fused `[sdsa_out(3072) \| moe_lat(768)]` 15 KB 1-CTA + `ffn_out(3072)` 12 KB 1-CTA = ~12 us) |
| Est. latency for 7 drafts (`--spec 8`) | ~1.53 ms | **~1.12 ms (~0.4 ms faster/window!)** |
| `mtp_history` cross-GPU sync | 0 | **0** (`eh_proj`, KV, indexer all replicated!) |
| CUDA graph capture | 1 graph (Rank 0) | 1 graph per rank, captured once per `(keys, n)`, zero host sync across all 7 steps! |

### TP=2 MTP Execution Details
- Uses its own dedicated `TpSync tp_mtp_[2]` (`max_f32_elems = 4096` -> `64 KiB/GPU`) so MTP epoch counters are completely isolated from main verify `tp_dec_[2]`.
- `eh_proj` (`18.56 MiB`) and the tiny subset `draft_head` + 2-bit `head_screen_` (`43 MiB`) are replicated on both ranks (`draft_ctx` updates both ranks identically when spare rows are added).
- Each step `j ∈ [0, n)` in `draft_chain`:
  1. Both ranks run `embed_rows` + `mtp_concat` + `eh_proj` -> identical `ds_.x`.
  2. Both ranks run `router` + `lat_down`, fork `moe_local` on `side_` (each rank computes ~5 of 10 MTP experts from its 256 resident experts — 100% hit rate, zero doorbell!).
  3. Main stream runs sharded `sdsa` (8 Q heads each, replicated BF16 `mtp_cache_` `73 MiB` at 64K) -> `sdsa_partial` `[3072]`.
  4. Join `side_` -> compute partial weighted latent sum `[768]` directly into `ds_.fused + 3072` (contiguous after `sdsa_partial` at `ds_.fused + 0`).
  5. **Fused All-Reduce #1** (`tp_allreduce_f32`, `3840` floats = `15 KB`, single-block 1-CTA kernel!).
  6. Both ranks compute `ds_.res = ds_.x + sdsa_out`, run sharded `shexp_up` + `shexp_down` AND `lat_norm` + K-sharded `lat_up` -> add -> **All-Reduce #2** (`tp_allreduce_f32`, `3072` floats = `12 KB`, 1-CTA kernel!).
  7. Both ranks compute `w.hn = rms_norm(ds_.res + ffn_out, mt.norm)` -> identical `w.hn` on both ranks.
  8. Both ranks run `mx_screen_top1` on the replicated `dhead_` + `head_screen_` -> **deterministic bit-identical drafted token** written into `ds_.io[kMaxDrafts + 1 + j]` on BOTH ranks with zero token broadcast!
  - Note: if `--draft-vocab none` (full 262K vocab without subset head), we fall back to Rank 0/Rank 1 sharded `head_` + `tp_head_push/finish` (`*keep_d = 1`) + 4-byte token push, or replicate `head_screen_` (`104 MiB`, reads only 2-bit codes + top candidates from sharded head). With the default shipped `mistral5-mtp.txt` (~10K tokens, `43 MiB`), replication is tiny and exact.

---

## 7. Vocab-Sharded LM Head (`tp_head.cu`)

- LM Head `output` (`[262144][3072]`, `792 MiB`) is row-sharded:
  - Rank 0 holds rows `[0, 131072)` (`r0 = 131072`, `396 MiB`).
  - Rank 1 holds rows `[131072, 262144)` (`r1 = 131072`, `396 MiB`).
- Dynamic `keep_d` (device `int32_t*` on each rank, written by host BEFORE graph launch, never mutated inside the graph):
  - **Greedy fast path (`*keep_d = 1`)**: when `r.logits == nullptr`, `draws_.bias() == nullptr`, `r.history == nullptr`, and greedy (`!r.sampling || (r.sampling->greedy && r.sampling->temperature == 0.f)`), AND not in `--serve` mode where post-hoc `resample_row`/`row_logprobs` might inspect `logits_`:
    - Rank 0 runs `native_mxfp8_mmvq_strided` (`ld_y = 262144`) into `logits_` (`[head][0..131072)`).
    - Rank 1 runs `native_mxfp8_mmvq` into `logits_r1_` (`[head][131072]`), then calls `tp_head_push(..., keep_d, head, r0, r1, n_vocab, tp_dec_[1], stream1)` -> pushes **64 bytes/row** (`512 B` for `--spec 8`!).
    - Rank 0 calls `tp_head_finish(logits_, pick_, r1_host_rows, keep_d, head, r0, n_vocab, tp_dec_[0], stream0)` -> directly writes exact argmax tokens into `pick_[0..head-1]` inside the graph! `Session::draw()` simply copies `pick_` -> `pick_h_` (skipping `sample_tokens`!).
  - **Full logits path (`*keep_d = 0`)**: whenever `r.logits != nullptr`, non-greedy sampling, logit bias, penalties/history, or `--serve`:
    - Rank 1's `tp_head_push` pushes full `[head][131072]` FP32 logits directly over P2P into Rank 0's `logits_ + r0` (`ld_dst = 262144`) (or mapped host rows under `TpLink::Host`).
    - Rank 0's `tp_head_finish` waits for `head_sig` and completes `logits_` (`[head][262144]`), then `Session::draw()` runs `sample_tokens` / `copy_logits` / `row_logprobs` / `resample_row` unchanged!
- **Graph invariance**: Because `keep_d` is a device memory pointer read by `tp_head_push_kernel` and `tp_head_finish_kernel`, ONE captured graph handles BOTH greedy (`*keep_d = 1`) and full-logits (`*keep_d = 0`) seamlessly!

---

## 8. TP=2 Prefill Architecture (Overlapped Dual-GPU + Sliced All-Reduce)

1. **Dual-Rank Host Coordination**:
   - Rank 0 runs on the caller thread, Rank 1 on `TpWorker`, coordinated via `basalt::core::run_tp_prompt_pair` (`tp_prompt_coord.hpp`) so `r.stop()` cancellation and error aborts never leave one rank hung in a `TpDmaBarrier` rendezvous.
2. **Symmetric Chunk Sizing & Borrowing (`PromptPath::begin`)**:
   - Both ranks borrow tail segments from their respective `ExpertCache`s symmetrically (`16,384`-row chunks when both GPUs fit; if either GPU steps down to `8192/4096/...`, both ranks agree on `min(rows_r0, rows_r1)`!).
   - Prompt `TpSync tp_pf_[2]` (`sliced_elems = chunk_rows * 3072`, `max_f32_elems = 0` or `chunk_rows * 768`) is allocated on demand during `PromptPath::begin` (`~192 MiB/GPU` for 16K FP32 reduce-scatter + FP32 all-gather) and freed on `PromptPath::end`, costing **0 MiB during decode**!
3. **50/50 Routed Expert Partitioning in Prefill (Zero P2P Expert Weight Copies!)**:
   - At `PromptPath::begin`, each layer `l`'s 512 experts are partitioned across Rank 0 and Rank 1:
     - Every expert currently resident on GPU 0 (`R0_kept[l]`) -> computed by **Rank 0** from GPU 0 VRAM.
     - Every expert currently resident on GPU 1 (`R1_kept[l]`) -> computed by **Rank 1** from GPU 1 VRAM.
     - Remaining cold experts (`512 - |R0_kept| - |R1_kept|`, ~352 experts/layer) -> split 50/50 (~176 to Rank 0, ~176 to Rank 1), each GPU double-buffering its ~176 cold experts from pinned RAM over its OWN PCIe link (`copy_0` on GPU 0, `copy_1` on GPU 1) two layers ahead!
   - Both ranks run `split_peer_ids` locally against their own `own_mask[l]` -> each rank's `expert_products` computes ~256 experts (~50% of pairs) on its own Blackwell tensor cores!
   - Each rank computes its local partial weighted latent sum `[rows, 768]` (`latent_peer_sum`), then runs `tp_sliced_begin_f32` on `[rows, 768]` (only `50 MB` total -> `< 1.5 ms`!), then `lat_norm` + K-sharded `lat_up` (`K=384`, `ldb=768`), added to K-sharded `shexp_down`.
4. **8-Slice Overlapped FP32 Prompt All-Reduce (`tp_sliced_*_f32`)**:
   - For every `[rows, 3072]` mixer output (`gdp.out`, `sdsa.out`), dense MLP output (`ffn_down`), and fused MoE+shared output (`sh_down + lat_up`):
     - `tp_sliced_begin_f32` splits `rows` into up to 8 slices (`~2048` rows/slice at `16K`), interleaving FP32 reduce-scatter and FP32 all-gather DMA pushes across slices.
     - As each slice `s` completes (`tp_sliced_slice_f32`), the main compute stream immediately runs `stream_step` for slice `s` (and in Phase 3, overlaps the next sublayer's `mx::quantize_tokens` + `gdp_in`/`sdsa_qkv`/`shexp_up`/`router+lat_down` projections on completed slices while later slices are still in flight over PCIe P2P!).

---

## 9. Synchronization, Graph-Capture & Deadlock-Freedom Invariants

1. **Strict Lockstep Epoch Counters**:
   - `tp_dec_[2]` (main verify), `tp_mtp_[2]` (MTP draft), and `tp_pf_[2]` (prefill) have independent device-side monotonic `my_epoch` / `head_epoch` counters.
   - Every branch inside `body()` and `draft_chain()` executes the exact same sequence and count of `tp_allreduce_f32` and `tp_head_*` calls on Rank 0 and Rank 1.
   - `TpSync::kSlots = 4` ring guarantees a fast rank cannot overwrite a slot the slower rank is still reading as long as the slower rank is <= 3 all-reduces behind (in practice <= 1 because each all-reduce blocks on `my_sig >= ep`).
2. **CUDA Graph Capture Safety**:
   - Zero host synchronizations, zero `cudaDeviceGetAttribute`/`cudaStreamGetDevice` on capturing streams, zero `cudaMalloc`/reallocations inside capture.
   - `CapturedGraph::begin` uses `cudaStreamCaptureModeThreadLocal` on each rank's dedicated thread (`caller` on `dev0`, `TpWorker` on `dev1`).
   - All per-step inputs (`w.io`, `ds_.io`, `keep_d`, `d_tab_r0`, `d_ring_tab_r0`, `d_tab_r1`) are device buffers updated asynchronously BEFORE graph launch.
   - `done_ev[r][l]` events inside graphs use `cudaEventRecordExternal` so off-graph promotion copy streams can wait on them safely.
   - After `cudaGraphLaunch` on each rank, BOTH threads issue `cudaStreamQuery(stream)` immediately to flush command buffers to the GPU hardware queue (preventing submission-batching deadlocks between ranks!).
   - On OOM during capture on EITHER rank, both ranks drop that graph key and fall back symmetrically to direct execution via `run_pair`.
3. **Abort & Recovery**:
   - Any CUDA error, exception, or `tp_sync_timed_out()` on either rank immediately calls `tp_sync_abort()` on all active `TpSync` pairs, joins `TpWorker`, and calls `tp_sync_recover(..., 5000, err)` before returning an error result (never hanging the process).
4. **Session State & Settle Consistency**:
   - `Session` holds mirrored per-rank state (`RankState state_[2]`): `caches_` (replicated KV+idx on both ranks), `mtp_cache_` (replicated BF16 KV+idx on both ranks), `gs_`/`gs_win_`/`gconv_`/`rec_*` (12 local GDP heads per rank), `h_last_` / `tap_` (identical `[3072]` on both ranks).
   - `settle(pos)` runs in parallel on both ranks via `run_pair`: each rank settles its own 12 GDP heads and updates its own replicated `mtp_cache_` locally with zero cross-GPU sync!
   - `ensure(positions)` / `kv_trim(positions)` grow/trim the KV pool symmetrically on both GPUs.
   - Checkpoints (`save_cells` / `running_state`): Rank 0 owns KV cells (identical to Rank 1) and concatenates Rank 0 + Rank 1 GDP heads when saving/restoring, preserving compatibility.

---

## 10. Complete VRAM Budget (`2x RTX 5070 Ti`, `--max-context 65536 --kv int8 --spec 8`)

| Component | GPU 0 (Rank 0) | GPU 1 (Rank 1) | Notes |
| --- | ---: | ---: | --- |
| Free VRAM at start | 15,780 MiB | 15,828 MiB | Measured via `nvidia-smi` |
| Dense Sharded Weights (GDP, SDSA, MLP, ShExp, `lat_up`, LM Head) | 2,044 MiB | 2,044 MiB | 50/50 split (was 3,964 MiB on GPU 0!) |
| Dense Replicated Weights (`router`, `lat_down`, `idx`, norms/ports) | 231 MiB | 231 MiB | Eliminates pre-routing & KV syncs |
| MTP Dense + Subset Draft Head + 2-bit Screen | 100 MiB | 100 MiB | Replicated `eh_proj` + `dhead/screen`, sharded SDSA/ShExp/`lat_up` |
| KV + Indexer Cache (`65536` pos, `int8` 8 SDSA + `bf16` MTP) | 409 MiB | 409 MiB | Replicated MQA KV -> zero KV/topk sync |
| Session State (`Own`: 12 GDP heads + logits + taps) | 108 MiB | 100 MiB | Halved GDP state (`12` vs `24` heads) |
| Solo Window Scratch (`Work`, `Drafts`, `lp`) | 85 MiB | 80 MiB | Halved GDP/SDSA/MLP widths |
| `TpSync` (`tp_dec_` + `tp_mtp_`) | 1 MiB | 1 MiB | 4-slot P2P ring + head topk inbox |
| Module Room + CUDA Graphs + `--vram-reserve-mib 512` | 832 MiB | 832 MiB | Matches single-GPU safety floor |
| **Total Non-Expert Footprint** | **3,810 MiB** | **3,797 MiB** | **~3.72 GiB per GPU** |
| **MTP Experts (Layer 28: 256 + 256 = 512/512)** | **816 MiB** | **816 MiB** | **100% VRAM resident, 0 misses** |
| **Available for Main Routed Experts (28 layers)** | **11,154 MiB** | **11,215 MiB** | **~3,499 + ~3,518 = ~7,017 slots!** |
| **Resident Main Experts per Layer (mean / early L0-5)** | **~125 / ~176** | **~126 / ~177** | **~251/512 combined (~96%+ VRAM hit rate!)** |

**Prefill Transient VRAM (16,384-row chunk, borrowed from expert tail segments):**
- Per-GPU prompt work buffers + `tp_pf_` (`192 MiB`) + staging (`~176 * 2 * 3.188 = 1,122 MiB`) = **~4.7 GiB borrowed/GPU**, leaving **~7.1 GiB (~2,230 experts = ~80/layer/GPU, 160 combined)** resident during prefill -> **single 16,384-row pass (`S=1`) fits cleanly with zero fallback to decode windows!**

---

## 11. Cross-Lab Audit Resolution (Claude Opus 5.5 — 5 Critical, 9 High, 9 Medium)

Every critical and high finding from the Opus 5.5 audit (`ctx_55417f3dd0a6`) is locked down before coding:
- **C1 (`logits_` VMM peer-access fault)**: In TP=2, Rank 0's `logits_` (`[kRows][V]`, `16 MiB`) is allocated via `cudaMalloc` (NOT inside `PooledKv::add_fixed` / `vmm::map`), so `cudaDeviceEnablePeerAccess` covers Rank 1's P2P writes into `logits_ + r0`. Audited all other P2P targets (`tp_dec_`, `tp_mtp_`, `tp_pf_`): all use `cudaMalloc`.
- **C2 (Draft head gather from sharded `head_.w`)**: Add `gather_rows_tp2(h0, h1, r0, rb, ids, n, dst, stream)` in `src/models/mistral5/kernels/tp_ops.cu` (UVA P2P gather across `head_[0]` and `head_[1]`, with host `pread` fallback for `TpLink::Host`), used by both `attach()` and `draft_ctx()`.
- **C3 (`draft_ctx` cross-rank race)**: `DraftCtx::take()` executes ONCE on Rank 0; the resulting `(at, ids)` are copied into portable pinned staging and identical `(gather_rows_tp2 + mx_screen_pack_rows + dmap copy)` launches are enqueued on BOTH `stream0` and `stream1` (on `TpWorker`) BEFORE either rank launches `draft_chain` or `forward`.
- **C4 (Rank 1 promotion copy race on `done_ev[1][l]`)**: `run_pair` joins (confirming BOTH `cudaGraphLaunch` + `cudaStreamQuery` have returned) BEFORE `issue_copies()` runs, and Rank 1's copy-stream waits are issued strictly on `TpWorker` using `done_ev[1][l]` created on `dev1`.
- **C5 (Rank-divergent control flow)**: All control-flow predicates (`off_card`, `chunk_from`, `rows_`, `windows` fallback, `pass_cap`, `draft n`, `ensure` transaction + rollback, graph key, capture `ok0 && ok1`) are decided once across both ranks and broadcast identically.
- **H1/H2 (`TpExpertStore` API & host/device lockstep)**: `TpExpertStore` (`src/models/mistral5/tp_experts.hpp/.cpp`) owns the shared pinned RAM tier (`core::RamAllocation` + `core::pin_ram_spans`), two segmented `core::ExpertCache`s with depth-ordered `lend`/`reclaim`/`lend_all`, snake hotness seeding (`0->R1, 1->R0, 2->R0, 3->R1, ...` to offset Rank 0 CPU misses), and atomic generation of `tab_r0`, `ring_tab_r0`, `tab_r1`, and bell-thread `host_on_gpu` from a single `owner_` snapshot.
- **H3/H5 (Scope cuts)**: Refuse `--draft-vocab none`, `--max-running > 1`, `--vision`, and unpinned `token_embd` in `--gpu-mode tensor` cleanly at load time.
- **H4 (`keep_d=1` lazy full-logit re-gather)**: Track `head_full_` per window. Since Rank 1 retains `logits_r1_` (`[head][r1]`) after `keep_d=1`, any post-window `copy_logits` / `row_logprobs` / `resample_row` lazily triggers `tp_push_logits_f32` + `tp_wait_logits` and sets `head_full_ = true`, allowing `--serve` AND `basalt-bench` to keep the 64 B/row greedy fast path!
- **H6 (Checkpoints)**: `restore_cells` writes both ranks' replicated KV+idx cells; `running_state` uses `RunningState::peer_regions` / `peer_stream` (or TP-versioned state) cleanly.
- **H7/H8/M2 (Realistic budgets & BF16 vs FP32 prompt AG)**: Prefill borrows ~5.8-6.0 GiB/GPU at 16K rows (~66 resident experts/layer/GPU, ~132 combined, ~190 staged/layer/GPU) and `tp_pf_` sets `max_f32_elems = 0` (sliced only, saving 192 MiB/GPU); dev1 CUDA context (~350-450 MiB) and both GPUs' `gpu_mem_info` are queried explicitly in `plan()`. We will measure BF16 AG (`3 B/elem`) vs FP32 AG (`4 B/elem`) and 8K vs 16K chunks directly on hardware for both `pp16384` parity and tok/s.
- **H9 (Launch barrier & multi-sync abort/recover)**: Add a host barrier right before BOTH `cudaGraphLaunch` calls; abort and recover ALL active `TpSync` pairs (`tp_dec_`, `tp_mtp_`, `tp_pf_`) together on any error or cancel.
- **M3/M4/M6/M8/M9**: All shared pinned staging uses `cudaHostAllocPortable`; `kshard_stage_` (~898 MiB incl. MTP) added to `reads.planned_ram_bytes` and uploaded via `cudaMemcpy2DAsync` with zero compaction buffer; `Session::bf16` and `PromptPath::bf16`/`gemm_xb` gain an `ldx`/offset parameter for K-split `lat_up` (`K=384, ldx=768`); all `dev1` CUDA calls stay strictly on `TpWorker`; reuse existing `split_peer_ids` + `latent_peer_sum` + `rms_norm_rows` for Phase 2 decode.

## 12. Implementation & Verification Plan

1. **Cross-Lab Audit (Phase 1 Gate)**: Claude Opus 5.5 read-only audit of this design checking sync points, graph capture invariants, MXFP8 alignment, VRAM budget, and layering.
2. **Step 1 (Shared TP Core & Flags)**: Promote `tp_sync.cuh`/`tp_allreduce.cu`/`tp_head.cu`/`tp_prompt_coord.hpp`, add `tp_sliced_*_f32` and `native_mxfp8_mmvq_strided`, enable `GpuModes::tensor = 2` in `mistral5/adapter.cpp`, update `data/flags.toml` and `docs/models/mistral5.md`, verify `check_model_layering.py` and `tp_allreduce_parity`.
3. **Step 2 (TP=2 Load, Decode `--spec 0`, then `--spec 4..8` + CUDA Graphs)**: Implement `TpWorker`, sharded weight load, `TpExpertStore`, TP=2 `Session::forward` + `draft_chain` + `tp_head` gather.
4. **Step 3 (TP=2 Overlapped Prefill)**: Implement dual-GPU `PromptPath` with 50/50 expert compute + dual-link RAM staging + `tp_sliced_*_f32`.
5. **Step 4 (`mistral5_tp2_parity` Gate)**: Build parity binary verifying 1-GPU vs TP=2 logit parity (max abs diff + cosine similarity) and exact greedy token identity (`--seed 1`, temp 0) across `conv`, `struct`, `prose`, and `pp16384`.
6. **Step 5 (`nsys` Profile, Fusion & Overlap Optimization)**: Profile both GPUs with `nsys`, fuse `latent_partial_sum + tp_allreduce_f32 + lat_norm` and `add + tp_allreduce_f32`, overlap next-block projections during sliced prefill all-reduce, tune `--spec 4..8` and reserves.
7. **Step 6 (Final Hard Gates)**: Full benchmark table in `m5_tp2_results.md`, verify all 4 hard gates pass (`ctest`, `mistral5_tp2_parity`, `basalt-bench` targets, `tools/mistral5_long_gate.py`).
