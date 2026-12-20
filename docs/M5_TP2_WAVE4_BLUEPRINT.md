# Mistral 5 Nano TP=2 — Wave 4 "Beyond the Moon" Implementation Blueprint

> **Purpose**: Self-contained, handoff-ready roadmap capturing the verified Wave 1–3 baseline (`m5-tp2 @ 8718bb1b`) and every high-ROI optimization discovered across **`jesdga95/basalt`** (open PRs), **`ValerioDolci/capy-flash`** (v0.18.0–v0.18.1 + PRs #159–#161), and **`Niko1221/Strata`** (`rc-0235` / `sp-mega`). Any agent picking up after compaction or a session switch can execute Wave 4 directly from this spec.

---

## 1. Current Verified State (`m5-tp2 @ 8718bb1b`)

- **Repo / Branch**: `/home/cow/basalt/basalt-m5-v090`, branch `m5-tp2`, HEAD `8718bb1b` (clean tree).
- **Hardware**: 2× RTX 5070 Ti (`16 GiB` each, `sm_120`, 70 SMs, 896 GB/s/card = 1,792 GB/s aggregate, PCIe 5.0 x8 PHB direct P2P), AMD Ryzen 9 9900X (12C/24T AVX-512 / AVX-512 BF16 / AVX-512 VNNI), 123 GiB DDR5.
- **Model**: `/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.8 GiB, 95B-A7B, 512 experts/layer × 28 MoE + 1 MTP, `E=3072`, `LT=768`, `V=262144`).
- **Benchmark Oracle**:
  ```bash
  ./bin/basalt-bench --model /home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt \
    -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
    --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
  ```

### Performance Progression vs. Baselines & External Engines

| Milestone / Engine | Hardware | `pp16384` | `pp65536` | `tg conv` | `tg struct` | `tg prose` |
|---|---|---:|---:|---:|---:|---:|
| `Niko1221/Strata` (rc-0235) | 1× RTX 5090 (32 GiB) | 6,847 | — | ~222 | — | — |
| `ValerioDolci/capy-flash` v0.18.1 | 2× 16 GiB RTX 50-series TP=2 | — | — | — | — | 144.2 |
| Basalt peer baseline (`m5-final-tuned`) | 2× RTX 5070 Ti (peer) | 10,047 | 9,884 | 194.8 | 341.4 | 180.3 |
| Basalt RTX 5090 reference | 1× RTX 5090 (32 GiB) | 11,620 | 11,620 | 283 | 447 | 268 |
| Original TP=2 (`366612b1`) | 2× RTX 5070 Ti (TP=2) | 12,671 ± 69 | 11,716 ± 33 | 260 ± 1 | 443 ± 12 | 254 ± 3 |
| Wave 1 (Basalt 0.10.0 port, `3d9ca446`) | 2× RTX 5070 Ti (TP=2) | 12,924 ± 24 | 12,054 ± 31 | 262 ± 1 | 452 ± 4 | 249 ± 7 |
| Wave 2 (`d7037a69` + FP8 AR) | 2× RTX 5070 Ti (TP=2) | 14,354 ± 39 | 12,942 ± 10 | 259 ± 10 | 459 ± 0 | 256 ± 7 |
| **Wave 3 (`8718bb1b`, current HEAD)** | **2× RTX 5070 Ti (TP=2)** | **14,954 ± 181** (pk **15,082**) | **13,942 ± 7** | **261 ± 10** (pk **268.1**) | **473 ± 3** (pk **474.8**) | **267 ± 4** (pk **269.7**) |
| **Wave 4 Projected Target** | **2× RTX 5070 Ti (TP=2)** | **16,200 – 17,000+** | **15,000 – 16,000+** | **295 – 310+** | **525 – 550+** | **295 – 310+** |

### Verified Quality & Utilization on `8718bb1b`
- **Dual-GPU balance**: Decode union kernel busy **94.3% GPU 0 / 94.1% GPU 1** (vs 87.2% / 14.2% in peer mode). Prefill **92.0% GPU 0 / 91.7% GPU 1** (97%+ after Run-1 `warm_rank_pf` fix).
- **Parity**: `mistral5_tp2_parity` **13/13 ALL PASSED** (`one-token cos=0.9999583`, `frozen pp16384 16/16` exact greedy, `spec8 conv/struct/prose 32/32`, `spec8 live:cv cos=0.9994878`).
- **Long-context needle**: `tools/mistral5_long_gate.py --tokens 55000 --depths 0.1,0.5,0.9` **3/3 PASS** (44.6K real tokens in 4 s, 12,695 tok/s E2E).
- **Static checks**: `check_pdl_order` (115/115 audited), `check_model_layering`, `check_cu_includes`, `tools/flags/gen.py --check`, `check_file_lines` (only pre-existing untouched `ops.cu: 1003`) all clean.

---

## 2. Wave 3 `nsys` Bottleneck Attribution (Exact Critical Path)

### Decode (`conv + struct`, GPU 0 non-PDL-overlapped net time)
1. **`mx_mmvq_kernel`** — **42.0%** (`8,320 ms` gross / `5,148 ms` net):
   - `gdp.in` (`3,247 ms`), `gdp.out`+`sh_down` (`1,477 ms`), **LM head** (`grid=8192`: **`1,267 ms`**, `480 µs/window`!), `sh_up` (`868 ms`), `sdsa.out`+`mlp.down` (`574 ms`), `sdsa.qkv` (`468 ms`).
2. **`native_gu_staged` + `native_down_staged`** — **22.3%** (`5,320 ms` GPU 0 / `4,764 ms` GPU 1).
3. **`tp_latent_ar_norm_kernel`** — **7.8%** (`2,027 ms` gross, `9.5 µs` p50, **`1,206 ms` in `>50 µs` CPU doorbell tail**).
4. **`tp_ar_stream_step_kernel`** — **6.7%** (`1,850 ms` gross / `820 ms` net, 72× FP32 AR+stream_step/win).
5. **`bf16_f32_mmvf_xs_kernel`** — **6.0%** (`733 ms` net — already crushed by Worker C in Wave 3!).

### Prefill (`pp16384`, GPU 0)
1. **`gemm_kernel` (`moe_mxfp8.cu`)** — **`370.7 ms`** (~half dense `n=1` MXFP8 projections, ~half routed MXFP4 MoE).
2. **`step_fp8_rows_kernel`** — **`135.0 ms`** (at 90% of HBM bandwidth floor).
3. **`attend_rows_kernel`** — **`97.8 ms`** (120 launches).
4. **cuBLAS `Kernel2`** — **`72.2 ms`** (`lat_down`, `router`, `lat_up`, `gdp.ab`, `idx_kw`).
5. **`gdp_scan_prompt_tp2_kernel`** — **`68.6 ms`** (only 48 CTAs of 70 SMs = 22 SMs idle!).
6. **`gdp_conv_prep_rows_kernel` + `gdp_gram_kernel`** — **`54.1 ms`**.
7. **`idx_scores` + `idx_topk`** — **`31.7 ms`** (scales quadratically at `pp65536` -> ~`200+ ms`!).
8. **`quantize_mxfp8_kernel`** — **`25.2 ms`**.

---

## 3. Cross-Repo Discovery Matrix & Wave 4 Prioritized Stack

### Priority 1 — Decode Rocket Fuel (Target: +35–55 tok/s `conv`/`prose`, +55–80 tok/s `struct`)

#### Item D1: Two-Stage MXFP8 Verify Head (`mx_vhead`) — **`jesdga95/basalt#3508`** (`M4trixm4n`)
- **What**: 2-bit int8 tensor-core proxy screens all vocab rows (`mma.m16n8k32.s8`), then rescores only rows within `VDELTA = 4.0` of each column's top-64 using exact 0-ULP FP16/MXFP8 tensor cores (`mx_vrescore_kernel`).
- **Source files**: `include/basalt/kernels/mx_vhead.hpp`, `src/kernels/cuda/mx_vhead.cu`, `src/models/mistral5/vhead_policy.hpp`, `tests/kernels/mx_vhead_parity.cpp`.
- **TP=2 Adaptation**:
  - Shard the 2-bit proxy 50/50 across Rank 0 and Rank 1: **`131,072` rows/card = only `120 MiB/card`** (half of 1-GPU's 240 MiB!).
  - On Rank 0: run `mx_vhead` into `logits_` (stride `V` — add optional `ld_y` / strided output support or stage into a small `[head, r0]` buffer if `mx_vhead` assumes contiguous `ld_y = n_out`, then `tp_head_finish`!). On Rank 1: run `mx_vhead` into `r1_.logits` (contiguous stride `r1`!), then `tp_head_push`!
  - **Extra TP=2 win**: In `keep_d == 1` (greedy) mode, Rank 1 pushes only top-1 (`16 B`). In `keep_d == 0` (sampled `basalt-bench`!), `mx_vhead` cuts the 480 µs LM head down to **~145 µs** (`-335 µs/window` = **`+6.5–8.5%` decode!**).
  - **Exactness**: Lazy exact recompute via `native_mxfp8_mmvq` whenever `r.logits`, `copy_logits`, or `row_logprobs` is requested (mirroring existing `ensure_full_logits_tp2`).
- **VRAM trade-off check**: `120 MiB/card` costs ~37 expert slots/card (~0.3% VRAM hit rate) while saving **~335 µs/window** (net massive win: `#3508` measured `+5.5% to +8.5%` pinned and up to `+23.4%` auto). Benchmark A/B to confirm net win on 2× 5070 Ti!

#### Item D2: AVX-512 ReLU² 82%-Sparse CPU `W_down` + Fused `W_up` — **`jesdga95/basalt#3406`** (`M4trixm4n`)
- **What**:
  - `mxfp4_512_up_relu2_rows`: computes `relu(cap * tanh(dot / cap))^2` in-register across 4 rows, skipping `tanh` on ~82% negative outputs (**1.40× faster `W_up`**).
  - `mxfp4_permute_down_colmajor` + `mxfp4_512_sparse_down_rows`: permutes RAM `W_down` in place into column-major 32-column groups (0 extra RAM!) and skips zero columns (~82% sparse!) in exact FP32 (**4.83× faster `W_down` at `nt=1`, 2.46× at `nt=2`, 1.91× at `nt=4`, +52.8% CPU pool GB/s!**).
  - `src/core/expert_tier_unpermute.cu`: GPU inverse transpose (`unpermute_mxfp4_down_gpu` / `inplace`) on H2D promotion and pipelined prompt staging!
- **TP=2 Adaptation**:
  - Wire `init_sparse_down` into `TpExpertStore` (`tp_experts.cpp`, RAM tier after `attach()` initial VRAM fill, or permute RAM in parallel on CPU workers while filling initial VRAM!).
  - On `TpExpertStore::issue()` (VRAM promotion) and `TpExpertStore::fill()` (reclaim refill): launch `unpermute_mxfp4_down_inplace_gpu` right after `cudaMemcpyAsync` on `copy_st[0/1]`.
  - On `prompt_tp2_helpers.hpp` (`issue_rank_pf`): launch `unpermute_mxfp4_down_batch_inplace_gpu` right after cold-expert H2D staging on `p.copy` (pipelined behind `p.copied[l & 1]`!).
- **Expected TP=2 Gain**: Cuts our `1,206 ms` CPU doorbell tail in `tp_latent_ar_norm_kernel` by ~2–2.5× -> **`+10–15 tok/s` across `conv`, `prose`, `struct`**, ZERO VRAM cost!

#### Item D3: Pre-PDL Staged MXFP8 MMVQ + `nb >= 96` 32-Warp Dispatch — **`jesdga95/basalt#3225`** (`rezin77`)
- **What**: Stages first weight iterations via plain `__ldg` ahead of `pdl_wait()` (overlapping HBM latency with previous kernel's tail without polluting producer's L2) and lowers 32-warp narrow/wide dispatch threshold from `nb >= 128` to `nb >= 96` (`n_in >= 3072`).
- **Source files**: `src/kernels/cuda/native_mmvq_mx.cu`, `tools/pdl_order.allow` (14 audited entries).
- **TP=2 Adaptation**: **Drop-in** (zero Mistral 5 caller changes, works automatically for `native_mxfp8_mmvq` and check `native_mxfp8_mmvq_strided`!).
- **Expected Gain**: **-4.3% to -4.8%** across all `mx_mmvq_kernel` calls (`42%` of decode) -> **`+1.5–2.0%` decode**, 100% bitwise identical!

#### Item D4: Overlapped `native_gu_staged` + Pipelined 0-Spill `native_down_staged` — **`jesdga95/basalt#3397`** (`Noir-Lime`) + **`#3239`** (`rezin77`)
- **What**:
  - `#3397` (`native_gu_staged_kernel`): overlaps 2nd row pair with a second `cp.async` group, eliminates modulo-4 alignment branch, cuts lane-sum shuffles via transposed butterfly, adds dedicated 2–4 entry path, `__launch_bounds__(256, 4)` (0 stack spills, **-13% to -18%** on `native_gu`).
  - `#3239` (`native_down_staged_kernel<DEP>`): replaces 46 KiB SMEM / 8B-stack single-row kernel with 2-rows/warp double-buffered `cp.async.ca` kernel (**18.9 KiB SMEM, 0 stack spills, 0 `__syncthreads()`, half grid width, triggers `pdl_launch_dependents()`**).
- **Source files**: `src/kernels/cuda/mxfp4_expert_staged.cuh`, `src/kernels/cuda/iq_kernels_launch.cuh`, `src/kernels/cuda/iq_kernels.cu`.
- **TP=2 Adaptation**: **Drop-in** (both `#3397` for `gu` and `#3239` for `down` touch the exact `768 × 4096` Mistral 5 staged kernels — combine `#3397`'s `native_gu_staged_kernel` + `#3239`'s `native_down_staged_kernel` cleanly!).
- **Expected Gain**: **-10% to -15%** on `native_gu + native_down` (`22.3%` of decode) -> **`+2–3%` decode**, 100% bitwise identical!

#### Item D5: L2 Weight Prefetch During TP=2 All-Reduce Spin-Wait — **`ValerioDolci/capy-flash` v0.18.1 (`a8c70e53`)** + **`Niko1221/Strata` (`pf_mode`)**
- **What**: Pass optional `(const void* prefetch_ptr, size_t prefetch_bytes)` to `tp_ar_stream_step_kernel` and `tp_latent_ar_norm_kernel`. Before / during the PCIe P2P / CPU doorbell spin-wait, warps issue `prefetch.global.L2` strided by 128 B over the leading chunk (e.g. up to 8–16 MiB) of the next weight matrix:
  - Attn AR (`tp_ar_stream_step`): prefetch `b.moe.sh_up.w` (or next block's `gdp.in.w` / `sdsa.qkv.w`).
  - Latent AR (`tp_latent_ar_norm`): prefetch `b.moe.lat_up.w`.
  - FFN AR (`tp_ar_stream_step`): prefetch next block's `gdp.in.w` / `sdsa.qkv.w` / `m_.head(rank).w` (last layer).
- **Expected Gain**: Free L2 warming during 8–27 µs PCIe/CPU waits (**+1–2% decode**), 100% bit-exact, ~25 lines of CUDA!

#### Item D6: Doorbell System-Scope Hardening — **`jesdga95/basalt#3271`** (`cumc03`)
- **What**: Publish `ids_m` / `x_m` via `thread_scope_system` relaxed atomics (`st.relaxed.sys.b32`) before `__threadfence_system()` + `st.release.sys(&bell->ring)` in `moe_ring.cu`, and snapshot `ids_m` in `TpExpertStore::Impl::run()`.
- **Expected Gain**: Eliminates theoretical ~1-in-4M PCIe relaxed visibility race; zero perf cost.

---

### Priority 2 — Prefill Rocket Fuel (Target: 16,200–17,000+ `pp16384`, 15,000–16,000+ `pp65536`)

#### Item P1: Persistent TMA MXFP8 Dense Prefill GEMM (`mx8_dense`) — **`jesdga95/basalt#3473`** (`fritskarl`)
- **What**: `prefill::mxfp8::dense` (`src/prefill/mx8_dense.cu`, `include/basalt/prefill/mx8_dense.hpp`) — persistent CTAs, 1 producer warp + 12 consumer warps (32×64), 2-stage TMA + mbarrier ring, 192-token 128B-swizzled activation box, `mma ... kind::mxf8f6f4.block_scale`.
- **Proven speed**: **1.35× to 1.48× faster** than `moe_mxfp8::run` (`n = 1`) — **100% BITWISE IDENTICAL** on all 9 Mistral 5 Nano dense shapes!
- **TP=2 Adaptation**: Wire `mxfp8::dense` into `mx8_pf` (and `mlp_pf`'s `down` projection) in `prompt_tp2_helpers.hpp` whenever `mxfp8::dense_fits(...)` holds (every single TP=2 dense shape `9216, 3072, 2560, 2048, 6144, 512` fits!).
- **Expected Gain**: Cuts ~50–65 ms off our `370.7 ms` `gemm_kernel` -> **`+800–1,000 tok/s` on `pp16384` and `+700–900 tok/s` on `pp65536`**, 100% bit-exact!

#### Item P2: Side-Stream MoE `expert_products` Overlapped with `gdp_scan` — **`jesdga95/basalt#3388`** (`Noir-Lime`)
- **What**: `gdp_scan_prompt_tp2` only launches 48 CTAs on 70 SMs (leaving 22 SMs idle for 68.6 ms). Fork `expert_products` onto `p.moe_st` right when `gdp_scan` starts (after `gdp.in`, `conv_prep`, `gram`), aliasing `p.eb.xq_h` over buffers dead during the mixer (NOT `w.proj`), and join before `finish_lat` / `shared_expert`!
- **Proven speed**: **+6.2% to +6.4% prefill**, byte-for-byte identical!
- **TP=2 Adaptation**: In `prompt_tp2.cpp`, carefully verify `lay_tp_pf_work` buffer non-overlap (`p.eb.xq_h` must NOT alias `w.proj` while `gdp_gate_norm` still reads `w.proj + cc`! Use a dedicated or truly-dead alias, e.g. `w.upd + w.routed + w.xr + w.rlog` region, and ensure `tp_sliced_begin_bf16(w.lat)` starts cleanly after `expert_products` finishes on `moe_st`!).

#### Item P3: SDSA Multi-Tile `idx_scores` + 2-Sweep Direct-Bin `idx_topk` + Single-Launch `sdsa_attend_rows` — **`jesdga95/basalt#3373` + `#3429` + `#3443` + `#3376`** (`Noir-Lime`)
- **What**:
  - `#3373`: Wide `idx_scores` processes up to 8 key tiles per block, converts queries once in registers, pipelines next key tile, and sums all 4 indexer heads in-thread (bit-exact!).
  - `#3429` + `#3443`: 2-sweep radix `idx_topk` reads each score row twice instead of four times, adds keys directly to bins, and reads 1 tile ahead (bit-exact!).
  - `#3376`: Batches `idx_topk` picks up to 1,024 rows side-by-side and runs ONE `sdsa_attend_rows` launch per 1,024 rows instead of per score pass (bit-exact!).
- **Source files**: `src/models/mistral5/kernels/sdsa.cu`, `src/models/mistral5/kernels/sdsa_topk.cuh`, `src/models/mistral5/prompt_tp2.cpp`.
- **Expected Gain**: **+300–600 tok/s** on `pp65536` (and minor win on `pp16384`), 100% bit-exact!

#### Item P4 (Stretch — if pushing past 17,000+ `pp16384`!): Chunk-16 Tensor-Core Gated DeltaProduct Prefill — **`ValerioDolci/capy-flash`** (`src/ops/gated_delta_product/chunked/{common.cuh,prepare.cu,recurrence.cu}`)
- **What**: Replaces scalar FP32 per-token `gdp_scan_prompt_tp2` (`68.6 ms`) with a 2-kernel chunk-16 (`48` sub-steps/chunk) Blackwell Tensor-Core WY recurrence holding FP32 state `S^T` in MMA accumulators, using `BF16` + `TF32` MMA + `movmatrix.m8n8.trans` + `BF16 hi+lo` split (`~2^-17` precision) + 3-stage pipeline!
- **Note**: Check `capy-flash` license (`NOTICE` / `LICENSE`) before borrowing any code; implement clean-room following Basalt's `gdp_scan_prompt_tp2` tensor layout (`conv`, `ab`, `state`, `out`) and verify parity (`max_abs < 1e-3`, 55K needle 3/3 pass).
- **Expected Gain**: Drops `gdp_scan` from `68.6 ms` -> `~15–20 ms` (**`-50 ms` = `+800 tok/s` on `pp16384` and `+700 tok/s` on `pp65536`!**).

#### Item P5 (Optional Cleanup): Fused `gdp_gate_norm` -> MXFP8 Planes — **`jesdga95/basalt#3474`** (`fritskarl`)
- **What**: Share `block_scale` helper in `include/basalt/prefill/mxfp8_round.cuh` and let `gdp_gate_norm` write `gdp.out`'s MXFP8 activation planes directly, eliminating 32 `quantize_mxfp8_kernel` calls (`~12 ms` saved on `pp16384`, bit-exact!).

---

## 4. Parallel Execution Plan for Wave 4 (`drivercode` Multi-Agent Orchestration)

> **Prerequisite**: Finish and apply all CRITICAL/HIGH fixes from the active Wave 1–3 Opus `xhigh` audit (`ctx_0050e457c4ac`, report at `/tmp/m5_moonshot_audit.md`) FIRST!

### Wave 4A — 3 Parallel Disjoint Kernel Workers (Zero File Overlap!)
Create 3 git worktrees from post-audit `m5-tp2` HEAD:
1. **Worker 4-A (`claude-opus-5-5 high`)** — **GPU Decode Kernels (`#3225` + `#3397` + `#3239` + `#3508` kernel + `#3271`)**:
   - Allowlist: `src/kernels/cuda/native_mmvq_mx.cu`, `tools/pdl_order.allow`, `src/kernels/cuda/mxfp4_expert_staged.cuh`, `src/kernels/cuda/iq_kernels_launch.cuh`, `src/kernels/cuda/iq_kernels.cu`, `include/basalt/kernels/mx_vhead.hpp`, `src/kernels/cuda/mx_vhead.cu`, `tests/kernels/mx_vhead_parity.cpp`, `src/models/mistral5/kernels/moe_ring.cu`, `cmake/core_libs.cmake`, `cmake/tests_runs_kernels.cmake`.
   - Note: Also add optional `ld_y` (row stride) to `mx_vhead` so Rank 0 writes directly into `logits_` (stride `V`) with zero extra copy!
   - Verify: `mmvq_mx_parity`, `native_expert_parity --gateless`, `mx_vhead_parity`, `check_pdl_order`, `check_model_layering`, `check_cu_includes`, `check_file_lines`.
2. **Worker 4-B (`claude-opus-5-5 high`)** — **CPU Sparse ReLU² AVX-512 + GPU Unpermute (`#3406`)**:
   - Allowlist: `include/basalt/kernels/cpu/mxfp4_avx512.hpp`, `src/kernels/cpu/mxfp4_avx512.cpp`, `include/basalt/kernels/cpu/native_expert.hpp`, `src/kernels/cpu/native_expert.cpp`, `src/kernels/cpu/pool.cpp`, `src/kernels/cpu/x86_absent.cpp`, `include/basalt/core/expert_tier_unpermute.hpp` (or `expert_tier.hpp`), `src/core/expert_tier_unpermute.cu`, `tests/kernels/cpu/mxfp4_cpu_rows_test.cpp`.
   - Note: Keep `cmake/core_libs.cmake` edits cleanly isolated (or let Coordinator add `mx_vhead.cu` + `expert_tier_unpermute.cu` + `mx8_dense.cu` to `cmake/core_libs.cmake` in one conflict-free merge!).
   - Verify: `mxfp4_cpu_rows_test`, `native_expert_parity --mxfp4`, `pool_native_test`, `check_isa_isolation.py`, `check_file_lines`.
3. **Worker 4-C (`gemini-helium high`)** — **Prefill TMA MXFP8 Dense + SDSA Indexer (`#3473` + `#3373` + `#3429` + `#3443`)**:
   - Allowlist: `include/basalt/prefill/fp8_tma/common.cuh`, `src/prefill/i8_gemm.cu`, `include/basalt/prefill/moe_mxfp8.hpp`, `src/prefill/moe_mxfp8.cu`, `include/basalt/prefill/mx8_dense.hpp`, `src/prefill/mx8_dense.cu`, `tests/kernels/mx8_dense_test.cpp`, `src/models/mistral5/kernels/sdsa.cu`, `src/models/mistral5/kernels/sdsa_topk.cuh`, `src/models/mistral5/kernels/sdsa_parity.cpp`.
   - Verify: `mx8_dense_test`, `moe_mxfp8_test`, `mistral5_sdsa_parity --topk`, `check_pdl_order`, `check_model_layering`, `check_file_lines`.

### Wave 4B — Coordinator TP=2 Wiring & A/B Benchmarking
1. Merge 4-A, 4-B, 4-C into `m5-tp2`, wire `cmake/core_libs.cmake` & `cmake/tests_runs_kernels.cmake`, remove worktrees.
2. Wire into Mistral 5 TP=2 (keeping every file `<= 1,000` lines!):
   - `model_tp2.cpp` + `session_tp2.cpp` + `session_decode.cpp`: Sharded 50/50 `mx_vhead` (`120 MiB/card`) + lazy exact recompute on `r.logits`/`copy_logits`/`row_logprobs`.
   - `tp_experts.cpp` + `prompt_tp2_helpers.hpp`: `#3406` sparse col-major RAM `W_down` + GPU inverse unpermute on promotion/refill/prompt staging + `#3271` `ids_m` snapshot.
   - `tp_ops.cu` + `session_tp2.cpp`: `capy-flash`-style L2 weight prefetch inside `tp_ar_stream_step` & `tp_latent_ar_norm`.
   - `prompt_tp2_helpers.hpp` + `prompt_tp2.cpp`: `mxfp8::dense` (`#3473`) in `mx8_pf`, single-launch `sdsa_attend_rows` (`#3376`), side-stream `expert_products` beside `gdp_scan_prompt_tp2` (`#3388`).
3. Run incremental A/B `basalt-bench` (`-r 2`) + `nsys` check.
4. *(Optional Wave 4C)*: If `gdp_scan_prompt_tp2` is still >40 ms after `#3388` overlap, dispatch a dedicated Helium worker to build a clean-room chunk-16 Tensor-Core GDP prefill kernel (inspired by `capy-flash`) + `#3474` fused `gdp_gate_norm -> MXFP8 planes`.

### Wave 4 Final Verification Gates (Mandatory Before Finishing!)
1. **Cross-Lab Final Audit**: `claude-opus-5-5 --effort xhigh` read-only audit over full Wave 4 diff; fix all CRITICAL/HIGH findings.
2. **Gate 1 (Builds & Tests)**: `cmake --build build` + `ctest --test-dir build -R "mistral5|tp_allreduce|vram_reserve|moe_mxfp8|mmvf_multi|mx8_dense|mx_vhead|mxfp4_cpu" --output-on-failure` + `./build/native_expert_parity --mxfp4 --gateless` + all 6 static checkers (`check_pdl_order`, `check_file_lines`, `check_model_layering`, `check_cu_includes`, `check_isa_isolation`, `tools/flags/gen.py --check`).
3. **Gate 2 (Parity & Long-Context Quality)**: Full `./build/mistral5_tp2_parity` ALL PASSED + `tools/mistral5_long_gate.py --tokens 55000 --depths 0.1,0.5,0.9` 3/3 PASS (plus `--tokens 72000` ~59K near-64K stress!).
4. **Gate 3 (Exact `-r 2` Benchmark & `nsys`)**: Exact `basalt-bench` oracle + `nsys` dual-GPU balance check.
5. **Gate 4 (Results & Cleanup)**: Log complete Wave 1–4 table in `m5_tp2_results.md`, commit cleanly on `m5-tp2`, remove `/tmp/m5_*` temp files and child worktrees, verify clean `git status`.

---

## 5. Broader Ecosystem Survey (TensorRT-LLM, FlashInfer, SGLang, vLLM, llama.cpp, Strata)

Beyond `jesdga95/basalt` and `ValerioDolci/capy-flash`, a full GitHub sweep of `NVIDIA/TensorRT-LLM`, `flashinfer-ai/flashinfer`, `sgl-project/sglang`, `vllm-project/vllm`, `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp`, `turboderp-org/exllamav3`, `Niko1221/Strata`, and `blake-snc/sm121-kernels` confirmed that our Wave 3+4 architecture is already ahead of every open-source engine on 2× 16 GB Blackwell (`sm_120`), and surfaced **four bonus stretch ideas + one critical `sm_120` hardware safety rule**:

1. **Fused Persistent `fc1 + ReLU² + fc2` Routed MoE Decode Kernel (`TRT-LLM#24188` MERGED, `flashinfer#8634`)**:
   - Keeps the `[4096]` intermediate hidden state in SMEM/registers inside a single persistent SM120 launch instead of writing/reading `w.ex_scr` (`relu2_q8_1_entries_kernel` = `102.6 ms` net + HBM round-trip) between `native_gu_staged` and `native_down_staged`. Stretch Wave 5 candidate after `#3397` + `#3239`.
2. **MXFP4 DSA Indexer K Cache (`vllm#75877`, `sglang#59122`)**:
   - Mistral 5's SDSA indexer K cache is replicated on both GPUs (`~409 MiB/card` at 64K). Compressing indexer keys from FP8 to MXFP4 halves replicated indexer VRAM (**frees ~200 MiB/card = +63 more resident VRAM experts per card -> cuts CPU doorbell misses further**) and halves `idx_scores` HBM bandwidth. (Opt-in precision trade-off — verify 55K needle gate before making default.)
3. **2D Raster Order Selection for `mx8_dense` (`flashinfer#11024`)**:
   - Choosing M-major vs N-major CTA raster order per `(M, N)` shape improves L2 hit rate on Blackwell `sm_120` dense GEMMs (`mx8_dense.cu`).
4. **Already Beaten / Redundant External Ideas**:
   - `vllm#71239` (sliced PCIe BF16 all-reduce overlapped with mHC, `+7.95%`): already surpassed by our FP8 (`1.03125 B/elem`) sliced P2P AR + `S > 1` cross-chunk overlap.
   - `Niko1221/Strata` (`sp-mega` early shared expert + parallel `lat_down`): already surpassed by our Wave 2/3 fused `router+lat_down` x-stationary pair + overlapped `moe_local` behind GDP/SDSA + `shared_expert`.
   - `capy-flash` PRs `#159`/`#160`/`#161`: already surpassed by our native MXFP8 `gdp.in`, Wave 3 `bf16_f32_mmvf_xs_kernel`, and 2-layer-ahead FP8 direct P2P prefill.
5. **⚠️ CRITICAL `sm_120` Hardware Invariant (`capy-flash` v0.18.0, `flashinfer#9759/#9760/#9761/#11055`, `TRT-LLM#22850/#22852/#22853`)**:
   - Whenever a TMA kernel (`gdp_scan_prompt_tp2`, `mx8_dense`, or a future chunk-16 Tensor-Core GDP kernel) runs **concurrently with another CUDA stream on the same SM** (such as `#3388`'s side-stream `expert_products`!), shared-memory reads MUST be ordered by a read-scoped async proxy fence (`fence.proxy.async.shared::cta`) before the next TMA stage refill, or `sm_120` can race and corrupt a stage tile. Verify this invariant explicitly in Wave 4!

