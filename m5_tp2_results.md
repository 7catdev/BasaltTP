# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch**: `m5-tp2` (branched from `v090-unified`, commit `593925d9`)
- **Final Code Commit**: `e48e585e0` (audit-fixed; Wave 5 cleanup `237ac0888`)
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, 70 SMs, PCIe 5.0 x8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.8 GiB)
- **Workflow (`drivercode`)**: Gemini Neon (driver/integrator/profiler) + Gemini Helium (`gemini-helium`, effort `high`) prefill/scouting workers + Claude Opus 5.5 (`claude-opus-5-5`, effort `high`/`xhigh`) kernel builders & cross-lab CUDA/sync auditors.

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8 --seed 1`, 330 W)

Command:
```bash
./bin/basalt-bench --model /home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

| Test | Peer Baseline (`m5-final-tuned`) | RTX 5090 Reference | Wave 4 (`49c5918f`) | **Wave 5 Final (`237ac0888` / `e48e585e0`, `-r 2`)** | Run 1 / Run 2 (Peak) | vs Peer | vs RTX 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 10,047 | 11,620 | 16,677 ± 344 | **`18,409 ± 32` tok/s** | `18,432 / 18,386` (`18,455`) | **+83.2%** (`1.83×`) | **+58.4%** |
| **`pp65536`** | 9,884 | 11,620 | 16,520 ± 36 | **`20,112 ± 87` tok/s** | `20,174 / 20,051` (`20,174`) | **+103.5%** (`2.03×`) | **+73.1%** |
| **`tg conv`** | 194.8 | 283 | 326 ± 0 | **`322 ± 10` tok/s** | `315.1 / 328.8` (`333.2`) | **+65.3%** (`1.65×`) | **+13.8%** |
| **`tg struct`** | 341.4 | 447 | 560 ± 7 | **`555 ± 16` tok/s** | `566.6 / 544.4` (`574.1`) | **+62.6%** (`1.63×`) | **+24.2%** |
| **`tg prose`** | 180.3 | 268 | 325 ± 9 | **`319 ± 8` tok/s** | `312.8 / 324.3` (`324.8`) | **+76.9%** (`1.77×`) | **+19.0%** |

*Note on `tg struct` variance: live dynamic expert promotion can shift greedy `struct` between the ~7,440-token branch (`566.6–574.1 tok/s`) and the ~7,777-token branch (`544.4 tok/s`).*

---

## Official Mistral 5 Quality Suite (KLD vs vLLM BF16 Ground Truth)

Reference: `/home/cow/basalt/quality-bases/ref_mistral5_nano_assistant.safetensors` (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536`).

| Build / Slice | Rows | Mean KLD | Top-1 Agreement | PPL Ratio | Notes |
|---|---:|---:|---:|---:|---|
| Official 1× RTX 5090 (`--kv fp8`, `docs/precision/mistral5.md`) | 491,059 (`all` / `long`) | `0.00601` / `0.0100` | `97.32%` | `1.0053` | Upstream single-card reference |
| Wave 4 (`4187e1f2`) — 21-conv smoke | 26,133 | `0.004730 ± 0.000404` | `97.42%` | `1.0039` | Pre-Wave-5 baseline |
| Wave 4 (`4187e1f2`) — 7 long convs (`410..416`, `9.2K–33.5K`) | 12,530 | `0.009560` | `96.65%` | `1.0092` | Pre-Wave-5 baseline |
| **Wave 5 Final (`237ac0888`) — 21-conv smoke** | **26,133** | **`0.004814 ± 0.000374`** | **`97.42%`** | **`1.0039`** | `0.000000` paired diff vs Wave 5C (`0.2σ` vs Wave 4) |
| **Wave 5 Final (`237ac0888`) — 7 long convs (cold tier)** | **12,530** | **`0.009190 ± 0.000255`** | **`96.85%`** | **`1.0087`** | **`-0.000370` BETTER than Wave 4, beats 5090 `0.0100`** |
| **Wave 5 Final (`237ac0888`) — 7 long convs (post-21-conv live tier)** | **12,530** | **`0.009674 ± 0.000451`** | **`96.78%`** | **`1.0091`** | Paired `top1 +0.10%` vs Wave 5C |
| *Rejected* W4A4 `W_up` (`mxf4nvf4 2X`) — 7 long convs | 12,530 | `0.017332 ± 0.000574` | `95.54%` | `1.0180` | `+0.008143` (`20.7σ` regression) -> **REJECTED & deleted** |

---

## Optimization Trajectory

| Milestone | Commit | `tg conv` | `tg struct` | `tg prose` | `pp16384` | `pp65536` | Key Engineering Changes |
|---|---|---:|---:|---:|---:|---:|---|
| Peer baseline (`m5-final-tuned`) | — | 194.8 | 341.4 | 180.3 | 10,047 | 9,884 | Single-card dense + peer experts (`87.2% / 14.2%` GPU util) |
| First-cut TP=2 | `e7cb7c6b` | 223.3 | 429.1 | 239.4 | 8,875 | 9,089 | Initial 50/50 dense + 50/50 disjoint `TpExpertStore` + FP32 prefill AR |
| Phase 3 TP=2 + Audit | `a769c1fc` | 260 | 443 | 254 | 12,671 | 11,716 | Fused `tp_ar_stream_step`, `tp_latent_merge_allreduce_norm`, `split_card_mib=160` (7,512 GPU experts), AVX-512 `mxfp4_512_relu2_cap`, BF16 sliced prefill AR, `warm_rank` |
| Waves 1–3 Moonshot | `f3d93313` | ~278 | ~465 | ~275 | ~14,100 | ~14,000 | Basalt 0.10.0 96-token 2-CTA/SM `moe_mxfp8` + L2 swizzle + `fast_tanh`, sharded draft screen, `bf16_f32_mmvf_xs`, hybrid TMA `gdp_scan_prompt_tp2`, 8-head `sdsa_attend`, fused `[router; lat_down]`, graph-captured settle, `S>1` 16K prefill overlap |
| Wave 4A–4D + Audit | `49c5918f` | 326 ± 0 | 560 ± 7 | 325 ± 9 | 16,677 ± 344 | 16,520 ± 36 | TMA `mx8_dense`, col-major ReLU² sparse `W_down` (`mxfp4_down_sparse.cuh` + `Product::colmajor_w4`), BF16 decode AR wire, split `mx_vhead` + `tp_allmax_f32` global cutoff sync, `Q8_0+BF16` sliced P2P AR, `gdp_scan_tc`, `step_pf_v4`, 8-warp stable `moe_sort` |
| **Wave 5A–5F + Audit** | **`e48e585e0`** | **322 ± 10** (`333.2` pk) | **555 ± 16** (`574.1` pk) | **319 ± 8** (`324.8` pk) | **18,409 ± 32** | **20,112 ± 87** | Sequence-parallel 3-stream prefill residual (`prompt_tp2_sp.hpp`, single-rounding Q8_0 reduce-scatter + `sp_pre_next` own-slice overlap across all GDP/SDSA+MoE blocks + multi-pass `S>1`), SM120 `m16n8k32` INT8/FP8 TC `sdsa_attend_rows` (4-CTA `h8_sel`), 1-pass exact sampled-threshold `idx_topk` (`sdsa_sampled.cuh`) + 16B `cp.async.cg` `idx_scores`, `mx8_dense::dense_relu2_mxfp8`, `PackedPre` `gdp_scan_tc`, `859 GB/s` `gdp_conv_prep_gram_prompt`, `warm_sdsa_pf` + `warm_tp_exchange` (0 Run-1 stall), striped block-128 LM head + `top_k` `keep_mode`, greedy-only Draft-in-Verify, bit-exact fused `native_mxfp8_mmvq_relu2_q8_1`, `--suffix-draft` CLI; zero engine `getenv` knobs & zero dead code |

---

## Wave 5 Empirical Ablation Notes (Rejected & Deleted)

- **D3 producer-fused P2P AR push (`native_mxfp8_mmvq_tp_push` / `bf16_gemv_fp32_mmvf_add_tp_push`)**: measured 7–14% slower in microbench and `-13 to -22 tok/s` end-to-end (`conv 315 / struct 542 / prose 310`) due to epilogue fence/register pressure; deleted (kept winning bit-exact `native_mxfp8_mmvq_relu2_q8_1`).
- **SM120 `mxf4nvf4 2X` W4A4 prefill `W_up`**: `+2.4%` prefill (`pp65536 = 20,562`) at the cost of `+0.00814` (`20.7σ`) long-context KLD regression (`0.00919 -> 0.01733`); deleted.
- **W5D-2 decode experiments**: `tp_moe_route_plan_ring_q8` (`-14.5 tok/s`), `tp_ar_attn_moe_stream_step` (`-9 tok/s`), `10/16` GPU-1 skew (`-8 tok/s`), merged settle (`-7 tok/s`), sampled DIV (lower draft len), and dead `bf16_streams` prefill kernels; all deleted cleanly.
- **All temporary `BASALT_M5_TP_*` / `BASALT_M5_GDP_*` engine env knobs**: stripped per `CONTRIBUTING.md` (`grep getenv src/models/mistral5/` hits test harnesses only).

---

## Final Cross-Lab Audit & Verification Gate Results (Commit `e48e585e0`)

1. **Claude Opus 5.5 (`xhigh`) Final Cross-Lab Audit (`ctx_8410837f5131`)** on `4187e1f2..237ac0888` (41 files):
   - **0 CRITICAL, 0 memory-safety / deadlock / aliasing / wrong-output bugs** across SP prefill, striped LM head, Draft-in-Verify, SM120 TC attention, sampled top-k, `PackedPre` `gdp_scan_tc`, `mx8_dense` ReLU², and `native_mxfp8_mmvq_relu2_q8_1`.
   - Resolved in `e48e585e0`: `H1`/`M3` (`docs/precision/mistral5.md` updated with TP=2 prefill precision & official KLD results), `M1` (`prefill_tp2_ops_test_sp.inc` stderr -> stdout so `check_stderr_logging.sh` passes), `M2` (deleted all 5 dead BF16-streams kernels), `L2` (NaN canonicalization in `order_key`), `L3` (accurate DIV comments), `N1` (`mx_mmvq_relu2_q8_1_kernel` in `tools/pdl_order.allow`), `N2` (`top_k <= kAttnChunk` early return in `h8_sel`).
2. **Clean `-DWERROR=ON -DBUILD_TESTING=ON` Build & Unit/Kernel Tests (`e48e585e0`)**:
   - All 11 targets clean (0 warnings); all 8 test binaries pass (`mistral5_tp_ops_test`, `mistral5_prefill_tp2_ops_test`, `mistral5_sdsa_parity`, `mistral5_kernels_parity`, `mmvq_mx_parity`, `bf16_gemv_parity`, `moe_mxfp8_test`, `mx8_dense_test`).
   - All 7 CI static checkers pass: `check_pdl_order.py build`, `check_isa_isolation.py build`, `check_model_layering.py`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `tools/flags/gen.py --check` (`check_file_lines.py` flags only untouched pre-existing `ops.cu` at 1003L).
3. **Full-Model TP=2 Parity & 55K/59K Long-Context Needle Gate**:
   - `./build/mistral5_tp2_parity`: **13/13 ALL PASSED** (`one-token cos=0.9999526`, `frozen pp16384 cos=0.98577 top1=1`, `live pp16384 cos=0.97882 top1=1`, all `spec8` 32/32 exact).
   - `tools/mistral5_long_gate.py` (`--max-context 65536 --kv int8 --spec 8`): **4/4 exact needle retrieval** at 44.6K (depths 0.1/0.5/0.9, `17,243 tok/s` HTTP wall) and **58.7K** (depth 0.5, **`17,545 tok/s` HTTP wall** including answer). Runtime VRAM at 58.7K: `GPU 0: 15,671 / 16,303 MiB (124 MiB free)`, `GPU 1: 15,729 / 16,303 MiB (114 MiB free)`.
