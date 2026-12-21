# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch**: `m5-tp2-v012-turbo` (`v0.1.2-mistral5-tp2` release candidate)
- **Final Code Commit**: `6d500ed60` (`v0.1.2-mistral5-tp2`: Spec=32 + lossless forecasters + Packs A–G1 + Opus 5.5 `xhigh` audit fixes + 3D TMA `dense_paired`)
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, 70 SMs, PCIe 5.0 ×8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB)

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4 --seed 1`, 330 W)

Command:
```bash
./bin/basalt-bench --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4
```

| Test | Peer Baseline (`m5-final-tuned`) | RTX 5090 Reference* | `v0.1.1` (`0bff0f016`, `--spec 8`) | **`v0.1.2` Portable (`6d500ed60`, `--spec 4`, `-r 2`)** | `v0.1.2` `znver5+LTO` (`-r 2`) | vs Peer | vs RTX 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 10,047 | 11,620 | 19,071 ± 138 | **`19,107 ± 17` tok/s** (`19,573` cold) | **`19,144 ± 0`** | **+90.2%** (`1.90×`) | **+64.4%** |
| **`pp65536`** | 9,884 | 11,956 | 20,677 ± 56 | **`20,825 ± 21` tok/s** (`20,847` cold) | **`20,840 ± 62`** (`20,884` pk) | **+110.7%** (`2.11×`) | **+74.2%** |
| **`tg conv`** | 194.8 | 283 | 345 ± 3 | **`349 ± 2` tok/s** (`351.1` pk) | `339 ± 0` (`8.05 ms/win`) | **+79.2%** (`1.79×`) | **+23.3%** |
| **`tg struct`** | 341.4 | 447 | 587 ± 10 | **`1,607 ± 2` tok/s** (`1,608.1` pk) | `1,555 ± 8` | **+370.7%** (`4.71×`) | **+259.5%** (`3.60×`) |
| **`tg prose`** | 180.3 | 268 | 339 ± 6 | **`343 ± 0` tok/s** (`343.6` pk) | `343 ± 5` (`346.5` pk) | **+90.2%** (`1.90×`) | **+28.0%** |

*\*Upstream single-card RTX 5090 (400 W) reference from `docs/models/mistral5.md` (`--kv int8 --spec 4`). Warm `T=32` code-edit burst on `v0.1.2` TP=2 hits **`2,120.3 tok/s`** (`15.09 ms/win`). Single-GPU (`--gpu 0 --kv int8 --max-context 65536 --spec 4 --seed 1`, `-r 2`) on `6d500ed60`: `pp16384 = 8,142 ± 362` (`8,398` pk), `tg conv = 126 ± 1`, `tg struct = 428 ± 14` (`437.5` pk), `tg prose = 136 ± 0`.*

---

## Official Mistral 5 Quality Suite (KLD vs vLLM BF16 Ground Truth)

Reference: `ref_mistral5_nano_assistant.safetensors` (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536`).

| Build / Slice | Rows | Mean KLD | Top-1 Agreement | PPL Ratio | Notes |
|---|---:|---:|---:|---:|---|
| Official 1× RTX 5090 (`--kv fp8`, `docs/precision/mistral5.md`) | 491,059 (`all` / `long`) | `0.00601` / `0.0100` | `97.32%` | `1.0053` | Upstream single-card reference |
| Wave 4 (`4187e1f2`) — 21-conv smoke | 26,133 | `0.004730 ± 0.000404` | `97.42%` | `1.0039` | Pre-Wave-5 baseline |
| Wave 4 (`4187e1f2`) — 7 long convs (`410..416`, `9.2K–33.5K`) | 12,530 | `0.009560` | `96.65%` | `1.0092` | Pre-Wave-5 baseline |
| **Wave 5 (`v0.1.0`, `e48e585e0`) — 21-conv smoke** | **26,133** | **`0.004814 ± 0.000374`** | **`97.42%`** | **`1.0039`** | `0.000000` paired diff vs Wave 5C (`0.2σ` vs Wave 4) |
| **Wave 5 (`v0.1.0`, `e48e585e0`) — 7 long convs (cold tier)** | **12,530** | **`0.009190 ± 0.000255`** | **`96.85%`** | **`1.0087`** | `-0.000370` BETTER than Wave 4, beats 5090 `0.0100` |
| **`v0.1.1` (`0bff0f016`) — 21-conv smoke** | **26,133** | **`0.004814 ± 0.000373`** | **`97.42%`** | **`1.0039`** | **`0.000000` diff vs `v0.1.0`** |
| **`v0.1.1` (`0bff0f016`) — 7 long convs (cold tier)** | **12,530** | **`0.009002 ± 0.000334`** | **`96.81%`** | **`1.0090`** | **`-0.000188` BETTER than `v0.1.0`, beats 5090 `0.0100`** |
| **`v0.1.2` (`6d500ed60`) — 21-conv smoke (`--spec 4`)** | **26,133** | **`0.004743 ± 0.000382`** | **`97.42%`** | **`1.0041`** | **`-0.000071` BETTER than `v0.1.1`, beats 5090 `0.00601`** |
| **`v0.1.2` (`6d500ed60`) — 7 long convs (live tier, `--spec 4`)** | **12,530** | **`0.009651 ± 0.000406`** | **`96.75%`** | **`1.0093`** | **Matches `v0.1.0` live (`0.009674`), beats 5090 `0.0100`** |
| **Wave 5 Final (`e48e585e0`) — 7 long convs (post-21-conv live tier)** | **12,530** | **`0.009674 ± 0.000451`** | **`96.78%`** | **`1.0091`** | Paired `top1 +0.10%` vs Wave 5C |
| *Rejected* W4A4 `W_up` (`mxf4nvf4 2X`) — 7 long convs | 12,530 | `0.017332 ± 0.000574` | `95.54%` | `1.0180` | `+0.008143` (`20.7σ` regression) -> **REJECTED & deleted** |

---

## Optimization Trajectory

| Milestone | Commit | `tg conv` | `tg struct` | `tg prose` | `pp16384` | `pp65536` | Key Engineering Changes |
|---|---|---:|---:|---:|---:|---:|---|
| Peer baseline (`m5-final-tuned`) | — | 194.8 | 341.4 | 180.3 | 10,047 | 9,884 | Single-card dense + peer experts (`87.2% / 14.2%` GPU util) |
| First-cut TP=2 | `e7cb7c6b` | 223.3 | 429.1 | 239.4 | 8,875 | 9,089 | Initial 50/50 dense + 50/50 disjoint `TpExpertStore` + FP32 prefill AR |
| Phase 3 TP=2 + Audit | `a769c1fc` | 260 | 443 | 254 | 12,671 | 11,716 | Fused `tp_ar_stream_step`, `tp_latent_merge_allreduce_norm`, `split_card_mib=160` (7,512 GPU experts), AVX-512 `mxfp4_512_relu2_cap`, BF16 sliced prefill AR, `warm_rank` |
| Waves 1–3 | `f3d93313` | ~278 | ~465 | ~275 | ~14,100 | ~14,000 | Basalt 0.10.0 96-token 2-CTA/SM `moe_mxfp8` + L2 swizzle + `fast_tanh`, sharded draft screen, `bf16_f32_mmvf_xs`, hybrid TMA `gdp_scan_prompt_tp2`, 8-head `sdsa_attend`, fused `[router; lat_down]`, graph-captured settle, `S>1` 16K prefill overlap |
| Wave 4A–4D + Audit | `49c5918f` | 326 ± 0 | 560 ± 7 | 325 ± 9 | 16,677 ± 344 | 16,520 ± 36 | TMA `mx8_dense`, col-major ReLU² sparse `W_down` (`mxfp4_down_sparse.cuh` + `Product::colmajor_w4`), BF16 decode AR wire, split `mx_vhead` + `tp_allmax_f32` global cutoff sync, `Q8_0+BF16` sliced P2P AR, `gdp_scan_tc`, `step_pf_v4`, 8-warp stable `moe_sort` |
| **Wave 5A–5F (`v0.1.0`)** | `e48e585e0` | 322 ± 10 (`333.2` pk) | 555 ± 16 (`574.1` pk) | 319 ± 8 (`324.8` pk) | 18,409 ± 32 | 20,112 ± 87 | Sequence-parallel 3-stream prefill residual (`prompt_tp2_sp.hpp`), SM120 TC `sdsa_attend_rows` (4-CTA `h8_sel`), 1-pass sampled-threshold `idx_topk`, `mx8_dense::dense_relu2_mxfp8`, `PackedPre` `gdp_scan_tc`, striped block-128 LM head, greedy-only DIV, fused `native_mxfp8_mmvq_relu2_q8_1` |
| `v0.1.1-mistral5-tp2` | `0bff0f016` | 345 ± 3 (`347.1` pk) | 587 ± 10 (`595.9` pk) | 339 ± 6 (`343.2` pk) | 19,071 ± 138 | 20,677 ± 56 (`21,069` cold) | Selective upstream cherry-picks (`K=1536/3072/6144` single-wave MXFP8 MMVQ, KV reclaim & reporting, aligned 16B MXFP4 prefill loads, trimmed SDSA final waves, router per-lane weights, 3-stripe `moe_ring`, atomic `moe_plan` bitmask, tekken tokenizer, grammar/serve fixes), side-stream overlapped latent AR + `lat_up` via `tp_lat` & fused MTP FFN AR+norm+Q8, priority-preserving captured graphs, fused `W_down` scatter-add + `-660 MiB/card` SP arena diet + 4× packed SDSA indexer gather, vectorized `colmajor_w4` `cm_store`, pipelined per-slice SP exchange waits, Opus 5.5 audit fixes (`tp_sp_sync_elems` sizing), and live-serving `mx_vhead` + `DIV` fix (`+12–18 tok/s` unseeded `basalt serve`) |
| **`v0.1.2-mistral5-tp2`** | **`6d500ed60`** | **349 ± 2** (`351.1` pk) | **1,607 ± 2** (`1,608.1` pk; `2,120.3` T=32 burst) | **343 ± 0** (`343.6` pk) | **19,107 ± 17** (`19,573` cold) | **20,825 ± 21** (`20,847` cold) | Widened 32-row verify window + lossless record/numeric/edit/rejoin suffix forecasters (`--spec 4`), 3D+2D TMA `mx8_dense::dense_paired` (1.32–1.38× on 40 paired `sh_down`/`mlp.down` GEMMs for TP=2 and 1-GPU), paired-head SM120 FP8 Tensor Core SDSA indexer panels (`idx_panels`/`idx_panel_scores`), sparse paired MXFP8 `pair_down` + single-pass `full32` GEMV, `prmt.b32` E2M1 unpack + half-warp `up+ReLU²+mask`, fused `moe_plan_q8`, hybrid bit-exact `router_select_latent` (16/32 rows), `rms_norm_pair`/`rms_norm_sum`, widened 32-row `mmvf_xs`, `DraftPolicy` hysteresis, compact exact sampler (`try_sample_compact`), AVX-512 `decode_pair` + `YieldSpin`, opt-in `release-znver5-lto` preset, and Opus 5.5 `xhigh` audit fixes (`aa0c281fb`) |

---

## Wave 5 Empirical Ablation Notes (Rejected & Deleted)

- **D3 producer-fused P2P AR push (`native_mxfp8_mmvq_tp_push` / `bf16_gemv_fp32_mmvf_add_tp_push`)**: measured 7–14% slower in microbench and `-13 to -22 tok/s` end-to-end (`conv 315 / struct 542 / prose 310`) due to epilogue fence/register pressure; deleted (kept winning bit-exact `native_mxfp8_mmvq_relu2_q8_1`).
- **SM120 `mxf4nvf4 2X` W4A4 prefill `W_up`**: `+2.4%` prefill (`pp65536 = 20,562`) at the cost of `+0.00814` (`20.7σ`) long-context KLD regression (`0.00919 -> 0.01733`); deleted.
- **W5D-2 decode experiments**: `tp_moe_route_plan_ring_q8` (`-14.5 tok/s`), `tp_ar_attn_moe_stream_step` (`-9 tok/s`), `10/16` GPU-1 skew (`-8 tok/s`), merged settle (`-7 tok/s`), sampled DIV (lower draft len), and dead `bf16_streams` prefill kernels; all deleted cleanly.
- **All temporary `BASALT_M5_TP_*` / `BASALT_M5_GDP_*` engine env knobs**: stripped per `CONTRIBUTING.md`.

- **DFlash2 drafter evaluation (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, 5-layer NVFP4, `block_size=16`)**: fully implemented and tuned down to `695 µs` GPU0 draft graph (~71% GDDR7 HBM roofline, `early_commit` hidden behind verify head, `0.004801` smoke KLD, 3/3 47.7K needle checks), but still trailed Mistral 5's native 512-expert MoE MTP + DIV in 10 of 11 regimes (`conv 289 vs 345`, `struct 541 vs 587`, `prose 288 vs 339`, `-132 MiB` VRAM, `-3.5–5.7%` prefill); dropped to keep the engine lean. The live-serving `draw_drafts` `mx_vhead`/DIV fix discovered during evaluation was ported into `v0.1.1`.

---

## Verification Gate Results (`v0.1.2`, Commit `6d500ed60`)

1. **Opus 5.5 `xhigh` Adversarial Audit (`0bff0f016..bc3a881a1`)**:
   - Findings: **0 CRITICAL, 1 HIGH, 3 MEDIUM, 7 LOW, 6 NIT** — all resolved (`aa0c281fb`):
     - **H1**: Exact-shape TP=2 graph warm set (`rows`, `head`, `vhead`, `div`, SDSA key regimes) populated only on successful capture.
     - **M1**: `qwen4exp` gated at `kQwenHeadKeepMaxT = 16` so `TpSync::kHeadMaxT = 32` leaves `qwen4exp` behaviorally unchanged.
     - **M2**: Dropped unreachable Pack G2 midpoint-checkpoint dead code (~700 net lines removed) while keeping active Pack G1 compact sampler.
     - **M3**: Added FP64 `KL(softmax_ref || softmax_tp)` and `top-8` overlap to `mistral5_tp2_parity` for `pp16384` (keeping `cosine >= 0.985` strict on `conv`/`struct`/`prose`).
     - **L1–L7**: Fixed duplicate `capture_ms_` addition, added bounded LRU cap (`16`) on per-bucket TP=2 graphs, fixed narrow `moe_plan_q8` invalid-ID mask + test UB, replaced hardcoded TP=2 `off_card_expert_share()` with real residency + `wide_verify_cap()`, reused accept-time `row_forecast` at begin time, clarified `DraftPolicy` hysteresis constant, and removed dead CPU-pool APIs (`split_for_driver`, `plan_l3_driver_groups`, `idle_finish`).
2. **Clean `-DWERROR=ON -DBUILD_TESTING=ON` Build & All 14 Test Suites**:
   - Portable Release build (`0` warnings) + opt-in `znver5+LTO` `qwen4exp;mistral5` build (`529/529`, `0` warnings).
   - All 14 suites PASS (0 failures): `mistral5_tp_ops_test` (`1,443/0`), `mistral5_prefill_tp2_ops_test`, `mistral5_sdsa_parity`, `mx8_dense_test` (`0` bit diffs across all paired 3D TMA shapes, `1.32–1.38×`), `moe_mxfp8_test`, `mmvq_mx_parity`, `bf16_gemv_parity`, `native_expert_parity --gateless --down-sparse`, `sampler_parity`, `pool_shared_test`, `mxfp4_cpu_rows_test`, `program_header_tests` (`5/5`), `spec_tests` (`3/3`), `tokenizer_test`, `serve/tests/test_pass_counts.py` (`5/5`).
   - All 7 CI static checkers pass: `check_pdl_order.py` (`116/116` audited), `check_isa_isolation.py` (`0` AVX-512 leaks on portable build), `check_model_layering.py`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `tools/flags/gen.py --check`.
3. **Full-Model TP=2 Parity & Live `basalt serve` Smoke Test**:
   - `./build/mistral5_tp2_parity`: **15/15 ALL PASSED** (`one-token cos=0.9999364`, `frozen conv/struct/prose kl=0.00000 top8=8/8`, `frozen pp16384 top1=1 top8=7/8 kl=0.12387 greedy=16/16`, all 5 `spec8` & `s32` checks `32/32` exact).
   - Live OpenAI API smoke test via `basalt serve` (`qwen4-35b-a3b` 753K, `mistral-5-nano` 262K, `mistral-5-nano-1m` 1M, `--spec 4`, lazy mode): verified clean lazy load (`12.8 s`), `100%` cold draft acceptance, exact response, and clean shutdown.
