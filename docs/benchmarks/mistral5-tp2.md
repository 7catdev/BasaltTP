# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch / Tag**: `main` (`v0.1.3-mistral5-tp2`, rebased onto upstream Basalt **v0.10.0** `4ecfb1a273`)
- **Final Code Commit**: `d932a2f31` (9 clean upstream-ready commits: 5 single-GPU/shared kernel commits `pr/mistral5-kernels` `eb3c153a3` + 4 TP=2 commits `pr/mistral5-tp2` `d932a2f31`, with all Opus 5.5 `xhigh` PR audit fixes applied)
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, 70 SMs, `330 W`, PCIe 5.0 ×8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB)

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4 --seed 1`, 330 W)

Command:
```bash
./bin/basalt-bench --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4 --seed 1 \
  -r 2 -t conv,struct,prose -p 16384
```

| Test | 1× 5070 Ti (`origin/main`) | 1× 5070 Ti (`v0.1.3`, ABBA) | Peer Baseline | RTX 5090 Reference* | **`v0.1.3` TP=2 P2P (`d932a2f31`, `-r 2`)** | `v0.1.3` TP=2 Host (`-r 1`) | vs Peer | vs RTX 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 8,791 | **8,880** (`+1.0%`) | 10,047 | 11,620 | **`18,489 ± 49` tok/s** (`19,194` `--spec 0`) | `7,774` | **+84.0%** (`1.84×`) | **+59.1%** |
| **`pp65536`** | 8,763 | **9,090** (`+3.7%`) | 9,884 | 11,956 | **`20,862` tok/s** (`19,465` wall) | — | **+111.1%** (`2.11×`) | **+74.5%** |
| **`tg conv`** | 117.5 | **153.9** (`+31.0%`) | 194.8 | 283 | **`339 ± 0` tok/s** (`254` `--spec 0`) | `320` | **+74.0%** (`1.74×`) | **+19.8%** |
| **`tg struct`** | 392.8 | **637.8** (`+62.4%`) | 341.4 | 447 | **`1,570 ± 28` tok/s** (`259` `--spec 0`) | `1,409` | **+359.9%** (`4.60×`) | **+251.2%** (`3.51×`) |
| **`tg prose`** | 125.2 | **166.7** (`+33.1%`) | 180.3 | 268 | **`327 ± 0` tok/s** (`258` `--spec 0`) | `328` | **+81.4%** (`1.81×`) | **+22.0%** |

*\*Upstream single-card RTX 5090 (400 W) reference from `docs/models/mistral5.md` (`--kv int8 --spec 4`). 1-GPU ABBA (`A1, B1, B2, A2`, identical `2,929` GPU / `11,919` RAM expert placement, matched `-DBASALT_MODELS=mistral5`): `tg conv` `126.3 / 155.4 / 152.4 / 108.6`, `tg struct` `367.3 / 622.3 / 653.3 / 418.3`, `tg prose` `118.0 / 169.3 / 164.0 / 132.3`, `pp16384` `8,765 / 8,869 / 8,890 / 8,817`.*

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
| **`v0.1.3` (`d932a2f31`) — FULL 417 convs (`--kv fp8 --spec 0`, 34K)** | **491,059** | **`0.006056 ± 0.000162`** | **`97.29 ± 0.06%`** | **`1.005346`** | **Within `0.2σ` of upstream 1× 5090 (`0.00601 ± 0.00016`)** |
| **`v0.1.3` (`d932a2f31`) — 21-conv smoke TP=2 (`--kv int8 --spec 0`)** | **26,133** | **`0.004800 ± 0.000390`** | **`97.44 ± 0.23%`** | **`1.003986`** | Beats 1-GPU `--kv int8` (`0.004842`) |
| **`v0.1.3` (`d932a2f31`) — 21-conv smoke 1-GPU (`--kv fp8 --spec 0`)** | **26,133** | **`0.005252 ± 0.000405`** | **`97.35 ± 0.20%`** | **`1.004729`** | Better & `1.41×` faster (`92 s` vs `130 s`) than stock `main` (`0.005370`) |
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
| `v0.1.2-mistral5-tp2` | `6d500ed60` | 349 ± 2 (`351.1` pk) | 1,607 ± 2 (`1,608.1` pk; `2,120.3` T=32 burst) | 343 ± 0 (`343.6` pk) | 19,107 ± 17 (`19,573` cold) | 20,825 ± 21 (`20,847` cold) | Widened 32-row verify window + lossless record/numeric/edit/rejoin suffix forecasters (`--spec 4`), 3D+2D TMA `mx8_dense::dense_paired`, paired-head SM120 FP8 Tensor Core SDSA indexer panels, sparse paired MXFP8 `pair_down` + single-pass `full32` GEMV, `prmt.b32` E2M1 unpack + half-warp `up+ReLU²+mask`, fused `moe_plan_q8`, `router_select_latent`, compact sampler (`try_sample_compact`), AVX-512 `decode_pair`, Opus 5.5 audit fixes |
| `v0.1.3-mistral5-tp2` | `d932a2f31` | 339 ± 0 (`320` host; `154` 1-GPU +31%) | 1,570 ± 28 (`1,409` host; `638` 1-GPU +62%) | 327 ± 0 (`328` host; `167` 1-GPU +33%) | 18,489 ± 49 (`19,194` `--spec 0`) | 20,862 (`19,465` wall) | Clean rebase onto upstream Basalt **v0.10.0** (`4ecfb1a273`), lifted model-agnostic TP=2 collectives (`qwen4exp` + `mistral5`), exact `--gpu-plan` TP=2 dry run, full 417-conv official quality suite (`0.006056 ± 0.000162`, `0.2σ` of 1-GPU), and Opus 5.5 PR audit fixes (`tp_recover_or_exit`, paired MXFP8 guards, dead `gdp_scan_tc` allocator removal, doorbell TP-abort early exit, shared `pack.hpp` policy constants) |
| **`v0.1.3.1-mistral5-tp2`** | **`607bf38ec`** | **335–353 live** (1M ctx; `321–345` bench) | **1,479–1,565** (1M ctx) | **339** (1M ctx) | **18,758** (1M ctx) | **20,716** (`19,162` `pp131072`) | Hotfix: elastic KV borrowing of the unbacked KV tail past 32K in `model_tp2.cpp` + `memory_plan.cpp` (`3,508 → 7,484` GPU experts at 1M context, `+113%`, cold-start hit rate `53.8–79.7% → 91.5%`, live decode `211–229 → 335–353 tok/s`), plus split `cache`/`mtp_cache` arenas so prefill borrows idle MTP first while KV growth keeps all 512 MTP experts resident up to 1M |

---

## Wave 5 Empirical Ablation Notes (Rejected & Deleted)

- **D3 producer-fused P2P AR push (`native_mxfp8_mmvq_tp_push` / `bf16_gemv_fp32_mmvf_add_tp_push`)**: measured 7–14% slower in microbench and `-13 to -22 tok/s` end-to-end (`conv 315 / struct 542 / prose 310`) due to epilogue fence/register pressure; deleted (kept winning bit-exact `native_mxfp8_mmvq_relu2_q8_1`).
- **SM120 `mxf4nvf4 2X` W4A4 prefill `W_up`**: `+2.4%` prefill (`pp65536 = 20,562`) at the cost of `+0.00814` (`20.7σ`) long-context KLD regression (`0.00919 -> 0.01733`); deleted.
- **W5D-2 decode experiments**: `tp_moe_route_plan_ring_q8` (`-14.5 tok/s`), `tp_ar_attn_moe_stream_step` (`-9 tok/s`), `10/16` GPU-1 skew (`-8 tok/s`), merged settle (`-7 tok/s`), sampled DIV (lower draft len), and dead `bf16_streams` prefill kernels; all deleted cleanly.
- **All temporary `BASALT_M5_TP_*` / `BASALT_M5_GDP_*` engine env knobs**: stripped per `CONTRIBUTING.md`.

- **DFlash2 drafter evaluation (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, 5-layer NVFP4, `block_size=16`)**: fully implemented and tuned down to `695 µs` GPU0 draft graph (~71% GDDR7 HBM roofline, `early_commit` hidden behind verify head, `0.004801` smoke KLD, 3/3 47.7K needle checks), but still trailed Mistral 5's native 512-expert MoE MTP + DIV in 10 of 11 regimes (`conv 289 vs 345`, `struct 541 vs 587`, `prose 288 vs 339`, `-132 MiB` VRAM, `-3.5–5.7%` prefill); dropped to keep the engine lean. The live-serving `draw_drafts` `mx_vhead`/DIV fix discovered during evaluation was ported into `v0.1.1`.

---

## Verification Gate Results (`v0.1.3`, Basalt v0.10.0 Base `d932a2f31`)

1. **Opus 5.5 `xhigh` Adversarial PR Audit (`origin/main..d932a2f31`)**:
   - Findings: **0 CRITICAL**, all HIGH/MEDIUM findings resolved:
     - `tp_recover_or_exit`: recovers all 4 TP sync pairs without short-circuiting and calls `hard_exit(1)` on unrecoverable timeouts (matching `qwen4exp`).
     - Full 417-conversation official quality suite scored (`0.006056 ± 0.000162`, `0.2σ` of 1-GPU) plus 1-GPU `--kv fp8` CPU sparse-down comparison (`0.005252` vs `0.005370`, `1.41×` faster).
     - Shared `kLayerSlotWeights` & admission constants in `pack.hpp`.
     - Explicit `dense_paired_fits` / `rows <= 32` / OOM guards on paired MXFP8 weights.
     - Removed dead `cudaMalloc` allocator in `gdp_scan_tc_tp2`, dead FP8 decode wire, `tp_latent_combine_allreduce_norm`, `mark_done_r1`, and `merge_r0`.
     - Guarded `ensure_full_logits_tp2` against post-settle reads and made `doorbell_spin_tp` exit early on TP sync abort.
2. **Clean `-DBASALT_MODELS=all -DWERROR=ON -DBUILD_TESTING=ON` Build & All Parity Suites**:
   - All 11 models (759 targets) compile and link cleanly with `0` warnings.
   - All unit & GPU parity suites PASS (0 failures): `mistral5_tp_ops_test` (`1,299/0`), `mistral5_prefill_tp2_ops_test` (`257/0`), `tp_allreduce_parity`, `mx_vhead_parity`, `mistral5_sdsa_parity` (+ `--panels`), `mx8_dense_test`, `moe_mxfp8_test`, `mmvq_mx_parity` (all 4 paired `K` sizes + bit-exact fused ReLU²), `bf16_gemv_parity`, `native_expert_parity --gateless --down-sparse`, `sampler_parity`, `mxfp4_cpu_rows_test`, `qwen4exp_tp_prompt_coord_test`, `mistral5_vision_test`, `mistral5_kv_ensure_test`, `mistral5_peer_exchange_parity`, `mistral5_kernels_parity`.
   - All 8 CI static checkers pass: `check_file_lines.py`, `check_pdl_order.py` (`118/118` audited), `check_isa_isolation.py` (`0` AVX-512 leaks), `check_model_layering.py`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `tools/flags/gen.py --check`.
3. **Full-Model TP=2 Parity & Dry-Run Plan**:
   - `./build/mistral5_tp2_parity`: **15/15 ALL PASSED** (`one-token cos=0.999954`, `frozen conv/struct/prose kl=0.00000 top8=8/8`, `frozen/live pp16384 cos=0.9932/0.9943`, all 5 `spec4` & 32-row verify checks `32/32` exact).
   - `--gpu-plan` TP=2 dry run matches live startup to the exact expert (`3,588` GPU 0 / `3,616` GPU 1 / `7,644` host).
