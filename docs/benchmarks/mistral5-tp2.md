# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch**: `main` (`m5-tp2-v011` merged for `v0.1.1-mistral5-tp2`)
- **Final Code Commit**: `0bff0f016` (`v0.1.1-mistral5-tp2`, Opus 5.5 audit-fixed + live-serving `mx_vhead`/`DIV` fix)
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, 70 SMs, PCIe 5.0 ×8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB)

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8 --seed 1`, 330 W)

Command:
```bash
./bin/basalt-bench --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

| Test | Peer Baseline (`m5-final-tuned`) | RTX 5090 Reference* | `v0.1.0` (`e48e585e0`) | **`v0.1.1` Seeded (`0bff0f016`, `-r 2`)** | `v0.1.1` Live Unseeded (`-r 2`) | vs Peer | vs RTX 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 10,047 | 11,620 | 18,409 ± 32 | **`19,071 ± 138` tok/s** (`19,169` pk) | — | **+89.8%** (`1.90×`) | **+64.1%** |
| **`pp65536`** | 9,884 | 11,956 | 20,112 ± 87 | **`20,677 ± 56` tok/s** (`20,716` pk / `21,069` cold) | — | **+109.2%** (`2.09×`) | **+72.9%** |
| **`tg conv`** | 194.8 | 283 | 322 ± 10 | **`345 ± 3` tok/s** (`347.1` pk) | **`334 ± 4`** (`336.4` pk) | **+77.1%** (`1.77×`) | **+21.9%** |
| **`tg struct`** | 341.4 | 447 | 555 ± 16 | **`587 ± 10` tok/s** (`594.2` pk) | **`588 ± 12`** (**`595.9` pk**) | **+71.9%** (`1.72×`) | **+31.3%** |
| **`tg prose`** | 180.3 | 268 | 319 ± 8 | **`339 ± 6` tok/s** (`343.2` pk) | **`335 ± 4`** (`337.6` pk) | **+88.0%** (`1.88×`) | **+26.5%** |

*\*Upstream single-card RTX 5090 (400 W) reference from `docs/models/mistral5.md` (`--kv int8`, decode with `--spec 4`). Note on `tg struct` variance: live dynamic expert promotion can shift greedy `struct` between the ~7,440-token branch (`566.6–574.1 tok/s`) and the ~7,777-token branch (`544.4 tok/s`).*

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
| **`v0.1.1-mistral5-tp2`** | **`0bff0f016`** | **345 ± 3** (`347.1` pk) | **587 ± 10** (`595.9` pk) | **339 ± 6** (`343.2` pk) | **19,071 ± 138** | **20,677 ± 56** (`21,069` cold) | Selective upstream cherry-picks (`K=1536/3072/6144` single-wave MXFP8 MMVQ, KV reclaim & reporting, aligned 16B MXFP4 prefill loads, trimmed SDSA final waves, router per-lane weights, 3-stripe `moe_ring`, atomic `moe_plan` bitmask, tekken tokenizer, grammar/serve fixes), side-stream overlapped latent AR + `lat_up` via `tp_lat` & fused MTP FFN AR+norm+Q8, priority-preserving captured graphs, fused `W_down` scatter-add + `-660 MiB/card` SP arena diet + 4× packed SDSA indexer gather, vectorized `colmajor_w4` `cm_store`, pipelined per-slice SP exchange waits, Opus 5.5 audit fixes (`tp_sp_sync_elems` sizing), and live-serving `mx_vhead` + `DIV` fix (`+12–18 tok/s` unseeded `basalt serve`) |

---

## Wave 5 Empirical Ablation Notes (Rejected & Deleted)

- **D3 producer-fused P2P AR push (`native_mxfp8_mmvq_tp_push` / `bf16_gemv_fp32_mmvf_add_tp_push`)**: measured 7–14% slower in microbench and `-13 to -22 tok/s` end-to-end (`conv 315 / struct 542 / prose 310`) due to epilogue fence/register pressure; deleted (kept winning bit-exact `native_mxfp8_mmvq_relu2_q8_1`).
- **SM120 `mxf4nvf4 2X` W4A4 prefill `W_up`**: `+2.4%` prefill (`pp65536 = 20,562`) at the cost of `+0.00814` (`20.7σ`) long-context KLD regression (`0.00919 -> 0.01733`); deleted.
- **W5D-2 decode experiments**: `tp_moe_route_plan_ring_q8` (`-14.5 tok/s`), `tp_ar_attn_moe_stream_step` (`-9 tok/s`), `10/16` GPU-1 skew (`-8 tok/s`), merged settle (`-7 tok/s`), sampled DIV (lower draft len), and dead `bf16_streams` prefill kernels; all deleted cleanly.
- **All temporary `BASALT_M5_TP_*` / `BASALT_M5_GDP_*` engine env knobs**: stripped per `CONTRIBUTING.md`.

- **DFlash2 drafter evaluation (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, 5-layer NVFP4, `block_size=16`)**: fully implemented and tuned down to `695 µs` GPU0 draft graph (~71% GDDR7 HBM roofline, `early_commit` hidden behind verify head, `0.004801` smoke KLD, 3/3 47.7K needle checks), but still trailed Mistral 5's native 512-expert MoE MTP + DIV in 10 of 11 regimes (`conv 289 vs 345`, `struct 541 vs 587`, `prose 288 vs 339`, `-132 MiB` VRAM, `-3.5–5.7%` prefill); dropped to keep the engine lean. The live-serving `draw_drafts` `mx_vhead`/DIV fix discovered during evaluation was ported into `v0.1.1`.

---

## Verification Gate Results (`v0.1.1`, Commit `0bff0f016`)

1. **Opus 5.5 Audits (two passes across all `v0.1.1` commits)**:
   - Pass 1 (`b6ecadab2..1979ddea5`): 0 CRITICAL, 0 HIGH; resolved all 3 MEDIUM + LOW/NIT findings (`f889f061e`).
   - Pass 2 (`1979ddea5..43385f280`): 0 CRITICAL, 1 HIGH (`tp_pf_sync_elems` sizing at `R=576/640/832`), 1 MEDIUM (FP32 atomicAdd nondeterminism documented in `docs/precision/mistral5.md`); all findings resolved (`012af0c7a`), plus live-serving `mx_vhead` + `DIV` fix (`804be8ba0`).
2. **Clean `-DWERROR=ON -DBUILD_TESTING=ON` Build & Unit/Kernel Tests**:
   - Clean build with 0 warnings; `mistral5_tp_ops_test`, `mistral5_prefill_tp2_ops_test`, and `moe_mxfp8_test` all pass.
   - All 7 CI static checkers pass: `check_pdl_order.py`, `check_isa_isolation.py`, `check_model_layering.py`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `tools/flags/gen.py --check`.
3. **Full-Model TP=2 Parity, `compute-sanitizer`, & 59.5K Long-Context Needle Gate**:
   - `./build/mistral5_tp2_parity`: **13/13 ALL PASSED** (`one-token cos=0.9999526`, `frozen pp16384 cos=0.99045`, `live pp16384 cos=0.98703`, all `spec8` 32/32 exact).
   - `compute-sanitizer --tool memcheck` on `pass=3` SP prefill (`35,000` tokens, full tracking): **0 memory errors**.
   - `tools/mistral5_long_gate.py` (`--max-context 65536 --kv int8 --spec 8`): **4/4 exact needle retrieval** at 47.7K (depths 0.1/0.5/0.9, `18,063–18,185 tok/s` HTTP wall, `433–474 tok/s` decode) and **59.5K** (depth 0.5, **`18,377 tok/s` HTTP wall** incl. answer, **`400.8 tok/s` decode** at 59.5K context). Runtime VRAM at 59.5K: `GPU 0: 15,571 / 16,303 MiB (224 MiB free)`, `GPU 1: 15,665 / 16,303 MiB (178 MiB free)`.
