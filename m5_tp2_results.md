# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch**: `m5-tp2` (branched from `v090-unified`, commit `593925d9`)
- **Final Code Commit**: `49c5918f`
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, 70 SMs, PCIe 5.0 x8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.8 GiB)
- **Workflow (`drivercode`)**: Gemini Neon (driver/integrator/profiler) + Gemini Helium (`gemini-helium`, effort `high`) prefill/scouting workers + Claude Opus 5.5 (`claude-opus-5-5`, effort `high`/`xhigh`) kernel builders & cross-lab CUDA/sync auditors + GPT-6 Luna (`gpt-6-luna`, effort `high`) brainstormer.

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8 --seed 1`)

Command:
```bash
./bin/basalt-bench --model /home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

| Test | Peer Baseline (`m5-final-tuned`) | Gate 3 Target | RTX 5090 Reference | **TP=2 Final (`49c5918f`, `-r 2` Mean)** | Run 1 / Run 2 | vs Peer | vs RTX 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 10,047 | `> 12,500` | 11,620 | **`16,677 ± 344` tok/s** | `16,434 / 16,920` | **+66.0%** | **+43.5%** |
| **`pp65536`** | 9,884 | `> 9,884` | 11,620 | **`16,520 ± 36` tok/s** | `16,545 / 16,495` | **+67.1%** | **+42.2%** |
| **`tg conv`** | 194.8 | `> 235` | 283 | **`326 ± 0` tok/s** | `326.0 / 326.5` (acc `50.9%`, len `1.92`) | **+67.4%** | **+15.2%** |
| **`tg struct`** | 341.4 | `> 400` | 447 | **`560 ± 7` tok/s** | `555.5 / 565.2` (acc `75.7%`, len `3.42`) | **+64.0%** | **+25.3%** |
| **`tg prose`** | 180.3 | `> 215` | 268 | **`325 ± 9` tok/s** | `318.1 / 331.4` (acc `51.4%`, len `1.63`) | **+80.3%** | **+21.3%** |

*Every single metric beats both the 2-GPU peer baseline (+64.0% to +80.3%) and the single RTX 5090 reference (+15.2% to +43.5%) decisively.*

---

## Dual-GPU Utilization (`nsys` Before vs After)

| Regime | Peer Baseline (GPU 0 / GPU 1) | **TP=2 Final (GPU 0 / GPU 1)** | Key Change |
|---|---:|---:|---|
| **Decode (`--spec 8`, `conv + struct`)** | 87.2% / 14.2% | **92.4% / 91.7%** | 50/50 sharded dense + 56/44 skewed disjoint GPU experts + col-major sparse `W_down` + BF16 decode AR + global `mx_vhead` cutoff sync |
| **Prefill (`pp16384`, 879.0 ms span)** | GPU 0 bottlenecked | **87.1% / 87.1%** (`765.1 / 766.0 ms`, `0.0%` skew) | Persistent TMA `mx8_dense` + `colmajor_w4` MoE + Q8_0+BF16 sliced P2P AR + fused GDP conv/gram/TC WY scan + 1-pass route |

Key Wave 4D `nsys` kernel wins:
- Global `mx_vhead` cutoff sync (`tp_allmax_f32`): GPU 1 `mx_vrescore` p50 dropped **`166.9 → 21.7 µs` (`7.7×` faster)** and GPU 0 `tp_head_finish` p50 dropped **`105.4 → 4.3 µs` (`24.5×` faster, `-101 µs/window`)**.

---

## Optimization Trajectory

| Milestone | Commit | `tg conv` | `tg struct` | `tg prose` | `pp16384` | `pp65536` | Key Engineering Changes |
|---|---|---:|---:|---:|---:|---:|---|
| Peer baseline (`m5-final-tuned`) | — | 194.8 | 341.4 | 180.3 | 10,047 | 9,884 | Single-card dense + peer experts (`87.2% / 14.2%` GPU util) |
| First-cut TP=2 | `e7cb7c6b` | 223.3 | 429.1 | 239.4 | 8,875 | 9,089 | Initial 50/50 dense + 50/50 disjoint `TpExpertStore` + FP32 prefill AR |
| Phase 3 TP=2 + Audit | `a769c1fc` | 260 | 443 | 254 | 12,671 | 11,716 | Fused `tp_ar_stream_step`, `tp_latent_merge_allreduce_norm`, `split_card_mib=160` (7,512 GPU experts), AVX-512 `mxfp4_512_relu2_cap`, BF16 sliced prefill AR, `warm_rank` |
| Waves 1–3 Moonshot | `f3d93313` | ~278 | ~465 | ~275 | ~14,100 | ~14,000 | Basalt 0.10.0 96-token 2-CTA/SM `moe_mxfp8` + L2 swizzle + `fast_tanh`, sharded draft screen (`mx_screen_top1_partial` + `tp_draft_screen_reduce`), `bf16_f32_mmvf_xs`, hybrid TMA `gdp_scan_prompt_tp2`, 8-head `sdsa_attend`, fused `[router; lat_down]` pair, graph-captured settle, `S>1` 16K prefill overlap |
| Wave 4A–4B | `baf899c2` | 301 | 490 | 297 | 15,255 | 15,415 | Upstream `#3473` TMA `mx8_dense`, `#3373`/`#3443` wide `idx_scores` & 2-sweep `idx_topk`, `#3225` pre-PDL `mx_mmvq`, `#3397+#3239` overlapped GU + pipelined down, `#3508` sharded `mx_vhead`, `#3271` system-scope `moe_ring`, `#3406` AVX-512 col-major sparse `W_down`, `#3388` `gdp_overlap`, `56/44` GPU 1 snake skew (`0x55AD`) |
| Wave 4C | `902826ac` | 328 | 554 | 312 | 16,151 | 15,994 | Unified col-major ReLU² sparse `W_down` across RAM + GPU decode (`mxfp4_down_sparse.cuh`, `2.25–2.73×`) + prefill (`Product::colmajor_w4`, `-4.8%`), deleting all GPU unpermute passes; BF16 decode AR wire (`tp_ar_wire.cuh`, `7.93 → 5.83 µs`); single `.sys` fence `moe_ring`; half-free INT8 KV unpack + `.cs` `idx_scores`; fused `gdp_conv_prep_gram_prompt`, `gdp_gate_norm_mxfp8`, and 2-stage chunk-16 TC WY `gdp_scan_tc_tp2` |
| **Wave 4D + Final Audit** | **`49c5918f`** | **326 ± 0** | **560 ± 7** | **325 ± 9** | **16,677 ± 344** | **16,520 ± 36** | Split `mx_vhead` + 1-warp `tp_allmax_f32` global cutoff sync (`tp_head_finish` `-101 µs/win`); block-32 `Q8_0` (`INT8 + BF16` ceil scale) sliced P2P AR (`39×` lower cosine error vs FP8 E4M3, `0` rank diffs); `gdp_scan_tc` 2×BF16 split-S default; vectorized `step_pf_v4` + fused `out_mxfp8` + hoisted mHC gates + 1-pass `route_pf` + 8-warp stable `moe_sort`; Final Opus `xhigh` audit fixes |

---

## Wave 4 Empirical Ablation Notes (Rejected vs Kept)

- **Kept**:
  - `Q8_0` (`INT8 [-127, 127]` + exact `BF16` ceil scale, `1.0625 B/elem`) sliced P2P AR + `gdp_scan_tc` mode 1 (`2×BF16` split-S) + FP32 prefill residual streams: eliminated `pp16384` parity drift while keeping `16.7K tok/s` (`+2.9K tok/s` faster than BF16 AG).
  - Global `mx_vhead` cutoff sync (`tp_allmax_f32`): cut GPU 1 `mx_vrescore` `7.7×` and GPU 0 `tp_head_finish` `24.5×`.
  - Unified col-major ReLU² sparse `W_down` (`mxfp4_down_sparse.cuh` + `Product::colmajor_w4`): `2.25–2.73×` decode down projection and zero runtime unpermuting.
  - Vectorized `step_pf_v4` with hoisted mHC sigmoids + fused `out_mxfp8`, `1-pass route_pf`, and 16-warp/8-warp `moe_sort`.
- **Rejected (A/B measured and reverted/disabled in session hot path)**:
  - `Int8` `mtp_cache_`: cut `conv` draft acceptance `55.7% → ~48%` (`-19 tok/s`); kept `KvFmt::Bf16`.
  - `BF16` prefill residual streams: failed `pp16384` parity (`cos=0.9716`) over 40 blocks; defaulted to `FP32`.
  - `W5` (`tp_moe_route_plan_ring_q8`) and `W3` (`tp_ar_attn_moe_stream_step`) in `body_tp2`/`draft_chain_tp2`: pulling `q8_1 + moe_plan + doorbell` onto `st` before `fork_ev` and synchronizing `join_ev` before `shared_expert_tp2` regressed `struct` `-29 tok/s`; kept overlapped `side` stream dispatch.
  - `W11` speculative post-head MTP history: running all 8 rows post-head missed verify overlap (`-16 tok/s` on `struct`); removed from session path.
  - `mx_mmvq` `v4+shuffle` vector loads: bit-exact but `+32%` slower because 132-byte blocks are 4-byte aligned; reverted.

---

## Multi-Model (`drivercode`) Milestones & Cross-Lab Audit Log

1. **Cycles 1–6 (Phase 1–3, `c81603f9` → `a769c1fc`)**:
   - Authored `docs/M5_TP2_DESIGN.md`; Opus 5.5 Design Audit (`ctx_55417f3dd0a6`: 5C/9H/9M), Phase 2 Diff Audit (`ctx_c86dd4d821fd`: 1C/5H/~10M), and Phase 3 Audit (`ctx_2d0c891133b6`: 0C/5H/10M) — all findings fixed through `a769c1fc`.
2. **Waves 1–3 Moonshot (`3d9ca446` → `f3d93313`)**:
   - Parallel workers: Helium prefill pack (`ctx_e5dc23eeef6a`, `ee1e08ad`) + hybrid TMA `gdp_scan_prompt_tp2` (`ctx_b71b273587e5`, `bd9c9854`), Opus decode pack (`ctx_7bf18f29ca1e`, `c62c5dc8`) + `bf16_f32_mmvf_xs` (`ctx_7f075b216f31`, `e016a22e`).
   - **Opus 5.5 `xhigh` Audit (`ctx_0050e457c4ac`)** on `366612b1..8718bb1b` (18 commits, 41 files): **0 Critical, 0 High, 2 Medium** (`M1` shared `set_smem[16]` fixed in `f3d93313`; `M2` unit tests added in `a73757cd`).
3. **Ecosystem Scout & Quad-Lab Brainstorm (`ctx_adc2e0c2fdec`, `ctx_5917a710637e`, `ctx_7e88e664023e`, `ctx_82832e0ff9d6`, `ctx_44c38c666b87`)**:
   - Swept 14 upstream/ecosystem repos (Basalt, TRT-LLM, SGLang, FlashInfer, Capy-Flash, Strata) and generated roofline-grounded Wave 4 candidates across Helium, Opus, GPT-6 Luna, and Neon.
4. **Wave 4A–4D Parallel Kernel Packs & Wiring (`a73757cd` → `cac81bfa`)**:
   - **4A**: Helium TMA `mx8_dense` + SDSA indexer + M2 tests (`ctx_5cd5662732a4`, `a73757cd`); Opus GPU decode pack (`ctx_3e8df400f055`, `fb171bbc`); Opus `#3406` CPU sparse `W_down` (`ctx_047d0609c2c4`, `76b7cb7f`).
   - **4C**: Opus GPU col-major sparse `W_down` + prefill `colmajor_w4` (`ctx_e8d747089df6`, `e11efc19`, `65da6153`); Opus BF16/FP8 decode AR wire + INT8 KV unpack + `.cs` `idx_scores` (`ctx_0e7cbf24e5bc`, `247abc33`, `07ca235c`); Helium fused GDP conv/gram/gate-norm + chunk-16 TC WY scan (`ctx_7732061e6a7a`, `6f9c2a92`).
   - **4D**: Opus split `mx_vhead` + `tp_allmax_f32` (`ctx_bc28f698dfbb`, `77a4bca8`, `09136e84`); Opus fused dispatch/single-RTT ring/piggybacked AR (`ctx_d38a76f302a2`, `9f8e889a`); Helium vectorized `step_pf_v4` + fused `out_mxfp8` + 1-pass route + 8-warp stable `moe_sort` (`ctx_ed2c1954664e`, `74cb9f13`); Neon `Q8_0+BF16` sliced P2P AR + empirical ablation cleanup (`cac81bfa`).
5. **Final Wave 4 Cross-Lab Audit & Fixes (`ctx_90b114d264bc`, `49c5918f`)**:
   - **Opus 5.5 `xhigh` Audit (`ctx_90b114d264bc`)** audited full Wave 4 diff `f3d93313..cac81bfa` (21 commits, 70 files): **0 Critical, 1 High, 5 Medium, 10 Low**.
   - **Fixed in `49c5918f`**:
     - `H1`: Gated `use_vhead` strictly to greedy or bounded `top_k ∈ [1, 64]` with no `r.logits`, `allow_mask`, `logit_bias`, active penalties, `top_ids`, or `draw_drafts`; all other sampling paths run exact full-vocab MMVQ.
     - `M5`: Replaced silent `return` on `mxfp4_down_sparse` shared-memory opt-in failure with `basalt::log::error(...) + std::exit(1)`.
     - `M1`: Added direct CPU FP64 double reference verification for `gdp_scan_tc_tp2` in `prefill_tp2_ops_test.cpp` (`out cos=0.999993`, `st cos=0.999995`).
     - `LOW 3`: Validated `mx_vhead_supported` for both head shards and freed partial `vproxy_` allocations on OOM.
     - `LOW 4`: Removed model-dimension/history/measured-number comments in shared files (`expert_tier_unpermute.cu`, `tp_allreduce_fp8.cu`, `model_tp2.cpp`, `gdp_scan_tc.cu`).
     - `LOW 6`: Replaced unsynchronized `set_smem[16][2]` in `gdp_scan_tc.cu` with `std::atomic<int> set_smem[64][2]` + fallback.
   - **Documented follow-ups for upstream PR polish**: `M2` (1-pass prefill routing quality-suite sign-off; verified on 13/13 parity + 4/4 55K/59K needle), `M3` (test-covered `tp_moe_dispatch` & `tp_ar_attn_moe_stream_step` kept out of session hot path after `-29 tok/s` ablation — prune before upstreaming), and `M4` (research A/B env knobs — strip to single fast path before upstreaming).

---

## Final Hard Verification Gate Results (Commit `49c5918f`)

### Gate 1 — Builds, Static Checks & Unit/Parity Tests: **PASS**
- `-DWERROR=ON` build of all 15 targets (`basalt`, `basalt-bench`, `mistral5_tp2_parity`, `mistral5_tp_ops_test`, `mistral5_prefill_tp2_ops_test`, `mistral5_sdsa_parity`, `mistral5_kernels_parity`, `mx8_dense_test`, `moe_mxfp8_test`, `mx_vhead_parity`, `mxfp4_cpu_rows_test`, `native_expert_parity`, `mmvf_multi_parity`, `vram_reserve_test`, `tp_allreduce_parity`): **0 warnings, 0 errors**.
- `ctest --test-dir build -R "mistral5|tp_allreduce|vram_reserve|moe_mxfp8|mmvf_multi|mx8_dense|mx_vhead|mxfp4_cpu" --output-on-failure`: **16/16 PASSED (100%, 317.70 s)**:
  - `mistral5_kernels_parity` (2.16 s), `mistral5_tp_ops_test` (1.82 s, 638/638), `mistral5_prefill_tp2_ops_test` (4.81 s, 208/208 incl. CPU FP64), `mistral5_tp2_parity` (50.98 s, 13/13), `mistral5_sdsa_parity` (3.93 s), `mistral5_vision_test` (0.02 s), `vram_reserve_test` (0.00 s), `moe_mxfp8_tile_parity` (4.25 s), `mx_vhead_{2048,3072,4096}_parity` (5.88 / 8.24 / 10.66 s), `tp_allreduce_parity` (209.63 s), `mmvf_multi_parity` (0.57 s), `moe_mxfp8_test` (2.57 s), `mx8_dense_test` (12.04 s), `mxfp4_cpu_rows_test` (0.11 s).
- `./build/native_expert_parity --mxfp4`: **0 failures**; `./build/native_expert_parity --gateless`: **0 failures**.
- All 6 static checkers: **PASS** (`check_pdl_order.py` 116/116 audited, `check_isa_isolation.py`, `check_model_layering.py`, `check_cu_includes.sh`, `check_file_lines.py` only pre-existing untouched `ops.cu: 1003`, `tools/flags/gen.py --check`).

### Gate 2 — Parity, 55K/59K Long-Context Needle & 64K VRAM Headroom: **PASS**
- `./build/mistral5_tp2_parity` (`--max-context 65536 --kv int8 --spec 8`): **13/13 ALL PASSED** (`one-token cos=0.9999526`, `frozen pp16384 cos=0.9855`, `live pp16384 cos=0.9919 top1=1`, `spec8 conv/struct/prose 32/32`).
- `tools/mistral5_long_gate.py` against live `basalt serve --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8`: **4/4 PASSED**:
  - `--tokens 55000 --depths 0.1,0.5,0.9`: `44,579` tokens -> `canyon-thistle-5185` (17 s cold warmup); `44,638` tokens -> `copper-river-2320` (3 s, `14,586 tok/s` HTTP wall); `44,642` tokens -> `river-thistle-6305` (3 s, `14,426 tok/s` HTTP wall). Runtime VRAM: `GPU 0: 15,575 / 16,303 MiB (220 MiB free)`, `GPU 1: 15,641 / 16,303 MiB (202 MiB free)`.
  - `--tokens 72000 --depths 0.5`: `58,684` tokens -> `canyon-thistle-5185` (4 s, `14,690 tok/s` HTTP wall). Runtime VRAM: `GPU 0: 15,663 / 16,303 MiB (132 MiB free)`, `GPU 1: 15,729 / 16,303 MiB (114 MiB free)` — zero OOMs, zero hangs.

### Gate 3 — Real Speedup & Dual-GPU Balance: **PASS**
- `tg conv = 326 ± 0` (`> 235`, +15.2% vs 5090), `tg struct = 560 ± 7` (`> 400`, +25.3% vs 5090), `tg prose = 325 ± 9` (`> 215`, +21.3% vs 5090), `pp16384 = 16,677 ± 344` (`> 12,500`, +43.5% vs 5090), `pp65536 = 16,520 ± 36` (`> 9,884`, +42.2% vs 5090); `nsys` `92.4% / 91.7%` decode and `87.1% / 87.1%` prefill.

### Gate 4 — Multi-Model `drivercode` Discipline & Clean Tree: **PASS**
- Full multi-lab implementation, scouting, brainstorming, and 5 cross-lab Claude Opus 5.5 (`high`/`xhigh`) audits logged above; clean working tree on `m5-tp2`, zero stray worktrees or temporary files.
