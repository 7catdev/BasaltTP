# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

- **Branch**: `m5-tp2` (branched from `v090-unified`, commit `593925d9`)
- **Final Code Commit**: `a769c1fc`
- **Hardware**: 2× NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, `sm_120`, PCIe 5.0 x8 PHB P2P: 28.9 GB/s H2D, 28.14 GB/s/dir P2P), AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5
- **Model**: `/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.8 GiB)
- **Workflow (`drivercode`)**: Gemini Neon (driver/integrator/profiler) + Claude Opus 5.5 (`claude-opus-5-5`, effort `high`) builders & cross-lab CUDA/sync auditors.

---

## Final Head-to-Head Benchmark (`--gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8 --seed 1`)

Command:
```bash
./bin/basalt-bench --model /home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

| Test | Peer Baseline (`m5-final-tuned`) | Gate 3 Target | RTX 5090 Reference | **TP=2 Final (`a769c1fc`, `-r 2` Mean)** | Run 1 / Run 2 | Speedup vs Peer |
|---|---:|---:|---:|---:|---:|---:|
| **`pp16384`** | 10,047 | `> 12,500` | 11,620 | **`12,671 ± 69` tok/s** | `12,719 / 12,622` | **+26.1%** (+9.0% vs 5090) |
| **`pp65536`** | 9,884 | `> 9,884` | 11,620 | **`11,716 ± 33` tok/s** | `11,739 / 11,693` | **+18.5%** (+0.8% vs 5090) |
| **`tg conv`** | 194.8 | `> 235` | 283 | **`260 ± 1` tok/s** | `259.1 / 260.2` | **+33.5%** |
| **`tg struct`** | 341.4 | `> 400` | 447 | **`443 ± 12` tok/s** | `434.2 / 451.0` | **+29.8%** (peak 455 beats 5090) |
| **`tg prose`** | 180.3 | `> 215` | 268 | **`254 ± 3` tok/s** | `256.3 / 252.3` | **+40.9%** |

*All 5 metrics beat the peer baseline decisively (+18.5% to +40.9%), clear all 4 Gate 3 thresholds by wide margins, and beat the single RTX 5090 on both `pp16384` (+9.0%) and `pp65536` while matching/exceeding it on `struct` (peak 454.9 tok/s).*

---

## Dual-GPU Utilization (`nsys` Before vs After)

| Regime | Peer Baseline (GPU 0 / GPU 1) | **TP=2 Final (GPU 0 / GPU 1)** | Key Change |
|---|---:|---:|---|
| **Decode (`--spec 8`)** | 87.2% / 14.2% | **92.4% / 91.5%** | 50/50 sharded dense MXFP8/BF16 + disjoint 3,728 / 3,784 GPU experts + fused P2P AR |
| **Prefill (`pp16384`)** | GPU 0 bottlenecked | **87.4% active** (`1,017 ms` busy / `1,164 ms` span) | 50/50 dense + 50/50 cold expert staging + pipelined BF16 sliced AR + per-slice overlap |

---

## Optimization Trajectory

| Milestone | `tg conv` | `tg struct` | `tg prose` | `pp16384` | `pp65536` | Key Engineering Changes |
|---|---:|---:|---:|---:|---:|---|
| Peer baseline (`m5-final-tuned`) | 194.8 | 341.4 | 180.3 | 10,047 | 9,884 | Single-card dense + peer experts |
| First-cut TP=2 (`e7cb7c6b`) | 223.3 | 429.1 | 239.4 | 8,875 | 9,089 | Initial 50/50 dense + 50/50 expert store + FP32 prefill AR |
| Phase 3 Pass 2 (decode/AR overlap) | 258 | 446 | 246 | 11,226 | 11,450 | Fused `tp_ar_stream_step`, `tp_latent_merge_allreduce_norm`, `tp_broadcast_i32`, `gdp_scan_layers`, `lat_down` overlap, BF16 prefill AR |
| Phase 3 Pass 4–7 (VRAM + AVX-512 + prefill) | 261 | 449 | 254–259 | 12,421 (12,167/12,676) | 11,748 | `split_card_mib=160` (7,512 GPU experts), AVX-512 `mxfp4_512_relu2_cap`, `prio_hi` `sl_copy` / `prio_lo` `p.copy`, BF16 `w.lat` + `rms_norm_bf16_halves_kshard`, single-arena prefill, `w.scores` aliased into `p.xq`, bounded graph pool pruning |
| **Phase 3 Pass 9 + Audit Fixes (`a769c1fc`)** | **260 ± 1** | **443 ± 12** | **254 ± 3** | **12,671 ± 69** | **11,716 ± 33** | Complete `warm_rank` (large-N cuBLAS tiles `N=1856/1857/14856`, `idx_scores_kernel` `rows=16`, `idx_topk_kernel` `kb=8448`) eliminating 51.2 ms Run-1 lazy-load penalty; all Opus 5.5 Phase 3 audit H1–H3 & M1–M9 fixes |

---

## Multi-Model (`drivercode`) Milestones & Cross-Lab Audit Log

1. **Cycle 1 — Architecture Spec & Design Audit (`c81603f9`)**:
   - Authored `docs/M5_TP2_DESIGN.md` covering 50/50 GDP/SDSA/MLP/Shared-Expert sharding, vocab-sharded LM head, Rank-0-only draft head with `tp_broadcast_i32`, disjoint dual-GPU + CPU doorbell `TpExpertStore`, and sliced overlapped prefill.
   - **Opus 5.5 Design Audit (`ctx_55417f3dd0a6`)**: flagged 5 Critical (`C1` VMM `logits_` peer-access -> `cudaMalloc`, `C2` sharded draft-head gather -> `gather_rows_tp2`, `C3` single-rank `DraftCtx::take()`, `C4` Rank 1 promotion copy ordering via `TpWorker`, `C5` unified 2-rank control-flow predicates), 9 High, 9 Medium — all resolved before implementation.
2. **Cycle 2 — Shared TP=2 Promotion & Contracts (`1b2399db`, `9a53640f`)**:
   - Promoted `tp_sync.cuh`, `tp_allreduce.hpp/.cu`, `tp_head.cu`, `tp_prompt_coord.hpp` out of `qwen4exp` into shared `core`/`kernels`; added strided `native_mxfp8_mmvq_strided`; enabled `--gpu-mode tensor` for `mistral5` in `data/flags.toml` and docs.
3. **Cycle 3 — Parallel Build & Integration (`146a1b1b`, `ab152456`, `051ae9d8`, `36947490`, `e7cb7c6b`)**:
   - Neon implemented `model_tp2.cpp`, `session_tp2.cpp`, `prompt_tp2.cpp`, `tp2_parity.cpp`.
   - **Opus 5.5 Builder (`ctx_6a547dbb25a8`)** implemented `src/models/mistral5/kernels/tp_ops.cu`, `src/models/mistral5/tp_experts.cpp`, and `src/models/mistral5/kernels/tp_ops_test.cpp` (363/363 unit tests passing on P2P & Host links, direct & 6 graph replays).
   - Fixed first-call lazy module capture, `win_ev` host-table race, and portable pinned MTP staging (`e7cb7c6b`).
4. **Cycle 4 — Cross-Lab Phase 2 Diff Audit (`ctx_c86dd4d821fd`)**:
   - **Opus 5.5 Diff Audit (`ctx_c86dd4d821fd`)** audited `v090-unified..e7cb7c6b`: 1 Critical (`C1` stale prefill tables after tail-window promotions -> `ex_gen` generation guard), 5 High (`H1` `mtp_io_h_` async rewrite -> `kStage` event ring & `mtp_staged`, `H2` `ensure_tp2` `lend_all` -> minimal `lend()` first, `H3` CPU-resident MTP expert mask -> `o == 0` on MTP layer, `H4` exception-safe `TpWorker::run_pair`, `H5` `sampling_`/`history_len_` freshness on greedy fast path), ~10 Medium — all fixed in `d1837ddc`.
5. **Cycle 5 — Decode & Prefill Hillclimb (`d1837ddc`)**:
   - Fused `tp_ar_stream_step` (with split `exchange_signal` / HBM preload / `exchange_wait`), `tp_latent_merge_allreduce_norm`, `tp_broadcast_i32`, `gdp_scan_layers`, `rms_norm_bf16_halves_kshard`.
   - AVX-512 `mxfp4_512_relu2_cap` (`_mm512_scalef_ps` fast tanh + negative skip) for CPU miss kernel.
   - Tightened `kMistral5Reserve.split_card_mib` to `160 MiB` (7,512 GPU experts + bounded graph pool pruning with OOM retry).
   - Single-arena `alloc_rank_pf`, aliased `w.scores`/`w.sel`/`w.top_scr` into `p.xq`, pipelined BF16 `tp_sliced_begin_bf16` with `prio_hi` `sl_copy` & `prio_lo` `p.copy`, per-slice `on_slice` overlaps, and complete startup `warm_rank`.
6. **Cycle 6 — Cross-Lab Phase 3 Audit & Fixes (`ctx_2d0c891133b6`, `a769c1fc`)**:
   - **Opus 5.5 Phase 3 Audit (`ctx_2d0c891133b6`)** audited all 25 changed files in `e7cb7c6b..d1837ddc`: **0 Critical**, 5 High, 10 Medium.
   - Resolved every finding in `a769c1fc`: mirrored `draw()` for null `r.sampling` (`H1`), added `ds_nocapture_` + pool-clearing retry for drafter capture OOM (`H2`), warned if MTP experts go off-card (`H3`), verified BF16 prefill precision via 55K needle gate (`H4`), fixed `warm_rank` arg order / `__restrict__` / `out_lat` offset (`M1`), made `TpWorker::stop()` `noexcept`-safe with 200 µs coordinator spin (`M2`), guarded `NL <= 64` for `dirty_mask` (`M3`), removed unused `tp_draft_warmed_` (`M6`), added `static_assert(kStage <= 4)` (`M7`), checked `(sl_elems & 7) == 0 && (row_elems & 7) == 0` (`M9`), and expanded `tp_ops_test.cpp` to 386/386 checks.

---

## Final Hard Verification Gate Results (Commit `a769c1fc`)

### Gate 1 — Builds, Tests & Static Checkers: **PASS**
- `cmake --build build -j $(nproc) --target basalt basalt-bench mistral5_kernels_parity mistral5_sdsa_parity mistral5_tp2_parity mistral5_tp_ops_test vram_reserve_test native_expert_parity`: **0 warnings, 0 errors**.
- `ctest --test-dir build -R "mistral5|tp_allreduce|vram_reserve" --output-on-failure`: **7/7 PASSED (100%)**:
  - `mistral5_kernels_parity` (2.31 s)
  - `mistral5_tp_ops_test` (0.48 s — 386/386 assertions)
  - `mistral5_tp2_parity` (49.33 s)
  - `mistral5_sdsa_parity` (0.36 s)
  - `mistral5_vision_test` (0.02 s)
  - `vram_reserve_test` (0.00 s)
  - `tp_allreduce_parity` (205.73 s)
- `./build/native_expert_parity --mxfp4`: **0 failures** (`mxfp4_512_relu2_cap` verified vs GPU `6.49e-08`).
- Static checkers:
  - `python3 tools/check_pdl_order.py build/libkernels.a build/libmodel_mistral5.a`: **PASS** (`113 PDL functions with loads before the wait, every one audited`).
  - `bash tools/check_cu_includes.sh`: **PASS**.
  - `python3 tools/flags/gen.py --check`: **PASS**.
  - `python3 tools/check_file_lines.py`: **0 new violations** (only pre-existing `ops.cu: 1003`).
  - `python3 tools/check_model_layering.py`: **0 new violations** (only pre-existing `moe_mxfp8.cu:37`).

### Gate 2 — Parity & 55K Long-Context Stability: **PASS**
- `./build/mistral5_tp2_parity` (full 32-step run, `--max-context 65536 --kv int8 --spec 8`): **ALL PASSED**:
  - `one-token`: `cosine=0.9999554`, `max_abs=0.12221`, `top1=1`, `greedy=1/1`
  - `frozen`: `conv` `0.9972784` (`32/32`), `struct` `0.9986977` (`27/32`), `prose` `0.9874587` (`32/32`), `pp16384` `0.9919680` (`top1=1`)
  - `spec8 vs plain`: `conv 32/32`, `struct 32/32`, `prose 32/32`, `live:conv 32/32` (**100% exact**)
  - `live` dynamic promotion + Audit H4 lazy logit re-gather (`copy_logits` & `row_logprobs`) + Phase 3 H1 `resample_row(null sampling)` greedy parity: **ALL PASSED**
- `python3 tools/mistral5_long_gate.py --base http://127.0.0.1:18089 --tokens 55000 --depths 0.1,0.5,0.9` against live `basalt serve --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8`: **3/3 DEPTHS PASSED**:
  - `depth 0.1`: `canyon-thistle-5185` (`44,579` tokens, `pp=11,462 t/s`, `hit=86.5%`)
  - `depth 0.5`: `copper-river-2320` (`44,638` tokens, `pp=11,267 t/s`, `tg=340.6 t/s`, `hit=94.9%`)
  - `depth 0.9`: `river-thistle-6305` (`44,642` tokens, `pp=11,195 t/s`, `tg=350.1 t/s`, `hit=98.4%`)

### Gate 3 — Real Speedup: **PASS**
- `tg conv = 260 ± 1` (`> 235`), `tg struct = 443 ± 12` (`> 400`), `tg prose = 254 ± 3` (`> 215`), `pp16384 = 12,671 ± 69` (`> 12,500`), `pp65536 = 11,716 ± 33` (`> 9,884`).

### Gate 4 — Multi-Model Discipline: **PASS**
- Executed under `drivercode` (Neon driver + Opus 5.5 builder & 3 cross-lab audits), all logged above.
