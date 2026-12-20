# BasaltTP — Upstream Cleanup & Standalone PR Split Plan (Local Draft Only)

> **Note:** No PRs are opened from this plan. This is a local checklist for keeping the `BasaltTP` fork lean by splitting self-contained kernel wins into small, easy-to-review patches whenever ready.

## Pre-Publish Cleanup Checklist

Before publishing the `BasaltTP` main showcase branch (after Wave 5B settles):
1. **Prune dead ablation kernels** (`M3` from Wave 4 audit): remove `tp_moe_dispatch` / `tp_ar_attn_moe_stream_step` if still unused after Wave 5B.
2. **Remove A/B env-var knobs** (`M4` from Wave 4 audit): keep a single fast default path (no `BASALT_M5_*` runtime switches).
3. **Sync upstream `main`:** rebase/merge latest `jesdga95/basalt` so `LICENSE`, docs, and non-TP2 files stay clean.
4. **Update charts:** update constants in `scripts/generate_charts.py` with final Wave 5B `-r 2` and paired KLD numbers, then re-run `python3 scripts/generate_charts.py`.
5. **Update remote URL** (when ready):
   ```bash
   git remote set-url fork https://github.com/7catdev/BasaltTP.git
   ```

## Clean Standalone Patch Candidates (Small → Large)

| # | Patch | Scope / Why It's Easy to Review | Verification |
|---:|---|---|---|
| 1 | Early `pdl_launch_dependents()` in `tp_ar_wire.cuh` | Tiny diff (+1/−1 line move), pure latency win | `mistral5_tp2_parity` + `-r 2` bench |
| 2 | `mx8_dense` `relu2_mxfp8` epilogue | Single prefill kernel family, lossless | `mx8_dense_test` + `pp16384` bench |
| 3 | Native SM120 `m16n8k32` INT8/FP8 TC `sdsa_attend_rows` | Isolated SDSA prefill kernel, massive 16K/64K win | `mistral5_sdsa_parity` + long gate |
| 4 | Striped/interleaved LM head + global `mx_vhead` cutoff sync (`tp_allmax_f32`) | Fixes 3× Tekken skew + 7.7× GPU 1 rescore speedup | `mx_vhead_*_parity` + H1 sampling gate |
| 5 | Unified col-major ReLU² sparse `W_down` + `Product::colmajor_w4` | Bit-exact / `~1e-7` vs FP64, deletes GPU unpermute | `native_expert_parity` + microbench |
| 6 | Block-32 `Q8_0+BF16` sliced P2P all-reduce | `39×` lower cosine error vs FP8 E4M3, generic TP=2 helper | `tp_allreduce_parity` + paired KLD |
| 7 | `x`-stationary BF16 MMVF (`bf16_f32_mmvf_xs`) | Standalone small-N wide-K BF16 GEMV kernel | `mmvf_multi_parity` + microbench |
| 8 | Existing PR `#2402` (`qwen4exp-tp2-main`) | Rebase onto latest `main` before proposing Mistral 5 TP=2 | Existing validation + `qwen4exp` suite |
