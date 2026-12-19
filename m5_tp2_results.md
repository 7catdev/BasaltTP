# Mistral 5 TP=2 (`m5-tp2`) Engineering & Benchmark Log

Branch: `m5-tp2` (from `v090-unified`, commit `593925d9`)
Hardware: 2x NVIDIA GeForce RTX 5070 Ti (16,303 MiB each, sm_120, PHB P2P), AMD Ryzen 9 9900X (12C/24T), 123 GiB DDR5
Model: `/home/cow/basalt/models/Mistral-5-Nano-Preview-MXFP4.basalt`

## Reference Baseline (`m5-final-tuned` peer mode)
- Decode (`--spec 8 --kv int8 --max-context 65536`): `conv 194.8` / `struct 341.4` / `prose 180.3 tok/s`
- Prefill: `pp16384 10,047 tok/s`, `pp65536 9,884 tok/s`
- Gate 3 Targets: `conv > 235`, `struct > 400`, `prose > 215`, `pp16384 > 12,500 tok/s`

## Milestones

### Cycle 1 — Codebase Audit, Baseline Tests & Architecture Spec
- Created branch `m5-tp2` from `v090-unified`.
- Verified baseline `ctest -R "mistral5|tp_allreduce"` passes 4/4 (`mistral5_kernels_parity`, `mistral5_sdsa_parity`, `mistral5_vision_test`, `tp_allreduce_parity`).
- Audited `mistral5` geometry, kernels, MXFP8 alignment, `qwen4exp` TP=2 infrastructure, and `tools/check_model_layering.py`.
- Authored `docs/M5_TP2_DESIGN.md` and completed mandatory cross-lab audit with Claude Opus 5.5 (`ctx_55417f3dd0a6`).
- Resolved all 5 critical findings (C1 `logits_` VMM peer-access -> `cudaMalloc`, C2 `gather_rows_tp2` for sharded draft head, C3 single-rank `DraftCtx::take()` broadcast, C4 `TpWorker` promotion copy ordering after graph launch, C5 unified 2-rank control-flow predicates) plus 9 high / 9 medium findings in `docs/M5_TP2_DESIGN.md`.

### Cycle 2 — Shared TP=2 Promotion, Flags, and Sharded Weight Load (In Progress)
