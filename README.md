<div align="center">

<img src="assets/basalttp-banner.svg" alt="BasaltTP — Multi-GPU Tensor Parallelism" width="100%" />

**Tensor-Parallel Flow for Multi-GPU NVIDIA Blackwell Inference**

*Fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (MIT License) — balanced multi-GPU tensor parallelism (currently 2-rank TP=2, scaling to N GPUs) delivering **+63% to +104% speedups** (`2.03×` prefill at 64K) over peer offload with **zero KLD loss**.*

[![Upstream](https://img.shields.io/badge/upstream-jesdga95%2Fbasalt-262d38?style=flat-square&labelColor=0d1117)](https://github.com/jesdga95/basalt)
[![License: MIT](https://img.shields.io/badge/license-MIT-262d38?style=flat-square&labelColor=0d1117)](LICENSE)
[![Target](https://img.shields.io/badge/target-2%C3%97%20SM120-e05a1e?style=flat-square&labelColor=0d1117)](#hardware--reproducibility)
[![pp65536](https://img.shields.io/badge/pp65536-20%2C112%20tok%2Fs-e05a1e?style=flat-square&labelColor=0d1117)](#same-hardware-scaling-mistral-5-nano-preview-mxfp4---kv-int8---max-context-65536---spec-8---seed-1)

</div>

---

> **Attribution:** BasaltTP is a multi-GPU tensor-parallel fork of [**`jesdga95/basalt`**](https://github.com/jesdga95/basalt) by Jesús Gulfo. All original work remains under the [MIT License](LICENSE). See [UPSTREAM_README.md](UPSTREAM_README.md) for the original Basalt overview.

> **Verified Release (`e48e585e0`, Wave 5 Final):** Clean tree, zero temporary `getenv` knobs, zero dead ablation code, `0 CRITICAL` Opus 5.5 `xhigh` cross-lab audit, `13/13` parity, `4/4` long-context needle up to `58.7K` tokens, and full `-r 2` + official KLD suite verified below.

---

## Why BasaltTP?

Consumer multi-GPU setups (tested on **2× RTX 5070 Ti 16 GiB**) are commonly bottlenecked by peer-offload asymmetry (`87% / 14%` GPU utilization) and PCIe transfer overhead. BasaltTP turns multiple cards into one tightly balanced tensor-parallel engine — achieving **`92.4% / 91.7%`** decode utilization and **`87.1% / 87.1%`** (`0.0%` skew) prefill utilization, delivering **`1.64×–1.80×`** speedups over peer offload on identical hardware with **zero quality penalty**.

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="BasaltTP TP=2 vs Peer Offload" width="100%" />
</p>

### Same-Hardware Scaling (`Mistral-5-Nano-Preview-MXFP4`, `--kv int8 --max-context 65536 --spec 8 --seed 1`)

| Test | Peer Offload (`m5-final-tuned`) | **BasaltTP (`e48e585e0`, `-r 2`)** | Gain vs Peer | 1× RTX 5090 (400 W ref)* |
|---|---:|---:|---:|---:|
| **`pp16384`** | 10,047 tok/s | **`18,409 ± 32` tok/s** | **+83.2%** (`1.83×`) | 11,620 tok/s |
| **`pp65536`** | 9,884 tok/s | **`20,112 ± 87` tok/s** | **+103.5%** (`2.03×`) | 11,620 tok/s |
| **`tg conv`** | 194.8 tok/s | **`322 ± 10` tok/s** *(pk 333.2)* | **+65.3%** (`1.65×`) | 283 tok/s |
| **`tg struct`** | 341.4 tok/s | **`555 ± 16` tok/s** *(pk 574.1)* | **+62.6%** (`1.63×`) | 447 tok/s |
| **`tg prose`** | 180.3 tok/s | **`319 ± 8` tok/s** *(pk 324.8)* | **+76.9%** (`1.77×`) | 268 tok/s |

*<sub>Single-card RTX 5090 (400 W) reference figures are from upstream `docs/models/mistral5.md` (`--spec 4`, `--kv int8`) for context only.</sub>*

---

## Architecture — Tensor-Parallel Flow

<p align="center">
  <img src="assets/architecture-tp2.svg" alt="BasaltTP Tensor-Parallel Flow Architecture" width="100%" />
</p>

### Key Technical Additions

- **Balanced 50/50 Dense + 56/44 Disjoint MoE Store (`TpExpertStore`):** Shards GDP, SDSA, dense MLP, and shared-expert MXFP8 weights evenly while placing disjoint routed experts across both cards with an asymmetric snake skew (`0x55AD`) and a single-`.sys`-fence `moe_ring` doorbell to the AVX-512 host tier.
- **Unified Column-Major ReLU² Sparse `W_down`:** Matches CPU AVX-512 and GPU decode (`mxfp4_down_sparse.cuh`, `2.25–2.73×` down projection) with prefill (`Product::colmajor_w4`, `−4.8%`), eliminating runtime unpermute passes.
- **Low-Overhead P2P Collectives:**
  - **Decode:** BF16 P2P wire with early `pdl_launch_dependents()` (`tp_ar_wire.cuh`) and fused latent merge/all-reduce/RMSNorm.
  - **Prefill:** Block-32 **`Q8_0` (`INT8 + BF16` ceil scale)** sliced P2P all-reduce (`39×` lower cosine error than FP8 E4M3, zero rank divergence).
- **Split `mx_vhead` + Global Cutoff Sync (`tp_allmax_f32`):** One-warp deterministic 2-GPU FP32 all-max ensures both head shards share the global top-64 cutoff — cutting GPU 1 `mx_vrescore` p50 **`7.7×`** (`166.9 → 21.7 µs`) and GPU 0 `tp_head_finish` p50 **`24.5×`** (`105.4 → 4.3 µs`), strictly gated for exact non-greedy sampling.
- **Chunk-16 Tensor-Core WY GDP Scan (`gdp_scan_tc_tp2`):** 2×BF16 split-S default, verified directly against a CPU FP64 double reference.
- **x-Stationary BF16 MMVF (`bf16_f32_mmvf_xs`):** Small-N wide-K speedup for routers and latent projections.
- **Also included on branch `qwen4exp-tp2-main`:** Dual-GPU tensor parallelism for Qwen4-35B-A3B (linked to upstream PR [`jesdga95/basalt#2402`](https://github.com/jesdga95/basalt/pull/2402)).

---

## Optimization Trajectory

<p align="center">
  <img src="assets/optimization-trajectory.svg" alt="BasaltTP Optimization Trajectory" width="100%" />
</p>

Every change is gated by **real `nsys` traces** and **ruthless A/B ablations**. Ideas that looked good on paper and regressed live (e.g., `Int8` MTP cache `−19 tok/s`, `BF16` prefill streams `cos=0.9716`, `mx_mmvq` `v4+shuffle` `+32%` slower, `BASALT_M5_TP_L2_PF=1`, 3rd doorbell stream) were measured and reverted.

---

## Quality & Verification

<p align="center">
  <img src="assets/gpu-balance-kld.svg" alt="Dual-GPU Balance and Paired KLD Verification" width="100%" />
</p>

### Official Quality Suite (`--kv int8` vs vLLM BF16 Ground Truth)

| Slice | Rows | Mean KLD | Top-1 Agreement | PPL Ratio | Notes |
|---|---:|---:|---:|---:|---|
| **Wave 5 — 21-conv smoke** | 26,133 | **`0.004814 ± 0.000374`** | **`97.42%`** | **`1.0039`** | `0.2σ` tie vs Wave 4 (`0.004730`) |
| **Wave 5 — 7 long convs (cold)** | 12,530 | **`0.009190 ± 0.000255`** | **`96.85%`** | **`1.0087`** | **`−0.000370` better than Wave 4** |
| **Wave 5 — 7 long convs (live)** | 12,530 | **`0.009674 ± 0.000451`** | **`96.78%`** | **`1.0091`** | `+0.10%` top-1 vs Wave 5C |
| *Upstream `--kv fp8` ref (`all` / `long`)* | 491,059 | *`0.00601` / `0.0100`* | *`97.32%`* | *`1.0053`* | *`docs/precision/mistral5.md`* |

### Verification Gates (`e48e585e0`)

- **Builds (`-DWERROR=ON -DBUILD_TESTING=ON`):** 11/11 targets clean (0 warnings); 8/8 test binaries pass (`mistral5_tp_ops_test`, `mistral5_prefill_tp2_ops_test`, `mistral5_sdsa_parity`, `mistral5_kernels_parity`, `mmvq_mx_parity`, `bf16_gemv_parity`, `moe_mxfp8_test`, `mx8_dense_test`).
- **Static checks:** 7/7 CI checkers pass (`check_pdl_order.py`, `check_isa_isolation.py`, `check_model_layering.py`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `tools/flags/gen.py --check`).
- **Parity (`mistral5_tp2_parity`):** **13/13 PASS** (`one-token cos=0.9999526`, `frozen pp16384 cos=0.98577 top1=1`, all `spec8` 32/32 exact).
- **Long-context needle (`mistral5_long_gate.py`):** **4/4 PASS** up to **`58.7K` tokens** (`17,545 tok/s` HTTP wall incl. answer, `124 / 114 MiB` VRAM free, zero OOMs).
- **Audit:** Claude Opus 5.5 `xhigh` cross-lab audit (`ctx_8410837f5131`) — **0 CRITICAL**, all findings fixed in `e48e585e0`.

---

## Hardware & Reproducibility

**Tested rig:**
- 2× NVIDIA GeForce RTX 5070 Ti (`16,303 MiB`, `sm_120`, 70 SMs, PCIe 5.0 x8 PHB direct P2P: `28.9 GB/s` H2D, `28.14 GB/s/dir` P2P)
- AMD Ryzen 9 9900X (12C/24T, AVX-512), 123 GiB DDR5

**Reproduce benchmark:**
```bash
./bin/basalt-bench \
  --model /path/to/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

**Reproduce serving:**
```bash
./bin/basalt serve \
  --model /path/to/Mistral-5-Nano-Preview-MXFP4.basalt \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

---

## Roadmap

- [x] Wave 4D finalized & audited (`49c5918f`) — `+64%` to `+80%` over peer offload, `0.0%` prefill skew
- [x] Wave 5 finalized, cleaned & audited (`e48e585e0`) — **`20,112 tok/s` `pp65536` (`2.03×` peer)**, **`18,409 tok/s` `pp16384`**, **`0.00919` long KLD**, zero dead code & zero `getenv` knobs
- [ ] **N-GPU Ring/Tree TP:** Generalize beyond 2 ranks to 3–4+ GPUs with ring/tree collectives and `N`-way head/expert sharding
- [ ] **Upstream PR Split:** Peel off standalone kernel wins into crisp upstream PRs (see [`UPSTREAM_PR_PLAN.md`](UPSTREAM_PR_PLAN.md))

---

## Contributing & Support

- **Support:** Tested on Linux with **2× RTX 5070 Ti (`sm_120`)**. Best-effort community support via GitHub **Issues** and **Discussions**. For non-TP bugs or single-GPU questions, please report upstream at [`jesdga95/basalt`](https://github.com/jesdga95/basalt).
- **Hardware Reports Wanted:** If you run BasaltTP on other rigs (`2× RTX 5090`, `2× RTX 5060 Ti`, `4×` Blackwell, PCIe 3.0/4.0/5.0), please share `basalt-bench` output, `nvidia-smi topo -m`, exact flags, and commit SHA in Discussions.
- **Pull Requests:** Small, focused fixes and docs PRs are welcome. Please open an Issue first before starting a large feature PR.

---

## License

MIT License — see [LICENSE](LICENSE). Original engine by Jesús Gulfo ([`jesdga95/basalt`](https://github.com/jesdga95/basalt)).
