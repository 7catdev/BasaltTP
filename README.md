<p align="center">
  <img src="assets/basalttp-banner.svg" alt="BasaltTP — Multi-GPU Tensor Parallelism" width="100%" />
</p>

<h3 align="center">Run big models faster across multiple Blackwell GPUs.</h3>
<p align="center">Balanced tensor parallelism (TP=2 today, more GPUs later) with no drop in output quality.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quality">Quality</a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#help">Help</a>
</p>

---

With normal peer offload on two RTX 5070 Ti cards, the main GPU does most of the work (~87%) while the second card sits mostly idle (~14%). BasaltTP splits every layer across both cards instead, keeping them busy together (~92% / 92% on decode, 87% / 87% on prefill).

## Benchmarks

Tested on **2× RTX 5070 Ti (16 GiB each, PCIe 5.0 ×8 P2P, 330 W)** with a Ryzen 9 9900X and 123 GiB DDR5, running **Mistral 5 Nano Preview MXFP4** (`--kv int8 --max-context 65536 --spec 4 --seed 1`, Basalt **v0.10.0** base, portable Release build `607bf38ec`).

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="BasaltTP TP=2 vs peer offload and 1x RTX 5090 reference" width="100%" />
</p>

| Test | 1× RTX 5070 Ti (stock / v0.1.3) | Peer offload | BasaltTP (TP=2) | Gain vs peer | 1× RTX 5090 ref* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp16384` | 8,791 / **8,880** tok/s | 10,047 tok/s | **18,489 ± 49 tok/s** (`19,194` `--spec 0`) | +84.0% (1.84×) | 11,620 tok/s |
| `pp65536` | 8,763 / **9,090** tok/s | 9,884 tok/s | **20,862 tok/s** (`19,465` wall) | +111.1% (2.11×) | 11,956 tok/s |
| `tg conv` | 118 / **154** tok/s (+31.0%) | 194.8 tok/s | **339 ± 0 tok/s** (`320` host link) | +74.0% (1.74×) | 283 tok/s |
| `tg struct` | 393 / **638** tok/s (+62.4%) | 341.4 tok/s | **1,570 ± 28 tok/s** (`1,409` host link) | +359.9% (4.60×) | 447 tok/s |
| `tg prose` | 125 / **167** tok/s (+33.1%) | 180.3 tok/s | **327 ± 0 tok/s** (`328` host link) | +81.4% (1.81×) | 268 tok/s |

<sub>*The 1× RTX 5090 (400 W) numbers are for reference, taken from upstream `docs/models/mistral5.md` (`--kv int8 --spec 4`). Without drafting (`--spec 0`), TP=2 decodes **254 / 259 / 258 tok/s** and reads `pp16384` at **19,194 tok/s**. With **v0.1.3.1** elastic 1M KV borrowing + split MTP arena (`--max-context 1048576`), TP=2 holds **7,484 GPU experts** (`3,728 + 3,756`) and runs at full speed (`pp16384` **18,758**, `pp65536` **20,716**, `pp131072` **19,162**, live decode **335–353 tok/s**). Full run log and milestone table: [docs/benchmarks/mistral5-tp2.md](docs/benchmarks/mistral5-tp2.md).</sub>

## How it works

<p align="center">
  <img src="assets/architecture-tp2.svg" alt="How TP=2 splits dense layers, experts, and cold RAM across two GPUs" width="100%" />
</p>

Both cards hold half of every dense layer and their own disjoint set of MoE experts (~44% / 56%, skewed slightly to balance the work). Anything that doesn't fit in VRAM stays in system RAM and runs on the CPU with AVX-512. While each card computes its slice, activations sync directly over PCIe 5.0 P2P so the cards stay fed instead of waiting around.

<details>
<summary><b>Under the hood (kernel details)</b></summary>

- **Basalt v0.10.0 rebase & lifted TP=2 collectives (`tp_allreduce`, `tp_head`, `mx_vhead`):** Rebased cleanly onto upstream Basalt v0.10.0 (`4ecfb1a273`) with model-agnostic TP=2 collectives shared across `qwen4exp` and `mistral5`, exact `--gpu-plan` TP=2 dry-run planning (`3,588` GPU 0 / `3,616` GPU 1 / `7,644` host), and `tp_recover_or_exit` (`hard_exit(1)` on unrecoverable timeouts).
- **Sequence-parallel prefill (`prompt_tp2_sp.hpp`, `mx8_dense.cu`):** 3-stream residual sharded across ranks with pipelined per-slice `Q8_0` reduce-scatter waits, opt-in fused `W_down` scatter-add, 4× packed SDSA indexer gather, overlapped `qkv` projections across GDP and SDSA+MoE blocks, and persistent TMA `dense`, `dense_relu2_mxfp8`, and **3D+2D TMA `dense_paired`** wired into both TP=2 and 1-GPU prefill.
- **Sparse attention (`sdsa_attend_tc.cuh`, `sdsa_panels.cuh`, `sdsa_sampled.cuh`):** SM120 `m16n8k32` INT8/FP8 Tensor Core `attend_rows_tc_h8_sel` (4-CTA), paired-head SM120 FP8 Tensor Core indexer panels (`idx_panels` / `idx_panel_scores`, zero extra VRAM), `uint4` decode `idx_scores`, and 1-pass sampled-threshold `idx_topk`.
- **32-row lossless verification & decode kernels:** Widened 32-row verify window (`--spec 4` neural MTP + up to 31 copied drafts), sparse paired MXFP8 `pair_down` + single-pass `full32` GEMV, `prmt.b32` E2M1 unpack + fused half-warp `up+ReLU²+mask`, fused `moe_plan_q8`, `router_select_latent`, `native_mxfp8_mmvq_relu2_q8_1`, widened 32-row `mmvf_xs`, compact exact short-list sampler (`try_sample_compact`), side-stream overlapped latent AR + `lat_up` via `tp_lat`, `PackedPre` chunk-16 Tensor Core WY GDP scan (`gdp_scan_tc`, caller-owned scratch), and bounded LRU TP=2 graph caching.
- **Disjoint MoE store (`TpExpertStore`):** Elastic KV borrowing of the unbacked KV tail past 32K (holding **7,484** GPU experts at 1M context instead of 3,508), split main-layer (`cache`) and drafter (`mtp_cache`) segmented arenas so prefill borrows idle MTP VRAM first while KV growth trims only cold main-layer depth (keeping all 512 MTP experts resident up to 1M), shared admission constants and `kLayerSlotWeights` (`pack.hpp`), single-`.sys`-fence 3-stripe `moe_ring` doorbell to the AVX-512 host tier (`decode_pair` + direct FP32 sparse `W_down` accumulation), early exit on TP sync abort, and unified column-major ReLU² sparse `W_down` across CPU, GPU decode, and GPU prefill (`colmajor_w4`).
- **P2P & host-link collectives:** BF16 P2P / FP32 host decode wire with early `pdl_launch_dependents()` (`tp_ar_wire.cuh`), block-32 `Q8_0` (`INT8 + BF16`) sliced prefill all-reduce, striped block-128 LM head with `tp_allmax_f32` global top-64 cutoff sync, and greedy-only Draft-in-Verify.

</details>

**Upstream PRs on `jesdga95/basalt`:** Mistral 5 single-GPU kernels ([#3827](https://github.com/jesdga95/basalt/pull/3827)), Mistral 5 TP=2 ([#3828](https://github.com/jesdga95/basalt/pull/3828)), and **Qwen4-35B-A3B** TP=2 (merged in [#2402](https://github.com/jesdga95/basalt/pull/2402)).

## Quality

Measured against vLLM BF16 ground truth on the **full 417-conversation official quality suite** (491,059 assistant rows, up to 34K context) and 21-conversation `--smoke` subset. Tensor mode lands within **0.2σ** of upstream's single-card baseline, and `--kv int8` lowers KLD even further.

<p align="center">
  <img src="assets/gpu-balance-kld.svg" alt="GPU utilization balance and paired KLD quality checks" width="100%" />
</p>

| Slice | Rows | Mean KLD | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| **Full 417 convs TP=2 (`v0.1.3`, `--kv fp8 --spec 0`)** | **491,059** | **0.006056 ± 0.000162** | **97.29 ± 0.06%** | **1.005346** |
| *Upstream 1× 5090 ref (`--kv fp8 --spec 0`, all / long)* | 491,059 | *0.00601 ± 0.00016 / 0.0100* | *97.32%* | *1.0053* |
| **21-conv smoke TP=2 (`v0.1.3`, `--kv int8 --spec 0`)** | **26,133** | **0.004800 ± 0.000390** | **97.44 ± 0.23%** | **1.003986** |
| 21-conv smoke 1-GPU (`v0.1.3`, `--kv int8 --spec 0`) | 26,133 | **0.004842 ± 0.000395** | **97.39 ± 0.21%** | **1.004244** |
| 21-conv smoke 1-GPU (`v0.1.3` vs stock `main`, `--kv fp8`) | 26,133 | **0.005252** vs 0.005370 | **97.35%** vs 97.32% | **1.004729** vs 1.004854 |

<details>
<summary><b>Test & verification summary (v0.1.3, Basalt v0.10.0 base `d932a2f31`)</b></summary>

- **Opus 5.5 `xhigh` adversarial PR audit (`origin/main..d932a2f31`):** 0 CRITICAL — all HIGH/MEDIUM findings resolved: non-short-circuiting `tp_recover_or_exit` (`hard_exit(1)` on unrecoverable timeouts), full 417-conv quality suite + 1-GPU sparse-down KLD proof, shared `kLayerSlotWeights` & admission constants in `pack.hpp`, explicit paired MXFP8 OOM/fallback guards, removal of dead `gdp_scan_tc` `cudaMalloc` allocator / dead FP8 wire / `mark_done_r1` / `merge_r0`, post-settle logit re-gather check, doorbell early exit on TP sync abort, and expanded `mmvq_mx_parity` across all 4 paired `K` sizes + bit-exact fused ReLU².
- `-DBASALT_MODELS=all -DWERROR=ON -DBUILD_TESTING=ON`: all 11 models (759 targets) compile and link cleanly with `0` warnings; all unit & kernel parity suites pass (`mistral5_tp_ops_test` 1,299/0, `mistral5_prefill_tp2_ops_test` 257/0, `tp_allreduce_parity`, `mx_vhead_parity`, `mistral5_sdsa_parity` + `--panels`, `mx8_dense_test`, `moe_mxfp8_test`, `mmvq_mx_parity`, `bf16_gemv_parity`, `native_expert_parity --gateless --down-sparse`, `sampler_parity`, `mxfp4_cpu_rows_test`, `qwen4exp_tp_prompt_coord_test`, `mistral5_vision_test`, `mistral5_kv_ensure_test`, `mistral5_peer_exchange_parity`, `mistral5_kernels_parity`).
- 8/8 CI static checks pass (`check_file_lines`, `check_pdl_order` 118/118 audited, `check_isa_isolation` 0 AVX-512 leaks, `check_model_layering`, `check_cu_includes`, `check_stderr_logging`, `check_platform_boundary`, `tools/flags/gen.py --check`).
- `mistral5_tp2_parity`: **15/15 ALL PASSED** (`one-token cos=0.999954`, `frozen conv/struct/prose kl=0.00000 top8=8/8`, `frozen/live pp16384 cos=0.9932/0.9943`, all 5 `spec4` & 32-row verify checks `32/32` exact).
- `--gpu-plan` TP=2 dry run matches live startup to the exact expert (`3,588` GPU 0 / `3,616` GPU 1 / `7,644` host), and 2-GPU `--gpu-mode peer` verified regression-free.

</details>

## Quick start

Right now `main` targets **Mistral 5 Nano Preview MXFP4** on two NVIDIA Blackwell GPUs (`sm_120`, Linux). You'll need CMake 3.30+ and a CUDA 13 Blackwell toolchain.

**1. Build**

```sh
cmake --workflow --preset release
```

**2. Grab the model pack** (~55.2 GiB)

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

**3. Run the server** (OpenAI and Anthropic compatible API)

```sh
./bin/basalt serve \
  --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4
```

**4. Or run the benchmark**

```sh
./bin/basalt-bench \
  --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 4
```

<details>
<summary><b>Direct P2P vs host-RAM fallback (GeForce setup)</b></summary>

BasaltTP checks for direct GPU-to-GPU PCIe P2P automatically. If P2P isn't available, it falls back to portable mapped host RAM (`TpLink::Host`), or you can force either mode with `--diag-tensor-link p2p|host`. Host mode decodes nearly as fast (`320` conv / `1,409` struct / `328` prose tok/s), while disabling `fp8_ag` and sequence-parallel prefill (`pp16384 = 7,774 tok/s`).

On consumer GeForce cards, getting the full P2P numbers above requires direct P2P enabled (tested on Linux driver `595.112.07`, `PHB` topology, Above 4G Decoding / Resizable BAR enabled in BIOS) with kernel params like:

```text
amd_iommu=off
nvidia.NVreg_EnableResizableBar=1
nvidia.NVreg_RegistryDwords=ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=1
nvidia.NVreg_RegistryDwordsPerDevice=pci=<gpu0-bus-id>;RMForceStaticBar1=1;RMIncreaseRsvdMemorySizeMB=24;pci=<gpu1-bus-id>;RMForceStaticBar1=1;RMIncreaseRsvdMemorySizeMB=24;
```

Find your bus IDs with `nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader` (note: Intel systems use `intel_iommu=off` instead of `amd_iommu=off`).

</details>

## What's next

- **More than 2 GPUs:** ring/tree collectives and N-way sharding for 3–4+ Blackwell cards.
- **Upstreaming:** splitting standalone kernel wins into smaller PRs for upstream Basalt.

## Help

This is tested on Linux with **2× RTX 5070 Ti**. Support is best-effort through **Issues** and **Discussions**. If you hit a single-GPU or non-TP bug, report it upstream instead.

If you test BasaltTP on other hardware (`2× 5090`, `2× 5060 Ti`, `4×` Blackwell, PCIe 3/4/5), I'd love to see your `basalt-bench` output, `nvidia-smi topo -m`, flags, and commit SHA in **Discussions**.

Small fixes and docs PRs are welcome. Open an issue first if you're thinking about something big.

## Credits & license

Built on [jesdga95/basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo ([original README](UPSTREAM_README.md)). Released under the [MIT License](LICENSE).
