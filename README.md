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

Tested on **2× RTX 5070 Ti (16 GiB each, PCIe 5.0 ×8 P2P)** with a Ryzen 9 9900X and 123 GiB DDR5, running **Mistral 5 Nano Preview MXFP4** (`--kv int8 --max-context 65536 --spec 4 --seed 1`, mean of 2 runs, portable Release build `6d500ed60`).

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="BasaltTP TP=2 vs peer offload and 1x RTX 5090 reference" width="100%" />
</p>

| Test | Peer offload | BasaltTP (TP=2) | Gain vs peer | 1× RTX 5090 ref* |
| --- | ---: | ---: | ---: | ---: |
| `pp16384` | 10,047 tok/s | **19,107 ± 17 tok/s** (19,573 cold) | +90.2% (1.90×) | 11,620 tok/s |
| `pp65536` | 9,884 tok/s | **20,825 ± 21 tok/s** (20,847 cold) | +110.7% (2.11×) | 11,956 tok/s |
| `tg conv` | 194.8 tok/s | **349 ± 2 tok/s** (peak 351.1) | +79.2% (1.79×) | 283 tok/s |
| `tg struct` | 341.4 tok/s | **1,607 ± 2 tok/s** (peak 1,608.1) | +370.7% (4.71×) | 447 tok/s |
| `tg prose` | 180.3 tok/s | **343 ± 0 tok/s** (peak 343.6) | +90.2% (1.90×) | 268 tok/s |

<sub>*The 1× RTX 5090 (400 W) numbers are just for reference, taken from upstream `docs/models/mistral5.md` (`--kv int8 --spec 4`). Warm `T=32` code-edit bursts peak at **2,120.3 tok/s** (`15.09 ms/win`). Full run log and milestone table: [docs/benchmarks/mistral5-tp2.md](docs/benchmarks/mistral5-tp2.md).</sub>

## How it works

<p align="center">
  <img src="assets/architecture-tp2.svg" alt="How TP=2 splits dense layers, experts, and cold RAM across two GPUs" width="100%" />
</p>

Both cards hold half of every dense layer and their own disjoint set of MoE experts (~44% / 56%, skewed slightly to balance the work). Anything that doesn't fit in VRAM stays in system RAM and runs on the CPU with AVX-512. While each card computes its slice, activations sync directly over PCIe 5.0 P2P so the cards stay fed instead of waiting around.

<details>
<summary><b>Under the hood (kernel details)</b></summary>

- **Sequence-parallel prefill (`prompt_tp2_sp.hpp`, `mx8_dense.cu`):** 3-stream residual sharded across ranks with pipelined per-slice `Q8_0` reduce-scatter waits, fused `W_down` scatter-add (`-660 MiB/card` SP arena diet), 4× packed SDSA indexer gather, overlapped `qkv` projections across GDP and SDSA+MoE blocks, and a **3D+2D TMA `dense_paired` kernel** (1.32–1.38× faster on all 40 paired `sh_down`/`mlp.down` GEMMs, wired into both TP=2 and 1-GPU prefill).
- **Sparse attention (`sdsa_attend_tc.cuh`, `sdsa_panels.cuh`, `sdsa_sampled.cuh`):** SM120 `m16n8k32` INT8/FP8 Tensor Core `attend_rows_tc_h8_sel` (4-CTA), **paired-head SM120 FP8 Tensor Core indexer panels** (`idx_panels` / `idx_panel_scores`, zero extra VRAM), `uint4` decode `idx_scores`, and 1-pass sampled-threshold `idx_topk`. This is why 64K prefill runs faster per token than 16K.
- **32-row lossless verification & decode kernels:** Widened 32-row verify window with lossless record/numeric/edit/rejoin suffix forecasters (`--spec 4` neural MTP + up to 31 copied drafts), sparse paired MXFP8 `pair_down` + single-pass `full32` GEMV, `prmt.b32` E2M1 unpack + fused half-warp `up+ReLU²+mask`, fused `moe_plan_q8`, hybrid bit-exact `router_select_latent` on 16/32 rows, `rms_norm_pair`/`rms_norm_sum`, widened 32-row `mmvf_xs`, `DraftPolicy` hysteresis, compact exact short-list sampler (`try_sample_compact`), side-stream overlapped latent AR + `lat_up` via `tp_lat`, `PackedPre` chunk-16 Tensor Core WY GDP scan (`gdp_scan_tc`), and exact-shape TP=2 graph warming with bounded LRU graph caching.
- **Disjoint MoE store (`TpExpertStore`):** Asymmetric snake skew (`0x55AD`), single-`.sys`-fence 3-stripe `moe_ring` doorbell to the AVX-512 host tier (`decode_pair` + `YieldSpin` pool), aligned 16-byte MXFP4 prefill loads, vectorized `colmajor_w4` `cm_store`, and unified column-major ReLU² sparse `W_down` (2.25–2.71× faster down projection).
- **P2P collectives:** BF16 decode wire with early `pdl_launch_dependents()` (`tp_ar_wire.cuh`), priority-preserving captured decode/draft graphs, and block-32 `Q8_0` (`INT8 + BF16` ceil scale) sliced prefill all-reduce.
- **Head & drafting:** Striped block-128 LM head with 1-warp FP32 `tp_allmax_f32` global top-64 cutoff sync (active on both seeded and live unseeded `basalt serve` requests), greedy-only Draft-in-Verify, and opt-in Zen 5 + LTO host preset (`release-znver5-lto`).

</details>

**Qwen4-35B-A3B** TP=2 lives on the `qwen4exp-tp2-main` branch (open upstream PR [#2402](https://github.com/jesdga95/basalt/pull/2402)).

## Quality

Measured against vLLM BF16 ground truth with `--kv int8`. Speedups don't come from cutting corners on precision — anything that hurt KLD (like W4A4 `W_up`, which regressed long-context KLD by +20.7σ) was thrown out.

<p align="center">
  <img src="assets/gpu-balance-kld.svg" alt="GPU utilization balance and paired KLD quality checks" width="100%" />
</p>

| Slice | Rows | Mean KLD | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| 21-conv smoke (`v0.1.2`) | 26,133 | **0.004743 ± 0.000382** | **97.42%** | **1.0041** |
| 7 long convs live (`v0.1.2`) | 12,530 | **0.009651 ± 0.000406** | **96.75%** | **1.0093** |
| *Previous `v0.1.1` smoke / long (cold)* | *26,133 / 12,530* | *0.004814 / 0.009002* | *97.42% / 96.81%* | *1.0039 / 1.0090* |
| *Upstream 1× 5090 `--kv fp8` ref (all / long)* | 491,059 | *0.00601 / 0.0100* | *97.32%* | *1.0053* |

<details>
<summary><b>Test & verification summary (v0.1.2, commit `6d500ed60`)</b></summary>

- **Opus 5.5 `xhigh` adversarial audit (`0bff0f016..bc3a881a1`):** 0 CRITICAL, 1 HIGH, 3 MEDIUM, 7 LOW — all resolved (`aa0c281fb`): exact-shape TP=2 graph warming, `qwen4exp` `kHeadMaxT=16` isolation, removal of unreachable midpoint-checkpoint dead code, `pp16384` KL/top-8 distribution gate, duplicate `capture_ms_` fix, bounded LRU TP=2 graph cache, narrow `moe_plan_q8` invalid-ID mask, honest TP=2 `off_card_expert_share()` + `wide_verify_cap()`, accept-time forecast reuse, and dead CPU pool cleanup.
- `-DWERROR=ON -DBUILD_TESTING=ON`: clean portable build (`0` warnings), all 14 unit/kernel/serve test suites pass (`mistral5_tp_ops_test` 1,443/0, `mistral5_prefill_tp2_ops_test`, `mistral5_sdsa_parity`, `mx8_dense_test` 0 bit diffs on paired TMA, `moe_mxfp8_test`, `mmvq_mx_parity`, `bf16_gemv_parity`, `native_expert_parity`, `sampler_parity`, `pool_shared_test`, `mxfp4_cpu_rows_test`, `program_header_tests`, `spec_tests`, `tokenizer_test`, `test_pass_counts.py`).
- 7/7 CI static checks pass (`check_pdl_order` 116/116 audited, `check_isa_isolation` 0 leaks, `check_model_layering`, `check_cu_includes`, `check_stderr_logging`, `check_platform_boundary`, `flags/gen.py --check`).
- `mistral5_tp2_parity`: **15/15 ALL PASSED** (`one-token cos=0.9999364`, `frozen conv/struct/prose kl=0.00000 top8=8/8`, `frozen pp16384 top1=1 top8=7/8 kl=0.12387 greedy=16/16`, all 5 `spec8` & `s32` checks `32/32` exact).
- Live `basalt serve` OpenAI API smoke test (`qwen4-35b-a3b`, `mistral-5-nano` 262K, `mistral-5-nano-1m` 1M, `--spec 4`): verified clean lazy load, inference, and shutdown.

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

BasaltTP checks for direct GPU-to-GPU PCIe P2P automatically. If P2P isn't available, it falls back to portable mapped host RAM (`TpLink::Host`), or you can force either mode with `--diag-tensor-link p2p|host`. Host mode works for decode and logits, but disables `fp8_ag` and sequence-parallel prefill — so it's slower and wasn't freshly benchmarked on this release.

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
