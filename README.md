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

Tested on **2× RTX 5070 Ti (16 GiB each, PCIe 5.0 ×8 P2P)** with a Ryzen 9 9900X and 123 GiB DDR5, running **Mistral 5 Nano Preview MXFP4** (`--kv int8 --max-context 65536 --spec 8 --seed 1`, mean of 2 runs).

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="BasaltTP TP=2 vs peer offload and 1x RTX 5090 reference" width="100%" />
</p>

| Test | Peer offload | BasaltTP (TP=2) | Gain vs peer | 1× RTX 5090 ref* |
| --- | ---: | ---: | ---: | ---: |
| `pp16384` | 10,047 tok/s | **18,409 ± 32 tok/s** | +83.2% (1.83×) | 11,620 tok/s |
| `pp65536` | 9,884 tok/s | **20,112 ± 87 tok/s** | +103.5% (2.03×) | 11,956 tok/s |
| `tg conv` | 194.8 tok/s | **322 ± 10 tok/s** (peak 333.2) | +65.3% (1.65×) | 283 tok/s |
| `tg struct` | 341.4 tok/s | **555 ± 16 tok/s** (peak 574.1) | +62.6% (1.63×) | 447 tok/s |
| `tg prose` | 180.3 tok/s | **319 ± 8 tok/s** (peak 324.8) | +76.9% (1.77×) | 268 tok/s |

<sub>*The 1× RTX 5090 (400 W) numbers are just for reference, taken from upstream `docs/models/mistral5.md` (`--kv int8`, decode with `--spec 4`). Full run log and milestone table: [docs/benchmarks/mistral5-tp2.md](docs/benchmarks/mistral5-tp2.md).</sub>

## How it works

<p align="center">
  <img src="assets/architecture-tp2.svg" alt="How TP=2 splits dense layers, experts, and cold RAM across two GPUs" width="100%" />
</p>

Both cards hold half of every dense layer and their own disjoint set of MoE experts (~44% / 56%, skewed slightly to balance the work). Anything that doesn't fit in VRAM stays in system RAM and runs on the CPU with AVX-512. While each card computes its slice, activations sync directly over PCIe 5.0 P2P so the cards stay fed instead of waiting around.

<details>
<summary><b>Under the hood (kernel details)</b></summary>

- **Sequence-parallel prefill (`prompt_tp2_sp.hpp`):** 3-stream residual sharded across ranks with single-rounding `Q8_0` reduce-scatter and overlapped `qkv` projections across GDP and SDSA+MoE blocks.
- **Sparse attention (`sdsa_attend_tc.cuh`, `sdsa_sampled.cuh`):** SM120 `m16n8k32` INT8/FP8 Tensor Core `attend_rows_tc_h8_sel` (4-CTA) with 1-pass sampled-threshold `idx_topk` and 16-byte `cp.async.cg` scoring. This is why 64K prefill runs faster per token than 16K.
- **Fused kernels:** `mx8_dense::dense_relu2_mxfp8`, `PackedPre` chunk-16 Tensor Core WY GDP scan (`gdp_scan_tc`), `gdp_conv_prep_gram_prompt`, bit-exact `native_mxfp8_mmvq_relu2_q8_1`, and `bf16_f32_mmvf_xs` for routers.
- **Disjoint MoE store (`TpExpertStore`):** Asymmetric snake skew (`0x55AD`), single-`.sys`-fence `moe_ring` doorbell to the AVX-512 host tier, and unified column-major ReLU² sparse `W_down` (2.25–2.73× faster down projection).
- **P2P collectives:** BF16 decode wire with early `pdl_launch_dependents()` (`tp_ar_wire.cuh`) and block-32 `Q8_0` (`INT8 + BF16` ceil scale) sliced prefill all-reduce.
- **Head & drafting:** Striped block-128 LM head with 1-warp FP32 `tp_allmax_f32` global top-64 cutoff sync (7.7× faster GPU 1 `mx_vrescore`, 24.5× faster GPU 0 `tp_head_finish`) and greedy-only Draft-in-Verify.

</details>

**Qwen4-35B-A3B** TP=2 lives on the `qwen4exp-tp2-main` branch (open upstream PR [#2402](https://github.com/jesdga95/basalt/pull/2402)).

## Quality

Measured against vLLM BF16 ground truth with `--kv int8`. Speedups don't come from cutting corners on precision — anything that hurt KLD (like W4A4 `W_up`, which regressed long-context KLD by +20.7σ) was thrown out.

<p align="center">
  <img src="assets/gpu-balance-kld.svg" alt="GPU utilization balance and paired KLD quality checks" width="100%" />
</p>

| Slice | Rows | Mean KLD | Top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: |
| 21-conv smoke | 26,133 | **0.004814 ± 0.000374** | **97.42%** | **1.0039** |
| 7 long convs (cold tier) | 12,530 | **0.009190 ± 0.000255** | **96.85%** | **1.0087** |
| 7 long convs (live tier) | 12,530 | **0.009674 ± 0.000451** | **96.78%** | **1.0091** |
| *Upstream 1× 5090 `--kv fp8` ref (all / long)* | 491,059 | *0.00601 / 0.0100* | *97.32%* | *1.0053* |

<details>
<summary><b>Test & verification summary (commit `e48e585e0`)</b></summary>

- `-DWERROR=ON -DBUILD_TESTING=ON`: 11/11 targets clean, 8/8 test binaries pass.
- 7/7 CI static checks pass (`check_pdl_order`, `check_isa_isolation`, `check_model_layering`, `check_cu_includes`, `check_stderr_logging`, `check_platform_boundary`, `flags/gen.py --check`).
- `mistral5_tp2_parity`: 13/13 pass (`one-token cos=0.9999526`, `frozen pp16384 cos=0.98577`, all `spec8` 32/32 exact).
- `mistral5_long_gate.py`: 4/4 exact needle hits up to 58.7K tokens (17,545 tok/s HTTP wall, 124 / 114 MiB free).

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
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
```

**4. Or run the benchmark**

```sh
./bin/basalt-bench \
  --model models/Mistral-5-Nano-Preview-MXFP4.basalt \
  -t conv,struct,prose -p 16384,65536 -r 2 --seed 1 -- \
  --gpu 0,1 --gpu-mode tensor --kv int8 --max-context 65536 --spec 8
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
