# Inkling-2-Mini on One Intel Arc Pro B70 (32 GB)

Full reproduction guide for running the official, unmodified **Inkling-2-Mini** checkpoint (`26.4B` total / `~3.4B` active looped MoE, native NVFP4 + MXFP8 + BF16 attention, vision enabled) on a single **Intel Arc Pro B70 (32 GB)** at the stock 180 W power limit with vLLM XPU.

![Inkling-2-Mini B70 Benchmarks](inkling2-mini-b70-benchmarks.png)

## Headline Numbers (Single B70, Stock 180 W, Vision Enabled)

All numbers below use the **official unmodified checkpoint** (no requantization, no pruned draft vocab, vision kept enabled):

| Workload | Speed | Notes |
|---|---|---|
| Single-stream raw decode (`B=1`, FULL XPU Graph) | **50.5 – 51.7 tok/s** (`19.5 ms/tok`) | `7.5x` vs M1 eager (`6.8 tok/s`); real 512-tok chat prompts |
| Single-stream DSpark `K=7` greedy (`T=0.0`, real chat) | **72.1 – 88.9 tok/s** | Coding API `88.9`, Refactor `75.7`, Math `72.9`, Prose `72.1`; **100% (64/64) exact greedy parity** |
| Single-stream DSpark `K=7` sampled (`T=0.6, top_p=0.95`) | **69.1 – 93.4 tok/s** | Math `93.4`, Refactor `70.5`, Prose `69.1` (warmed sampler) |
| Single-stream DSpark `K=7` direct code completion (non-chat) | **114.2 tok/s** | Counting synthetic: `206.0 tok/s` |
| Coding-agent **128K ctx** (`FP8_DENSE=1` + `manifold_5b5b_fp16` + DSpark `K=7`) | **86.4 tok/s** (`B=1`) / **204.8 tok/s** (`B=4`) | **286,520 KV tokens** (`2.19x` @ 128K, `8.27 GiB` KV @ `0.92` util, `cos=0.998`); `B=32`: **575.1 tok/s** |
| Coding-agent **256K ctx** (`FP8_DENSE=1` + `manifold_2b2b` + DSpark `K=7`) | **105.0 tok/s** (`B=1`) / **168.4 tok/s** (`B=4`) | **528,348 KV tokens** (`2.02x` @ 256K, `8.22 GiB` KV @ `0.92` util); `B=32`: **597.5 tok/s** |
| Max concurrent streams (**128K max context + vision**, BF16 KV) | **1,323.5 tok/s gen** / **1,598.7 total** | **112 simultaneous streams** (`11.8 tok/s/stream`), **0 preemptions**, `145.6K` KV tokens (`8.68 GiB`) |
| Cold real-codebase prefill (Python source, `max_tokens=1`) | **3,785.9 tok/s** (3.8K tok) | `512`: `2,978`, `1K`: `2,958`, `2K`: `3,518`, `3.8K`: `3,786` (`3.9x` vs Triton `970 tok/s`) |

## Why `--max-num-batched-tokens 2048` Unlocks 128K Context + Vision

Inkling-2-Mini has 48 logical attention layers (8 global full-attention + 40 sliding-window `sw=1024`) plus 24 short-conv state layers (`INKLING_SCONV_SWA`, `sw=4`, `head_size=1024`).

With vLLM's defaults (`max_num_batched_tokens=8192` + async scheduling depth 2 = `16,384` in-flight tokens), vLLM's `SlidingWindowManager` reserves **12.0 GiB** of KV cache for the short-conv layers alone — 3x more than the entire 128K global KV cache (`4.0 GiB`), causing startup to demand `18.69 GiB` KV cache and fail on a 32 GB card.

Setting `--max-num-batched-tokens 2048` drops the in-flight reservation and startup activation profiling memory simultaneously:
- Weights + vision + non-torch overhead: `19.9 GiB` (`18.21 GiB` model weights)
- Available KV cache at `--gpu-memory-utilization 0.96`: **`8.68 GiB`** = **`145,584` KV tokens** (`1.11x` concurrency at full 128K context, **112 simultaneous streams** at 256-tok outputs with 0 preemptions)
- Prefill throughput stays near peak (`3,518 tok/s` at 2K tokens).

## Prerequisites

- **GPU:** Intel Arc Pro B70 32 GB (`bmg-g31`, 32 Xe-cores / 256 XVEs, 608 GB/s GDDR6)
- **Driver / Runtime:** Intel Xe KMD + Level Zero + oneAPI DPC++ compiler (`icpx` 2025.2+ for AOT Xe2 kernels)
- **Python env:** Python 3.12 with PyTorch XPU (`torch 2.11+` / Intel XPU nightlies) and Intel Triton XPU (`triton-xpu`)
- **Dual-GPU machines (NVIDIA + Intel in the same box):** always export `CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu` so vLLM's platform resolver and Triton driver selector bind cleanly to XPU (upstream fix: [vllm#70720](https://github.com/vllm-project/vllm/pull/70720)).
- **Level Zero symlink check (Fedora / Ubuntu):** if `icpx` or `vllm-xpu-kernels` cannot find `libze_loader.so`, ensure `libze_loader.so` points to `libze_loader.so.1` and Level Zero headers are installed.

## Step-by-Step Build (From Source)

### 1. Clone the B70 vLLM Branch and Install Editable

All Inkling-2 XPU model code, DSpark `K=7` support, Xe2-tuned Triton `rel_attention`, the `sort_tokens_by_expert` XPU graph fix, and the standalone Xe2 SYCL/CUTLASS kernel sources live on [`riceharvest/vllm` branch `xpu/inkling2-b70`](https://github.com/riceharvest/vllm/tree/xpu/inkling2-b70):

```bash
git clone -b xpu/inkling2-b70 https://github.com/riceharvest/vllm.git vllm-inkling2
cd vllm-inkling2

# Install vLLM in editable mode for XPU (reusing your existing PyTorch XPU venv)
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu pip install --no-build-isolation --no-deps -e .
```

### 2. Build the AOT Intel Xe2 Kernels (`_inkling2_xe2.so` and `_inkling2_cutlass_xe2.so`)

The branch ships a single build script (`vllm/models/inkling2/xpu/csrc/build_xe2.sh`) that AOT-compiles both custom extensions for `bmg-g31` (Arc Pro B70):

- **`_inkling2_xe2.so`** (`moe_inkling2_xe2.cpp`): fused Xe2 SYCL kernels for NVFP4/MXFP8 MoE decode (`B<=16`), BF16 `qkvr`/`wo_ud` GEMV (`B<=2`), fused `silu_mul` + softcap, fused `lm_head` + softcap (`601 GB/s`), and fused loop/RMSNorm/short-conv ops.
- **`_inkling2_cutlass_xe2.so`** (`cutlass_inkling2_xe2.cpp`): CUTLASS Xe2 XMX/DPAS grouped GEMM for `NVFP4 (E2M1 x E4M3, gs=16)` and `MXFP8 (E4M3 x UE8M0, gs=32)` used for prefill and batched decode (`B>16`).

```bash
# Source Intel oneAPI environment
source /opt/intel/oneapi/setvars.sh

# Clone intel/sycl-tla for the CUTLASS Xe2 DPAS headers
git clone https://github.com/intel/sycl-tla.git ~/sycl-tla

# Compile both AOT Xe2 extensions directly into vllm/models/inkling2/xpu/
cd vllm-inkling2/vllm/models/inkling2/xpu/csrc
PYTHON=$(which python) SYCL_TLA_DIR=~/sycl-tla ./build_xe2.sh bmg-g31
```

> **Note:** On pure upstream `vllm-xpu-kernels` once [PR #735](https://github.com/vllm-project/vllm-xpu-kernels/pull/735) lands, `vllm/models/inkling2/xpu/moe.py` automatically dispatches `NVFP4`/`MXFP8` grouped GEMM to `torch.ops._xpu_C.cutlass_grouped_gemm_interface` without needing `_inkling2_cutlass_xe2.so`.

### 3. Download the Official Inkling-2-Mini Checkpoint

Download the official unmodified checkpoint (including `mtp.safetensors` for DSpark `K=7`) to a fast NVMe/SSD path, e.g. `~/models/Inkling-2-Mini`.

## Serving Commands

### Mode A: High-Concurrency Server (128K Max Context + Vision Enabled)

Supports full 128K single-request context (`145,584` KV tokens, `8.68 GiB` KV) and up to **112 simultaneous streams** with zero preemptions:

```bash
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu \
vllm serve ~/models/Inkling-2-Mini \
  --served-model-name inkling2-mini \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.96 \
  --no-enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL","cudagraph_capture_sizes":[1,4,8,16,32,48,64,80,96,112,128]}' \
  --port 8000
```

### Mode B: Fast Single-Stream Interactive Server (DSpark `K=7` Speculative Decoding + Vision)

Delivers **72–93 tok/s** on real chat-templated prompts (`114 tok/s` direct code completion) with **100% exact greedy parity** against raw decode. Because DSpark adds draft weights + draft KV cache, size `--max-model-len` to fit the remaining VRAM (e.g. `2048`–`4096` with vision, or larger if you cap `--max-num-batched-tokens 1024`):

```bash
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu \
vllm serve ~/models/Inkling-2-Mini \
  --served-model-name inkling2-mini \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"method":"dspark","model":"~/models/Inkling-2-Mini","num_speculative_tokens":7}' \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL","cudagraph_capture_sizes":[1,2,4,8,16]}' \
  --port 8000
```

### Mode C: Coding-Agent Server (128K–256K Context + FP8 Dense + Packed Manifold-KV + DSpark `K=7`)

Best all-around setup for coding agents (deep per-stream context, prefix caching across shared repo/system prompts, fast interactive decode):

- **`VLLM_INKLING2_FP8_DENSE=1`**: dynamically quantizes BF16 attention (`qkvr`, `wo_ud`), DSpark dense projections, and a single shared `lm_head` to per-channel FP8 E4M3 W8A16 (`_xpu_C.fp8_gemm_w8a16`, ~571–587 GB/s on B70), freeing ~1.39 GiB VRAM and cutting the `B=1` active byte budget from `5.56 GB/tok` to `~3.79 GB/tok` (`+26%` `B=1` DSpark throughput: `90.7 -> 114.5 tok/s`).
- **`VLLM_INKLING2_MANIFOLD_KV=manifold_5b5b_fp16`** *(3.12x KV compression, `cos=0.998` vs BF16)* or **`manifold_2b2b`** *(7.53x KV compression)*: packs **all 51 attention layers** (48 Inkling-2 visits + 3 DSpark draft layers) into packed `uint8` paged KV with fused Triton Hadamard-rotated relative-bias attention (`manifold_rel_attn.py`), avoiding cross-group `page_size_padded` bloat.

```bash
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu \
VLLM_INKLING2_FP8_DENSE=1 \
VLLM_INKLING2_MANIFOLD_KV=manifold_5b5b_fp16 \
vllm serve ~/models/Inkling-2-Mini \
  --served-model-name inkling2-mini \
  --max-model-len 131072 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 0}' \
  --speculative-config '{"method":"dspark","model":"~/models/Inkling-2-Mini","num_speculative_tokens":7}' \
  --port 8000
```

Swap to `VLLM_INKLING2_MANIFOLD_KV=manifold_2b2b` + `--max-model-len 262144` for **256K context per stream** (`528K+` KV pool tokens).

#### Verified Coding-Agent Results (`max_num_seqs=4`, `max_num_batched_tokens=1024`, `gpu_memory_utilization=0.92`, DSpark `K=7`)

| Preset | `max_model_len` | Total KV Pool | Concurrency @ Max Len | `B=1` Decode | `B=4` Decode |
|---|---:|---:|---:|---:|---:|
| `manifold_5b5b_fp16` *(recommended)* | `131,072` (128K) | **286,520 tok** (`8.27 GiB`) | **2.19x @ 128K** | **86.4 tok/s** | **204.8 tok/s** (`51.2/user`) |
| `manifold_2b2b` *(max context)* | `262,144` (256K) | **528,348 tok** (`8.22 GiB`) | **2.02x @ 256K** | **105.0 tok/s** | **168.4 tok/s** (`42.1/user`) |

*(At `--gpu-memory-utilization 0.95–0.96`, another ~1.5–1.8 GiB of KV VRAM is available, pushing `manifold_5b5b_fp16` past `330K` KV tokens and `manifold_2b2b` past `640K` KV tokens.)*

#### Opt-In Inkling-2 XPU Environment Variables (`xpu/inkling2-b70`)

| Env Var | Values | Effect |
|---|---|---|
| `VLLM_INKLING2_FP8_DENSE` | `0` (default) / `1` | W8A16 FP8 dense attention + DSpark + shared `lm_head` (`-32%` `B=1` bytes, `+1.39 GiB` KV VRAM) |
| `VLLM_INKLING2_MANIFOLD_KV` | `""` (default), `manifold_5b5b_fp16`, `manifold_2b2b` | Packed Manifold-KV (KV800) across all 48 Inkling-2 + 3 DSpark layers |
| `VLLM_INKLING2_LOOP_PASSES` | `3` (default), `1`, `2` | Override core loop pass count (remaps DSpark aux layers automatically) |
| `VLLM_INKLING2_MOE_TOPK` | `8` (default), `1..8` | Override active MoE experts per token with weight-preserving renormalization |

**Tip on sampled (`T > 0`) latency:** send one short `temperature=0.6` warmup request right after server startup so Intel Triton finishes compiling `_topk_topp_kernel` before timing your first real sampled prompt (otherwise the very first sampled request takes a one-time JIT hit).

## Full Benchmark Breakdown

### 1. Single-Stream Decode (`B=1`, 512 Output Tokens, Official Checkpoint, Stock 180 W)

All chat prompts use the model's native chat template (`apply_chat_template(..., add_generation_prompt=True)`).

| Prompt | Raw FULL Graph (`T=0`) | DSpark `K=7` (`T=0`) | DSpark `K=7` (`T=0.6, top_p=0.95`) | Greedy Parity (64 tok) |
|---|---:|---:|---:|---|
| `coding_api` (async rate-limited HTTP client) | `50.82 tok/s` (`19.68 ms`) | **88.94 tok/s** (`11.24 ms`) | *first-run JIT spike (`33.4`)* | **64/64 (100%)** |
| `code_refactor` (asyncio streaming pipeline) | `50.45 tok/s` (`19.82 ms`) | **75.65 tok/s** (`13.22 ms`) | **70.53 tok/s** (`14.18 ms`) | **64/64 (100%)** |
| `math_algo` (O(n log n) constrained LIS) | `51.24 tok/s` (`19.52 ms`) | **72.88 tok/s** (`13.72 ms`) | **93.41 tok/s** (`10.71 ms`) | **64/64 (100%)** |
| `tech_prose` (MoE serving analysis) | `51.29 tok/s` (`19.50 ms`) | **72.11 tok/s** (`13.87 ms`) | **69.10 tok/s** (`14.47 ms`) | **64/64 (100%)** |
| Direct code completion (non-chat) | `51.3 tok/s` | **114.24 tok/s** | — | verified |

### 2. Concurrent Streams Scaling (`128K` Max Context, Vision Enabled, Unique Prompts, Prefix Cache OFF)

Measured with `max_model_len=131072`, `max_num_batched_tokens=2048`, `gpu_memory_utilization=0.96`, `enable_prefix_caching=False`, unique ~53-token chat prompts per stream, `256` output tokens/stream (`ignore_eos=True`), `FULL` XPU Graph (`8.68 GiB` KV cache = `145,584` KV tokens):

| Concurrent Streams (`B`) | Aggregate Gen (tok/s) | Per-Stream (tok/s) | Total Prompt+Gen (tok/s) | Peak Running | Preemptions | Wall Time |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `51.04` | `51.04` | `61.41` | 1 | 0 | `5.02 s` |
| 4 | `146.99` | `36.75` | `177.71` | 4 | 0 | `6.97 s` |
| 8 | `240.19` | `30.02` | `289.69` | 8 | 0 | `8.53 s` |
| 16 | `394.72` | `24.67` | `476.05` | 16 | 0 | `10.38 s` |
| 32 | `643.05` | `20.10` | `775.56` | 32 | 0 | `12.74 s` |
| 48 | `791.27` | `16.48` | `954.32` | 48 | 0 | `15.53 s` |
| 64 | `946.85` | `14.79` | `1,142.24` | 64 | 0 | `17.30 s` |
| 80 | `1,120.45` | `14.01` | `1,352.47` | 80 | 0 | `18.28 s` |
| 96 | `1,255.24` | `13.08` | `1,515.77` | 96 | 0 | `19.58 s` |
| **112 (Max 0-preempt)** | **1,323.49** | **11.82** | **1,598.65** | **112** | **0** | **`21.66 s`** |
| 128 *(KV saturated)* | `1,248.86` *(1,638.3 steady)* | `9.76` | `1,508.82` | 128 → 115 | 20 | `26.24 s` |
| 144 *(KV saturated)* | `1,136.20` | `7.89` | `1,372.94` | 144 → 115 | 58 | `32.44 s` |

At `B=112`, steady-state decode logged by vLLM reaches **`1,425.9 tok/s`** (`78.6%` mid-run KV cache usage, 0 preemptions). At `B=128`, steady-state momentarily peaks at **`1,638.3 tok/s`** before KV hits `99.5%` and vLLM preempts 20 requests.

### 3. Cold Real-Codebase Prefill (`max_tokens=1`, Prefix Cache Bypassed)

Real Python source code (`model.py` + `attention.py`), comparing before and after CUTLASS Xe2 DPAS grouped GEMM + Xe2-tuned `rel_attention` (`BM=32/BN=32`, contiguous K-load):

| Prompt Length | Before (Triton MoE) | After (CUTLASS Xe2 DPAS) | Speedup |
|---:|---:|---:|---:|
| `511` tok | `748 tok/s` | **2,977.7 tok/s** (`171.6 ms`) | `4.0x` |
| `1,023` tok | `1,264 tok/s` | **2,957.5 tok/s** (`345.9 ms`) | `2.3x` |
| `2,047` tok | `1,447 tok/s` | **3,518.1 tok/s** (`581.8 ms`) | `2.4x` |
| `3,799` tok | `969.6 tok/s` | **3,785.9 tok/s** (`1,003.4 ms`) | **3.9x** |

*(Synthetic repeated text at 2K tokens peaks at `5,218.8 tok/s` / `391.9 ms` due to concentrated expert routing.)*

### 4. Paired-Subprocess Kernel-Only ABBA (`A1 -> B1 -> B2 -> A2`, `2026-12-05`)

To isolate the **pure end-to-end speedup of the custom Xe2 kernels** (`_inkling2_xe2.so` + `_inkling2_cutlass_xe2.so`) with identical model, BF16 dense weights (`VLLM_INKLING2_FP8_DENSE=0`), plain `B=1` greedy decode (`256` output tokens, `max_model_len=4096`), and fresh engine subprocesses per arm:

| Arm | `xe2` / `cutlass` | `A1 / B1` | `A2 / B2` | Mean | Speedup |
|---|---:|---:|---:|---:|---:|
| **Arm A (PyTorch / Triton / oneDNN fallback)** | `False / False` | `31.15 tok/s` | `31.16 tok/s` | **`31.16 tok/s`** | `1.00×` |
| **Arm B (`_inkling2_xe2.so` + `_inkling2_cutlass_xe2.so`)** | `True / True` | `51.03 tok/s` | `50.92 tok/s` | **`50.98 tok/s`** | **`1.636×` (`+63.6%`)** |

In a separate paired ABBA (`bench/inkling2_dspark_fp8_abba_receipt.json`) enabling `DSpark K=7 + VLLM_INKLING2_FP8_DENSE=1` on top of the Xe2 kernels:
- **Arm A (Plain Xe2, `FP8_DENSE=0`):** `51.08 tok/s` mean (`A1=51.17`, `A2=50.98`)
- **Arm B (`DSpark K=7 + FP8_DENSE=1`):** **`87.63 tok/s`** mean (`B1=86.53`, `B2=88.74` → `1.716×` over plain Xe2, **`2.81×`** over the `31.16 tok/s` fallback baseline; **`116.5 tok/s`** on `code`).

Raw receipts: [`bench/inkling2_kernel_abba_receipt.json`](../bench/inkling2_kernel_abba_receipt.json) and [`bench/inkling2_dspark_fp8_abba_receipt.json`](../bench/inkling2_dspark_fp8_abba_receipt.json).

## Per-Token Byte Budget vs. 608 GB/s GDDR6 Roofline

Inkling-2-Mini runs 48 logical decoder layers (`0..5`, `6..17` looped 3x, `18..23`) on unmodified official weights:

| Component (48 logical layers, `B=1`) | Bytes Read / Token | Share of `B=1` | Notes |
|---|---:|---:|---|
| Dense BF16 attention `qkvr` | `1.90 GB` | `34.2%` | Unquantized BF16 in official checkpoint |
| Dense BF16 `lm_head` (`201K x 2304`) | `0.93 GB` | `16.7%` | Measured `601 GB/s` (99% of HBM peak) |
| Dense BF16 attention `wo_ud` | `0.68 GB` | `12.2%` | Unquantized BF16 |
| Loop controllers / norms / sconv | `0.11 GB` | `2.0%` | BF16 |
| Routed MoE NVFP4 (`8/128` active) | `1.58 GB` | `28.4%` | `E2M1` + `E4M3` (`gs=16`) |
| Routed MoE MXFP8 (`8/128` active) | `0.26 GB` | `4.7%` | `E4M3` + `UE8M0` (`gs=32`) |
| KV cache + short-conv state | `~0.10 GB` | `1.8%` | Short context |
| **Total (`B=1` raw)** | **~5.56 GB** | **100%** | **Roofline: `9.14 ms/tok` (`109.4 tok/s`)** |

**Why per-stream speed drops when batching (`51.0 -> 24.7 -> 11.8 tok/s`) while aggregate scales `26x` (`51 -> 1,323.5 tok/s`):**
At `B=1`, each MoE layer only reads `8/128` experts (`1.84 GB` total). At `B=16`, 16 independent tokens route to `~82/128` unique experts per layer (`~10x` more MoE weight bytes -> `~22 GB/step`), saturating ~85% of the B70's 608 GB/s memory bus (`~39 ms/step` -> `~25 tok/s/stream`). Beyond `B=32`, all 128 experts are already resident per step (`~26 GB/step` weights + growing KV), so each additional stream adds minimal extra weight traffic and aggregate throughput climbs almost linearly up to the KV capacity ceiling (`B=112`).

## Upstream PRs

Everything general-purpose from this work was submitted upstream:

- **vLLM:**
  - [vllm-project/vllm#70720](https://github.com/vllm-project/vllm/pull/70720) — Fix dual-GPU `VLLM_TARGET_DEVICE=xpu` platform resolution and Intel Triton driver selection
  - [vllm-project/vllm#70721](https://github.com/vllm-project/vllm/pull/70721) — Standalone Intel XPU support for Inkling-2 (`vllm/models/inkling2/xpu/`, DSpark `K=7`, vision, Xe2 `rel_attention`, graph-safe `sort_tokens_by_expert`, automatic CUTLASS NVFP4/MXFP8 dispatch)
- **vllm-xpu-kernels:**
  - [vllm-project/vllm-xpu-kernels#726](https://github.com/vllm-project/vllm-xpu-kernels/pull/726)–[#734](https://github.com/vllm-project/vllm-xpu-kernels/pull/734) — Xe2 SYCL kernel optimizations (`moe_gather`, `fused_rope_norm_store_kv_fp8`, `fused_silu_mul_block_quant`, `fused_qk_norm_rope`, `multimodal_rope`, etc.)
  - [vllm-project/vllm-xpu-kernels#735](https://github.com/vllm-project/vllm-xpu-kernels/pull/735) — General-purpose CUTLASS Xe2 DPAS `NVFP4 (E2M1 x E4M3, gs=16)` grouped GEMM + test suite
  - [vllm-project/vllm-xpu-kernels#742](https://github.com/vllm-project/vllm-xpu-kernels/pull/742) — Fix Xe2 `mxfp8` prepack scale layout
  - [vllm-project/vllm-xpu-kernels#743](https://github.com/vllm-project/vllm-xpu-kernels/pull/743) — Xe2 small-batch BF16 decode GEMM/GEMV
  - [vllm-project/vllm-xpu-kernels#744](https://github.com/vllm-project/vllm-xpu-kernels/pull/744) — Xe2 NVFP4/MXFP8 MoE decode GEMV (stacked on `#735`)
  - [vllm-project/vllm-xpu-kernels#745](https://github.com/vllm-project/vllm-xpu-kernels/pull/745) — Fused XPU short-conv1d decode kernel
- **Fork (Inkling2-specific decode kernels):**
  - [`riceharvest/vllm` (`xpu/inkling2-b70`)](https://github.com/riceharvest/vllm/tree/xpu/inkling2-b70)
  - [`riceharvest/vllm-xpu-kernels#10`](https://github.com/riceharvest/vllm-xpu-kernels/pull/10) (`superopt/inkling2-xe2-decode`)
