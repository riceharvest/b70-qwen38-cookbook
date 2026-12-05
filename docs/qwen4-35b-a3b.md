# Qwen4-35B-A3B-MXFP4-AutoRound on one Intel Arc Pro B70

Official **`intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound`** checkpoint (`46.5 GB` total: MXFP4 `Linear` + `RoutedExperts`, MXFP8 `ngram_embedding.shard_0..127`, BF16 hyperconnections/ignored layers) running on a single **Intel Arc Pro B70 (32 GB)** using [`riceharvest/vllm` branch `feat/qwen4-exp-xpu`](https://github.com/riceharvest/vllm/tree/feat/qwen4-exp-xpu) (commit `b58515f96f`).

## Results (`1× Intel Arc Pro B70`, `concurrency=1`, 128 output tokens, greedy)

| Mode | Speed (`tok/s`) | VRAM Used / KV Cache | Greedy Parity (32 tok) | Notes |
|---|---|---|---|---|
| **Plain (XPU Graph, `enforce_eager=False`)** | **55.19 – 55.32** | `22.02 GiB` / `3.5 GiB` | Baseline | `1.83×` vs TensorFold `TP1` `ultra` (`30.15 tok/s`) |
| **MTP (`num_speculative_tokens=2`, `FULL_DECODE_ONLY`)** | **70.86 – 75.65** (mean `73.44`) | `23.86 GiB` / `1.8 GiB` | **32/32 identical token IDs** | `1.31×–1.35×` vs TensorFold `TP4` `ultra` MTP (`55.9 tok/s`) |
| Eager (`enforce_eager=True`) | — | `21.39 GiB` weights / `4.38 GiB` KV (`46,501` tokens) | **32/32 identical token IDs** | Smoke-boot verified |

- **Host RAM:** `engram_config={"cpu_offload": True}` routes the MXFP8 PLE table (`~21.1 GiB`) through `Qwen4ExpPLEHostMemoryEmbedding` in ordinary host RAM and stages only active batch rows to XPU, avoiding a `64 GiB` `pin_memory` allocation.
- **Comparison note:** On `1× B70`, this beats TensorFold's `TP1` (`30.15 tok/s`) and `TP4` `ultra` (`32.3` plain / `55.9 tok/s` MTP) numbers. Multi-card TensorFold `TP2` FP8 + `DFlash2` (`64.9 tok/s` plain / `192.6 tok/s` DFlash2) remains faster due to `2×` card bandwidth and multi-token block diffusion drafting.

## What `feat/qwen4-exp-xpu` adds

- `vllm/models/qwen4_exp/xpu/`: XPU port of `qwen4_exp` (`model.py`, `mtp.py`, `qsa.py`, `ops/qsa.py`, `ple_layer.py`, `host_staged_embedding.py`, `hyperconnection.py`) with ROCm/AITER/Octave dependencies stripped and Triton QSA + `_is_gpu()` (`is_cuda or is_xpu`) + `ops.top_k_per_row_decode` enabled.
- `Qwen4ExpPLEMxfp8EmbeddingMethod` (`float8_e4m3fn` + `uint8` E8M0 `gs=32`) with CPU-staged decoding for non-UVA hosts.
- `qwen4_moe` / `qwen4_moe_text` config, registry, `engram`, and `speculative` (`Qwen4ExpMTP`) mappings, plus `CompressedTensorsConfig.ignore` layer-index remapping for MTP.
- `hasattr(..., "prepack_weights")` guard in `xpu_moe.py` for `vllm_xpu_kernels 0.1.17` compatibility.

## Reproduce

Environment: `torch 2.15.0+xpu`, `triton 3.9.0+xpu`, `vllm-xpu-kernels 0.1.17`, `transformers 5.24.1`.

```bash
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu PYTHONPATH=/path/to/vllm-qwen4-xpu \
python -c '
import time
from vllm import LLM, SamplingParams

llm = LLM(
    model="intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound",
    dtype="bfloat16",
    trust_remote_code=True,
    max_model_len=2048,
    max_num_batched_tokens=512,
    max_num_seqs=2,
    gpu_memory_utilization=0.88,
    enforce_eager=False,
    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    language_model_only=True,
    engram_config={"cpu_offload": True},
    speculative_config={"method": "mtp", "num_speculative_tokens": 2},
)
sp = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
_ = llm.generate(["Explain how a CPU cache works in detail."], sp, use_tqdm=False)
for i in range(3):
    t1 = time.perf_counter()
    res = llm.generate([f"Write a detailed technical essay on distributed systems topic {i}."], sp, use_tqdm=False)
    dt = time.perf_counter() - t1
    n = len(res[0].outputs[0].token_ids)
    print(f"RUN {i}: {n} tokens in {dt:.3f}s -> {n/dt:.2f} tok/s")
'
```
