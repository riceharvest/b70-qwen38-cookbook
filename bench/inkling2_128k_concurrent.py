#!/usr/bin/env python3
"""Concurrent streams scaling benchmark for Inkling-2-Mini on Intel Arc Pro B70.

Runs with 128K max context and vision enabled (official unmodified checkpoint),
unique chat-templated prompts per stream (prefix caching disabled), and tracks
exact peak simultaneous running requests from the vLLM scheduler.

Usage:
    CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=xpu VLLM_ENABLE_V1_MULTIPROCESSING=0 \
        MODEL=~/models/Inkling-2-Mini python bench/inkling2_128k_concurrent.py
"""

import json
import os
import time
import torch
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig

MODEL = os.path.expanduser(os.environ.get("MODEL", "~/models/Inkling-2-Mini"))
OUT_JSON = os.environ.get("OUT_JSON", "inkling2_128k_concurrent.json")

TOPICS = [
    "an async token-bucket rate limiter in Python with type annotations",
    "paged KV cache management in LLM serving engines",
    "a thread-safe LRU cache in Rust using a hash map and doubly linked list",
    "matrix tiling for a 24 MB L2 cache on an Intel Xe2 GPU",
    "sliding-window attention vs full global attention for long-context code",
    "a lock-free single-producer single-consumer ring buffer in C++20",
    "speculative decoding rejection sampling and distribution preservation",
    "a PostgreSQL partitioning and indexing strategy for telemetry ingestion",
]


def make_unique_prompts(tok, n: int) -> list[str]:
    out = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        content = (
            f"Request ID {i+1:03d} (variant {i*17+3}): Write a concise, detailed "
            f"technical explanation and clean code example for {topic}."
        )
        out.append(
            tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return out


def main() -> None:
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=131072,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.96,
        max_num_seqs=160,
        enable_prefix_caching=False,
        enforce_eager=False,
        compilation_config=CompilationConfig(
            mode=0,
            cudagraph_mode="FULL",
            cudagraph_capture_sizes=[1, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160],
        ),
        disable_log_stats=False,
    )
    tok = llm.get_tokenizer()
    all_prompts = make_unique_prompts(tok, 160)
    avg_prompt_len = sum(len(tok.encode(p)) for p in all_prompts[:16]) / 16

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    llm.generate(all_prompts[:1], sp_warm, use_tqdm=False)
    llm.generate(all_prompts[:128], sp_warm, use_tqdm=False)

    sched = llm.llm_engine.engine_core.engine_core.scheduler
    orig_schedule = sched.schedule
    peak_running = 0
    peak_waiting = 0

    def wrapped_schedule(*args, **kwargs):
        nonlocal peak_running, peak_waiting
        out = orig_schedule(*args, **kwargs)
        peak_running = max(peak_running, len(sched.running))
        peak_waiting = max(peak_waiting, len(sched.waiting))
        return out

    sched.schedule = wrapped_schedule

    results = {
        "model": MODEL,
        "max_model_len": 131072,
        "max_num_batched_tokens": 2048,
        "vision_enabled": True,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.96,
        "avg_prompt_len": round(avg_prompt_len, 1),
        "decode_max_tokens": 256,
        "batches": {},
    }

    sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    for b in [1, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144]:
        peak_running = 0
        peak_waiting = 0
        batch = all_prompts[:b]
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(batch, sp, use_tqdm=False)
        torch.xpu.synchronize()
        dt = time.perf_counter() - t0
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        in_toks = sum(len(o.prompt_token_ids) for o in outs)
        agg_tps = gen_toks / dt
        per_stream = agg_tps / b
        results["batches"][str(b)] = {
            "gen_tokens": gen_toks,
            "prompt_tokens": in_toks,
            "wall_s": round(dt, 3),
            "agg_gen_tok_s": round(agg_tps, 2),
            "per_stream_tok_s": round(per_stream, 2),
            "total_tok_s": round((in_toks + gen_toks) / dt, 2),
            "peak_running": peak_running,
            "peak_waiting": peak_waiting,
        }
        print(
            f"B={b:3d} | agg_gen={agg_tps:7.2f} tok/s | per_stream={per_stream:6.2f} tok/s "
            f"| total={(in_toks + gen_toks)/dt:7.2f} tok/s | peak_run={peak_running:3d} | wall={dt:.2f}s",
            flush=True,
        )

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
