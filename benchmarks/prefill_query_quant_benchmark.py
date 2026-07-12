#!/usr/bin/env python3
"""Benchmark use_prefill_query_quantization with fixed prompt lengths."""

import argparse
import gc
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare vLLM-Ascend prefill latency with optional query quantization."
    )
    parser.add_argument("--model", default="/mnt/moark-models/Qwen3-0.6B")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--prompt-token-lengths", type=int, nargs="+", default=[32, 512, 2048])
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--num-iters", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--quantization", default=None)
    parser.add_argument(
        "--disable-chunked-prefill",
        action="store_true",
        help="Disable chunked prefill so dense PrefillNoCache can be benchmarked.",
    )
    parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="Disable prefix caching so repeated prompts remain PrefillNoCache.",
    )
    parser.add_argument("--enable-prefill-query-quantization", action="store_true")
    return parser.parse_args()


def run_git(args: list[str], cwd: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()
    except Exception:
        return "unknown"


def build_prompt(tokenizer: Any, target_tokens: int) -> tuple[str, int]:
    seed = (
        "You are benchmarking prefill attention latency on Ascend NPU. "
        "Summarize this repeated technical context in one concise sentence. "
    )
    text = seed
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    while len(token_ids) < target_tokens:
        text += seed
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    trimmed = token_ids[:target_tokens]
    return tokenizer.decode(trimmed), len(trimmed)


def sync_npu() -> None:
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


def summarize(times_ms: list[float]) -> dict[str, float]:
    sorted_times = sorted(times_ms)
    p95_idx = max(0, min(len(sorted_times) - 1, int(len(sorted_times) * 0.95) - 1))
    return {
        "mean_ms": statistics.fmean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": sorted_times[p95_idx],
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )

    attention_config = None
    if args.enable_prefill_query_quantization:
        attention_config = {"use_prefill_query_quantization": True}

    llm = LLM(
        model=args.model,
        trust_remote_code=args.trust_remote_code,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        block_size=args.block_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        quantization=args.quantization,
        enable_chunked_prefill=not args.disable_chunked_prefill,
        enable_prefix_caching=not args.disable_prefix_caching,
        attention_config=attention_config,
    )
    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        ignore_eos=True,
    )

    results = []
    for target_len in args.prompt_token_lengths:
        prompt, actual_len = build_prompt(tokenizer, target_len)
        for _ in range(args.warmup_iters):
            llm.generate([prompt], sampling_params, use_tqdm=False)
        sync_npu()

        times_ms = []
        sample_output = ""
        for _ in range(args.num_iters):
            start = time.perf_counter()
            outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
            sync_npu()
            elapsed_ms = (time.perf_counter() - start) * 1000
            times_ms.append(elapsed_ms)
            sample_output = outputs[0].outputs[0].text

        results.append(
            {
                "target_prompt_tokens": target_len,
                "actual_prompt_tokens": actual_len,
                "warmup_iters": args.warmup_iters,
                "num_iters": args.num_iters,
                "max_tokens": args.max_tokens,
                "latency_ms": summarize(times_ms),
                "raw_latency_ms": times_ms,
                "sample_output": sample_output,
            }
        )

    payload = {
        "mode": "enabled" if args.enable_prefill_query_quantization else "default",
        "attention_config": attention_config or {},
        "model": args.model,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "block_size": args.block_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "quantization": args.quantization,
        "enable_chunked_prefill": not args.disable_chunked_prefill,
        "enable_prefix_caching": not args.disable_prefix_caching,
        "temperature": args.temperature,
        "environment": {
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "cann": getattr(torch.version, "cann", None),
            "device_name": torch_npu.npu.get_device_name(0),
            "soc_version": torch_npu.npu.get_soc_version(),
            "vllm_ascend_commit": run_git(["rev-parse", "HEAD"], str(repo_root)),
            "vllm_commit": run_git(["rev-parse", "HEAD"], "/root/vllm"),
            "vllm_version_env": os.environ.get("VLLM_VERSION"),
        },
        "results": results,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

    del llm
    gc.collect()


if __name__ == "__main__":
    main()
