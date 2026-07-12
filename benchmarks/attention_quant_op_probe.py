#!/usr/bin/env python3
"""Probe Ascend attention quantization operator candidates.

This is an exploratory single-op benchmark. It does not exercise vLLM
scheduling; it answers whether a candidate torch_npu attention kernel shape is
supported and whether it is faster than the same-layout BF16 baseline.
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
import torch_npu  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--num-query-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--num-iters", type=int, default=3)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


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


def quant_per_head(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=-1) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def quant_per_token_bsnd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=(-1, -2)) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale[:, :, None, None]), -127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def quant_per_token_bnsd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=(-1, -3)) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale[:, None, :, None]), -127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def quant_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().max() / 127.0).clamp(min=1.0e-8).reshape(1)
    q = torch.clamp(torch.round(x.float() / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def run_case(name: str, fn: Callable[[], torch.Tensor], warmup_iters: int, num_iters: int) -> dict:
    try:
        for _ in range(warmup_iters):
            out = fn()
        sync_npu()
        times_ms = []
        for _ in range(num_iters):
            start = time.perf_counter()
            out = fn()
            sync_npu()
            times_ms.append((time.perf_counter() - start) * 1000)
        return {
            "name": name,
            "status": "ok",
            "latency_ms": summarize(times_ms),
            "raw_latency_ms": times_ms,
            "output_shape": list(out.shape),
            "output_dtype": str(out.dtype),
        }
    except Exception as exc:
        msg = str(exc).replace("\n", " ")
        if len(msg) > 1000:
            msg = msg[:1000] + "... <truncated>"
        return {"name": name, "status": "failed", "error": msg}


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    device = "npu"
    s = args.seq_len
    nq = args.num_query_heads
    nkv = args.num_kv_heads
    d = args.head_dim
    scale = d**-0.5

    q_bsnd = torch.randn((1, s, nq, d), dtype=torch.bfloat16, device=device).contiguous()
    k_bsnd = torch.randn((1, s, nkv, d), dtype=torch.bfloat16, device=device).contiguous()
    v_bsnd = torch.randn((1, s, nkv, d), dtype=torch.bfloat16, device=device).contiguous()
    q_bnsd = q_bsnd.transpose(1, 2).contiguous()
    k_bnsd = k_bsnd.transpose(1, 2).contiguous()
    v_bnsd = v_bsnd.transpose(1, 2).contiguous()
    mask = torch.triu(torch.ones((s, s), dtype=torch.uint8, device=device), diagonal=1).contiguous()
    actual = [s]

    q_bsnd_i8_head, q_bsnd_head_scale = quant_per_head(q_bsnd)
    q_bnsd_i8_head, q_bnsd_head_scale = quant_per_head(q_bnsd)
    k_bsnd_i8_tok, k_bsnd_tok_scale = quant_per_token_bsnd(k_bsnd)
    v_bsnd_i8_tok, v_bsnd_tok_scale = quant_per_token_bsnd(v_bsnd)
    k_bnsd_i8_tok, k_bnsd_tok_scale = quant_per_token_bnsd(k_bnsd)
    v_bnsd_i8_tok, v_bnsd_tok_scale = quant_per_token_bnsd(v_bnsd)
    q_bsnd_i8_tensor, q_bsnd_tensor_scale = quant_per_tensor(q_bsnd)
    k_bsnd_i8_tensor, k_bsnd_tensor_scale = quant_per_tensor(k_bsnd)
    v_bsnd_i8_tensor, v_bsnd_tensor_scale = quant_per_tensor(v_bsnd)
    softmax_quant_scale = torch.tensor([127.0], dtype=torch.float32, device=device)

    cases: list[tuple[str, Callable[[], torch.Tensor]]] = []

    cases.append(
        (
            "baseline_fia_v2_bsnd_bf16",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bsnd,
                k_bsnd,
                v_bsnd,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                softmax_scale=scale,
            )[0],
        )
    )
    cases.append(
        (
            "baseline_fia_v2_bnsd_bf16",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BNSD",
                sparse_mode=0,
                softmax_scale=scale,
            )[0],
        )
    )
    cases.append(
        (
            "non_tnd_v2_bsnd_q_i8_kv_bf16_query_only",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bsnd_i8_head,
                k_bsnd,
                v_bsnd,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                softmax_scale=scale,
                query_quant_mode=3,
                dequant_scale_query=q_bsnd_head_scale,
            )[0],
        )
    )
    cases.append(
        (
            "non_tnd_v2_bsnd_all_i8_per_token_kv",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bsnd_i8_head,
                k_bsnd_i8_tok,
                v_bsnd_i8_tok,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                softmax_scale=scale,
                query_quant_mode=3,
                key_quant_mode=1,
                value_quant_mode=1,
                dequant_scale_query=q_bsnd_head_scale,
                dequant_scale_key=k_bsnd_tok_scale,
                dequant_scale_value=v_bsnd_tok_scale,
            )[0],
        )
    )
    cases.append(
        (
            "non_tnd_v2_bnsd_all_i8_per_token_kv",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bnsd_i8_head,
                k_bnsd_i8_tok,
                v_bnsd_i8_tok,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BNSD",
                sparse_mode=0,
                softmax_scale=scale,
                query_quant_mode=3,
                key_quant_mode=1,
                value_quant_mode=1,
                dequant_scale_query=q_bnsd_head_scale,
                dequant_scale_key=k_bnsd_tok_scale,
                dequant_scale_value=v_bnsd_tok_scale,
            )[0],
        )
    )
    cases.append(
        (
            "non_tnd_fia_bsnd_all_i8_per_tensor",
            lambda: torch_npu.npu_fused_infer_attention_score(
                q_bsnd_i8_tensor,
                k_bsnd_i8_tensor,
                v_bsnd_i8_tensor,
                atten_mask=mask,
                actual_seq_lengths=actual,
                actual_seq_lengths_kv=actual,
                num_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                scale=scale,
                dequant_scale1=q_bsnd_tensor_scale * k_bsnd_tensor_scale,
                quant_scale1=softmax_quant_scale,
                dequant_scale2=v_bsnd_tensor_scale / softmax_quant_scale,
            )[0],
        )
    )
    cases.append(
        (
            "c8_v2_bsnd_q_bf16_kv_i8_per_token",
            lambda: torch_npu.npu_fused_infer_attention_score_v2(
                q_bsnd,
                k_bsnd_i8_tok,
                v_bsnd_i8_tok,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                softmax_scale=scale,
                key_quant_mode=1,
                value_quant_mode=1,
                dequant_scale_key=k_bsnd_tok_scale,
                dequant_scale_value=v_bsnd_tok_scale,
            )[0],
        )
    )
    cases.append(
        (
            "c8_fia_bsnd_q_bf16_kv_i8_per_token",
            lambda: torch_npu.npu_fused_infer_attention_score(
                q_bsnd,
                k_bsnd_i8_tok,
                v_bsnd_i8_tok,
                atten_mask=mask,
                actual_seq_lengths=actual,
                actual_seq_lengths_kv=actual,
                num_heads=nq,
                num_key_value_heads=nkv,
                input_layout="BSND",
                sparse_mode=0,
                scale=scale,
                key_antiquant_mode=1,
                value_antiquant_mode=1,
                key_antiquant_scale=k_bsnd_tok_scale,
                value_antiquant_scale=v_bsnd_tok_scale,
            )[0],
        )
    )

    results = [run_case(name, fn, args.warmup_iters, args.num_iters) for name, fn in cases]
    ok = {r["name"]: r["latency_ms"]["mean_ms"] for r in results if r["status"] == "ok"}
    baseline = ok.get("baseline_fia_v2_bsnd_bf16")
    for r in results:
        if r["status"] == "ok" and baseline:
            mean = r["latency_ms"]["mean_ms"]
            r["vs_baseline_bsnd_mean_pct"] = (mean - baseline) / baseline * 100

    payload = {
        "seq_len": s,
        "num_query_heads": nq,
        "num_kv_heads": nkv,
        "head_dim": d,
        "warmup_iters": args.warmup_iters,
        "num_iters": args.num_iters,
        "device_name": torch_npu.npu.get_device_name(0),
        "soc_version": torch_npu.npu.get_soc_version(),
        "results": results,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
