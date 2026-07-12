#!/usr/bin/env python3
"""Probe FIA/FIA v2 dense prefill quantization capability matrix.

This exploratory benchmark scans supported layout/dtype/scale combinations for
Ascend fused attention operators. It is intentionally single-op only: any
combination that is not at least 10% faster than the BF16 baseline should not be
connected to the vLLM path without deeper validation.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch_npu  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--num-query-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--num-iters", type=int, default=3)
    parser.add_argument("--candidate-threshold-pct", type=float, default=-10.0)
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


def err_summary(exc: Exception) -> str:
    msg = str(exc).replace("\n", " ")
    if len(msg) > 1200:
        msg = msg[:1200] + "... <truncated>"
    return msg


def quant_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax() / 127.0).clamp(min=1.0e-8).reshape(1)
    q = torch.clamp(torch.round(x.float() / scale), -127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quant_per_last_dim(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=-1) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quant_per_bsnd_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=(-1, -2)) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale[:, :, None, None]), -127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quant_per_bnsd_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().float().amax(dim=(-1, -3)) / 127.0).clamp(min=1.0e-8)
    q = torch.clamp(torch.round(x.float() / scale[:, None, :, None]), -127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def make_quant_map(layout: str, x: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    per_token = quant_per_bsnd_token if layout == "BSND" else quant_per_bnsd_token
    return {
        "tensor": quant_per_tensor(x),
        "last_dim": quant_per_last_dim(x),
        "token": per_token(x),
    }


def run_case(
    case: dict[str, Any],
    fn: Callable[[], torch.Tensor],
    warmup_iters: int,
    num_iters: int,
) -> dict[str, Any]:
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
            **case,
            "status": "ok",
            "latency_ms": summarize(times_ms),
            "raw_latency_ms": times_ms,
            "output_shape": list(out.shape),
            "output_dtype": str(out.dtype),
        }
    except Exception as exc:
        return {**case, "status": "failed", "error": err_summary(exc)}


def add_v2_baseline(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    cases.append(
        (
            {
                "name": f"v2_{layout}_bf16",
                "op": "fia_v2",
                "layout": layout,
                "dtype_combo": "q_bf16_k_bf16_v_bf16",
                "scale_kind": "none",
                "quant_modes": {},
            },
            lambda q=q, k=k, v=v, layout=layout: torch_npu.npu_fused_infer_attention_score_v2(
                q,
                k,
                v,
                atten_mask=mask,
                actual_seq_qlen=actual,
                actual_seq_kvlen=actual,
                num_query_heads=nq,
                num_key_value_heads=nkv,
                input_layout=layout,
                sparse_mode=0,
                softmax_scale=scale,
            )[0],
        )
    )


def add_fia_baseline(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    cases.append(
        (
            {
                "name": f"fia_{layout}_bf16",
                "op": "fia",
                "layout": layout,
                "dtype_combo": "q_bf16_k_bf16_v_bf16",
                "scale_kind": "none",
                "quant_modes": {},
            },
            lambda q=q, k=k, v=v, layout=layout: torch_npu.npu_fused_infer_attention_score(
                q,
                k,
                v,
                atten_mask=mask,
                actual_seq_lengths=actual,
                actual_seq_lengths_kv=actual,
                num_heads=nq,
                num_key_value_heads=nkv,
                input_layout=layout,
                sparse_mode=0,
                scale=scale,
            )[0],
        )
    )


def add_v2_query_only_cases(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    for scale_kind, (q_i8, q_scale) in q_i8_map.items():
        for q_mode in (1, 2, 3):
            cases.append(
                (
                    {
                        "name": f"v2_{layout}_q_i8_kv_bf16_qmode{q_mode}_{scale_kind}",
                        "op": "fia_v2",
                        "layout": layout,
                        "dtype_combo": "q_i8_k_bf16_v_bf16",
                        "scale_kind": scale_kind,
                        "quant_modes": {"query": q_mode},
                    },
                    lambda q_i8=q_i8, q_scale=q_scale, q_mode=q_mode, k=k, v=v, layout=layout: torch_npu.npu_fused_infer_attention_score_v2(
                        q_i8,
                        k,
                        v,
                        atten_mask=mask,
                        actual_seq_qlen=actual,
                        actual_seq_kvlen=actual,
                        num_query_heads=nq,
                        num_key_value_heads=nkv,
                        input_layout=layout,
                        sparse_mode=0,
                        softmax_scale=scale,
                        query_quant_mode=q_mode,
                        dequant_scale_query=q_scale,
                    )[0],
                )
            )


def add_v2_all_i8_cases(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    k_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    v_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    for scale_kind in ("tensor", "last_dim", "token"):
        q_i8, q_scale = q_i8_map[scale_kind]
        k_i8, k_scale = k_i8_map[scale_kind]
        v_i8, v_scale = v_i8_map[scale_kind]
        for q_mode, kv_mode in ((1, 1), (2, 2), (3, 1), (3, 3)):
            cases.append(
                (
                    {
                        "name": f"v2_{layout}_all_i8_qmode{q_mode}_kvmode{kv_mode}_{scale_kind}",
                        "op": "fia_v2",
                        "layout": layout,
                        "dtype_combo": "q_i8_k_i8_v_i8",
                        "scale_kind": scale_kind,
                        "quant_modes": {"query": q_mode, "key": kv_mode, "value": kv_mode},
                    },
                    lambda q_i8=q_i8, k_i8=k_i8, v_i8=v_i8, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, q_mode=q_mode, kv_mode=kv_mode, layout=layout: torch_npu.npu_fused_infer_attention_score_v2(
                        q_i8,
                        k_i8,
                        v_i8,
                        atten_mask=mask,
                        actual_seq_qlen=actual,
                        actual_seq_kvlen=actual,
                        num_query_heads=nq,
                        num_key_value_heads=nkv,
                        input_layout=layout,
                        sparse_mode=0,
                        softmax_scale=scale,
                        query_quant_mode=q_mode,
                        key_quant_mode=kv_mode,
                        value_quant_mode=kv_mode,
                        dequant_scale_query=q_scale,
                        dequant_scale_key=k_scale,
                        dequant_scale_value=v_scale,
                    )[0],
                )
            )


def add_v2_c8_cases(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q: torch.Tensor,
    k_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    v_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    for scale_kind in ("tensor", "last_dim", "token"):
        k_i8, k_scale = k_i8_map[scale_kind]
        v_i8, v_scale = v_i8_map[scale_kind]
        for kv_mode in (1, 2, 3):
            cases.append(
                (
                    {
                        "name": f"v2_{layout}_q_bf16_kv_i8_kvmode{kv_mode}_{scale_kind}",
                        "op": "fia_v2",
                        "layout": layout,
                        "dtype_combo": "q_bf16_k_i8_v_i8",
                        "scale_kind": scale_kind,
                        "quant_modes": {"key": kv_mode, "value": kv_mode},
                    },
                    lambda q=q, k_i8=k_i8, v_i8=v_i8, k_scale=k_scale, v_scale=v_scale, kv_mode=kv_mode, layout=layout: torch_npu.npu_fused_infer_attention_score_v2(
                        q,
                        k_i8,
                        v_i8,
                        atten_mask=mask,
                        actual_seq_qlen=actual,
                        actual_seq_kvlen=actual,
                        num_query_heads=nq,
                        num_key_value_heads=nkv,
                        input_layout=layout,
                        sparse_mode=0,
                        softmax_scale=scale,
                        key_quant_mode=kv_mode,
                        value_quant_mode=kv_mode,
                        dequant_scale_key=k_scale,
                        dequant_scale_value=v_scale,
                    )[0],
                )
            )


def add_fia_all_i8_cases(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    k_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    v_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
    softmax_quant_scale: torch.Tensor,
) -> None:
    for scale_kind in ("tensor", "last_dim", "token"):
        q_i8, q_scale = q_i8_map[scale_kind]
        k_i8, k_scale = k_i8_map[scale_kind]
        v_i8, v_scale = v_i8_map[scale_kind]
        cases.append(
            (
                {
                    "name": f"fia_{layout}_all_i8_{scale_kind}",
                    "op": "fia",
                    "layout": layout,
                    "dtype_combo": "q_i8_k_i8_v_i8",
                    "scale_kind": scale_kind,
                    "quant_modes": {"query": "dequant1", "softmax": "requant", "value": "dequant2"},
                },
                lambda q_i8=q_i8, k_i8=k_i8, v_i8=v_i8, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, layout=layout: torch_npu.npu_fused_infer_attention_score(
                    q_i8,
                    k_i8,
                    v_i8,
                    atten_mask=mask,
                    actual_seq_lengths=actual,
                    actual_seq_lengths_kv=actual,
                    num_heads=nq,
                    num_key_value_heads=nkv,
                    input_layout=layout,
                    sparse_mode=0,
                    scale=scale,
                    dequant_scale1=q_scale * k_scale,
                    quant_scale1=softmax_quant_scale,
                    dequant_scale2=v_scale / softmax_quant_scale,
                )[0],
            )
        )


def add_fia_c8_cases(
    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]],
    layout: str,
    q: torch.Tensor,
    k_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    v_i8_map: dict[str, tuple[torch.Tensor, torch.Tensor]],
    mask: torch.Tensor,
    actual: list[int],
    nq: int,
    nkv: int,
    scale: float,
) -> None:
    for scale_kind in ("tensor", "last_dim", "token"):
        k_i8, k_scale = k_i8_map[scale_kind]
        v_i8, v_scale = v_i8_map[scale_kind]
        for kv_mode in (0, 1):
            cases.append(
                (
                    {
                        "name": f"fia_{layout}_q_bf16_kv_i8_antimode{kv_mode}_{scale_kind}",
                        "op": "fia",
                        "layout": layout,
                        "dtype_combo": "q_bf16_k_i8_v_i8",
                        "scale_kind": scale_kind,
                        "quant_modes": {"key_antiquant": kv_mode, "value_antiquant": kv_mode},
                    },
                    lambda q=q, k_i8=k_i8, v_i8=v_i8, k_scale=k_scale, v_scale=v_scale, kv_mode=kv_mode, layout=layout: torch_npu.npu_fused_infer_attention_score(
                        q,
                        k_i8,
                        v_i8,
                        atten_mask=mask,
                        actual_seq_lengths=actual,
                        actual_seq_lengths_kv=actual,
                        num_heads=nq,
                        num_key_value_heads=nkv,
                        input_layout=layout,
                        sparse_mode=0,
                        scale=scale,
                        key_antiquant_mode=kv_mode,
                        value_antiquant_mode=kv_mode,
                        key_antiquant_scale=k_scale,
                        value_antiquant_scale=v_scale,
                    )[0],
                )
            )


def build_cases(
    seq_len: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> list[tuple[dict[str, Any], Callable[[], torch.Tensor]]]:
    nq = num_query_heads
    nkv = num_kv_heads
    d = head_dim
    scale = d**-0.5
    device = "npu"
    q_bsnd = torch.randn((1, seq_len, nq, d), dtype=torch.bfloat16, device=device).contiguous()
    k_bsnd = torch.randn((1, seq_len, nkv, d), dtype=torch.bfloat16, device=device).contiguous()
    v_bsnd = torch.randn((1, seq_len, nkv, d), dtype=torch.bfloat16, device=device).contiguous()
    q_bnsd = q_bsnd.transpose(1, 2).contiguous()
    k_bnsd = k_bsnd.transpose(1, 2).contiguous()
    v_bnsd = v_bsnd.transpose(1, 2).contiguous()
    mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.uint8, device=device), diagonal=1).contiguous()
    actual = [seq_len]
    softmax_quant_scale = torch.tensor([127.0], dtype=torch.float32, device=device)

    cases: list[tuple[dict[str, Any], Callable[[], torch.Tensor]]] = []
    for layout, q, k, v in (
        ("BSND", q_bsnd, k_bsnd, v_bsnd),
        ("BNSD", q_bnsd, k_bnsd, v_bnsd),
    ):
        q_i8_map = make_quant_map(layout, q)
        k_i8_map = make_quant_map(layout, k)
        v_i8_map = make_quant_map(layout, v)
        add_v2_baseline(cases, layout, q, k, v, mask, actual, nq, nkv, scale)
        add_fia_baseline(cases, layout, q, k, v, mask, actual, nq, nkv, scale)
        add_v2_query_only_cases(cases, layout, q_i8_map, k, v, mask, actual, nq, nkv, scale)
        add_v2_all_i8_cases(cases, layout, q_i8_map, k_i8_map, v_i8_map, mask, actual, nq, nkv, scale)
        add_v2_c8_cases(cases, layout, q, k_i8_map, v_i8_map, mask, actual, nq, nkv, scale)
        add_fia_all_i8_cases(
            cases, layout, q_i8_map, k_i8_map, v_i8_map, mask, actual, nq, nkv, scale, softmax_quant_scale
        )
        add_fia_c8_cases(cases, layout, q, k_i8_map, v_i8_map, mask, actual, nq, nkv, scale)
    return cases


def annotate_results(results: list[dict[str, Any]], threshold_pct: float) -> None:
    baselines = [
        result["latency_ms"]["mean_ms"]
        for result in results
        if result["status"] == "ok" and result["dtype_combo"] == "q_bf16_k_bf16_v_bf16"
    ]
    if not baselines:
        return
    best_baseline = min(baselines)
    for result in results:
        if result["status"] != "ok":
            continue
        mean = result["latency_ms"]["mean_ms"]
        median = result["latency_ms"]["median_ms"]
        result["vs_best_bf16_mean_pct"] = (mean - best_baseline) / best_baseline * 100.0
        result["is_candidate"] = result["vs_best_bf16_mean_pct"] <= threshold_pct
        result["sort_key"] = [result["vs_best_bf16_mean_pct"], median]


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    seq_results = []
    for seq_len in args.seq_lens:
        cases = build_cases(seq_len, args.num_query_heads, args.num_kv_heads, args.head_dim)
        results = [
            run_case(case, fn, args.warmup_iters, args.num_iters)
            for case, fn in cases
        ]
        annotate_results(results, args.candidate_threshold_pct)
        ok_results = [result for result in results if result["status"] == "ok"]
        candidates = [
            result for result in ok_results
            if result.get("is_candidate") and result["dtype_combo"] != "q_bf16_k_bf16_v_bf16"
        ]
        seq_results.append(
            {
                "seq_len": seq_len,
                "num_cases": len(results),
                "num_ok": len(ok_results),
                "num_failed": len(results) - len(ok_results),
                "num_candidates": len(candidates),
                "top_ok": sorted(ok_results, key=lambda r: r["latency_ms"]["mean_ms"])[:10],
                "candidates": sorted(candidates, key=lambda r: r["vs_best_bf16_mean_pct"]),
                "results": results,
            }
        )

    payload = {
        "seq_lens": args.seq_lens,
        "num_query_heads": args.num_query_heads,
        "num_kv_heads": args.num_kv_heads,
        "head_dim": args.head_dim,
        "warmup_iters": args.warmup_iters,
        "num_iters": args.num_iters,
        "candidate_threshold_pct": args.candidate_threshold_pct,
        "device_name": torch_npu.npu.get_device_name(0),
        "soc_version": torch_npu.npu.get_soc_version(),
        "seq_results": seq_results,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
