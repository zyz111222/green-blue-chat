#!/usr/bin/env python3
"""Strict scorer for the exact green 128K/1K/90% cache gate."""
import argparse
import json
import statistics
from pathlib import Path


def stable(summary: dict, key: str) -> float:
    value = summary.get(key)
    if isinstance(value, dict):
        value = value.get("stable", value.get("value"))
    if value is None:
        raise ValueError(f"missing metric {key}")
    return float(str(value).split()[0])


def score(folder: Path, args: argparse.Namespace) -> dict:
    metadata_path = folder / "result" / "run_metadata.json"
    metrics_path = folder / "result" / "metrics.json"
    result_files = list((folder / "result/output").glob("*/performances/*/gsm8k.json"))
    if not metadata_path.is_file() or not metrics_path.is_file() or len(result_files) != 1:
        raise ValueError(f"incomplete run artifacts in {folder}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metadata.get("role") != args.role:
        raise ValueError(f"role mismatch in {folder}")
    if metadata.get("input_len") != args.expected_input or metadata.get("output_len") != args.expected_output:
        raise ValueError(f"input/output target mismatch in {folder}")
    details = metadata.get("details", {})
    if metadata.get("return_code") != 0 or details.get("rows") != metadata.get("data_num"):
        raise ValueError(f"request count or return code invalid in {folder}")
    if details.get("successful") != details.get("rows") or not details.get("unique_ids"):
        raise ValueError(f"failed or duplicate requests in {folder}")
    if details.get("input_min") is None or details.get("input_min") < args.expected_input - args.input_tolerance or details.get("input_max") > args.expected_input + args.input_tolerance:
        raise ValueError(f"input length outside tolerance in {folder}")
    if details.get("output_min") != args.expected_output or details.get("output_max") != args.expected_output:
        raise ValueError(f"output length mismatch in {folder}")

    summary = json.loads(result_files[0].read_text(encoding="utf-8"))
    failed = stable(summary, "Failed Requests")
    successful = stable(summary, "Success Requests")
    total = stable(summary, "Total Requests")
    generated = stable(summary, "Total Generated Tokens")
    qps = stable(summary, "Request Throughput")
    if failed != 0 or successful != total or total != details.get("rows") or generated != total * args.expected_output:
        raise ValueError(f"stable window invalid in {folder}")
    cache_rate = float(metrics.get("prefix_cache_rate", 0.0))
    if cache_rate < args.min_cache:
        raise ValueError(f"cache {cache_rate:.5f} below {args.min_cache:.5f} in {folder}")
    if qps <= args.min_qps:
        raise ValueError(f"QPS {qps:.5f} does not exceed {args.min_qps:.5f} in {folder}")
    return {"folder": str(folder), "qps": qps, "cache_rate": cache_rate, "requests": total, "generated_tokens": generated}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--role", choices=["p", "d"], required=True)
    parser.add_argument("--expected-input", type=int, default=131072)
    parser.add_argument("--expected-output", type=int, default=1024)
    parser.add_argument("--input-tolerance", type=int, default=2)
    parser.add_argument("--min-qps", type=float, required=True)
    parser.add_argument("--min-cache", type=float, default=0.895)
    args = parser.parse_args()
    if len(args.folders) not in (1, 3):
        raise SystemExit("Provide one run directory or three independent a/b/c run directories")
    results = []
    for item in args.folders:
        result = score(Path(item), args)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if len(results) == 3:
        median_qps = statistics.median(r["qps"] for r in results)
        median_cache = statistics.median(r["cache_rate"] for r in results)
        if median_qps <= args.min_qps or median_cache < args.min_cache:
            raise SystemExit("three-round median gate failed")
        print(json.dumps({"gate": "PASS", "role": args.role, "rounds": 3, "median_qps": median_qps, "median_cache_rate": median_cache}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
