#!/usr/bin/env python3
"""Run one exact 128K/1K AISBench case and record auditable metrics."""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = Path("/bench")
MODEL_NAME = os.environ.get("MODEL_NAME", "dsv4_1")
MODEL_PATH = os.environ.get("MODEL_CONTAINER_PATH", "/home/weights/DeepSeek-V4.1-Flash-1214")
P_PODS = [f"{os.environ['P_IP']}:{p}" for p in range(7100, 7108)]
D_PODS = [f"{os.environ['D_IP']}:{p}" for p in range(7100, 7108)]
METRIC_KEYS = (
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:generation_tokens_total", "vllm:prompt_tokens_total",
    "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total", "vllm:external_prefix_cache_queries_total",
    "vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_drafts_total",
)


def fetch_metrics(pod: str) -> dict:
    try:
        with urllib.request.urlopen(f"http://{pod}/metrics", timeout=2) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    result = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in METRIC_KEYS:
            if line.startswith(key):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        result[key] = result.get(key, 0.0) + float(parts[1])
                    except ValueError:
                        pass
                break
    return result


def snapshot_pods(pods: list[str]) -> dict:
    aggregate = {}
    per_pod = []
    for pod in pods:
        metrics = fetch_metrics(pod)
        per_pod.append(metrics)
        for key, value in metrics.items():
            aggregate[key] = aggregate.get(key, 0.0) + value
    aggregate["_per_pod_running"] = [int(m.get("vllm:num_requests_running", 0)) for m in per_pod]
    aggregate["_ts"] = time.time()
    return aggregate


def delta(after: dict, before: dict, key: str) -> float:
    return float(after.get(key, 0.0)) - float(before.get(key, 0.0))


def metric_delta(after: dict, before: dict) -> dict:
    local_q = delta(after, before, "vllm:prefix_cache_queries_total")
    local_h = delta(after, before, "vllm:prefix_cache_hits_total")
    external_q = delta(after, before, "vllm:external_prefix_cache_queries_total")
    external_h = delta(after, before, "vllm:external_prefix_cache_hits_total")
    total_q = local_q + external_q
    total_h = local_h + external_h
    return {
        "prefix_cache_queries": total_q,
        "prefix_cache_hits": total_h,
        "prefix_cache_rate": total_h / total_q if total_q else 0.0,
        "local_prefix_cache_queries": local_q,
        "local_prefix_cache_hits": local_h,
        "external_prefix_cache_queries": external_q,
        "external_prefix_cache_hits": external_h,
        "prompt_tokens": delta(after, before, "vllm:prompt_tokens_total"),
        "generation_tokens": delta(after, before, "vllm:generation_tokens_total"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--role", choices=["p", "d"], required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--data-num", type=int, required=True)
    parser.add_argument("--repeat-rate", default="0.9")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--perf-mode", choices=["default_perf", "stable_stage"], required=True)
    parser.add_argument("--input-tolerance", type=int, default=2)
    args = parser.parse_args()

    work = Path("/results") / args.name
    work.mkdir(parents=True, exist_ok=True)
    for filename in ("aisbench_test.py", "default_api.py", "save_file.py", "cal_prefix_hit_rate.py", "data_picker.py", "generate_dataset.py"):
        source = BASE / filename
        if not source.is_file():
            raise SystemExit(f"Missing AISBench helper: {source}")
        shutil.copy2(source, work / filename)

    pods = P_PODS if args.role == "p" else D_PODS
    config = f'''DATASET_PATH = "{work}"
WORK_PATH = "/vllm-workspace/vllm-ascend/benchmark"
MODEL_NAME = "{MODEL_NAME}"
MODEL_PATH = "{MODEL_PATH}"
HOST_IP = "127.0.0.1"
HOST_PORT = "{args.port}"
API_KEY = ""
URL = ""
DEFAULT_PERFORMANCE_TEST = "{args.perf_mode}"
OUTPUT_DIR = "{work}/output"
POD_INFO = {json.dumps(pods)}
'''
    (work / "config.py").write_text(config, encoding="utf-8")

    before = snapshot_pods(pods)
    samples = []
    stop_event = threading.Event()

    def sampler() -> None:
        while not stop_event.is_set():
            samples.append(snapshot_pods(pods))
            stop_event.wait(1.0)

    sampling_thread = threading.Thread(target=sampler, daemon=True)
    sampling_thread.start()
    command = [
        sys.executable, str(work / "aisbench_test.py"),
        "--input_len", str(args.input_len), "--output_len", str(args.output_len),
        "--data_num", str(args.data_num), "--concurrency", str(args.concurrency),
        "--request_rate", "0", "--test_type", "stream", "--npu_num", "8",
        "--dataset_type", "prefix_cache", "--repeat_rate", str(args.repeat_rate),
        "--dp", "8", "--dataset", args.dataset,
    ]
    print("[run] " + " ".join(command), flush=True)
    started = time.time()
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    with (work / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=str(work), env=env, stdout=log, stderr=subprocess.STDOUT)
    finished = time.time()
    stop_event.set()
    sampling_thread.join(timeout=5)
    after = snapshot_pods(pods)

    (work / "samples.json").write_text(json.dumps({
        "started": started, "finished": finished, "return_code": process.returncode,
        "before": before, "after": after, "samples": samples,
    }, indent=2), encoding="utf-8")

    details_files = glob.glob(str(work / "output/*/performances/*/gsm8k_details.jsonl"))
    csv_files = glob.glob(str(work / "output/*/performances/*/gsm8k.json"))
    rows = []
    if len(details_files) == 1:
        with open(details_files[0], encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    outputs = [int(row.get("output_tokens", -1)) for row in rows]
    inputs = [int(row.get("input_tokens", -1)) for row in rows]
    successful = sum(bool(row.get("success", False)) for row in rows)
    unique_ids = len({row.get("id") for row in rows}) == len(rows)
    details = {
        "details_files": details_files, "summary_files": csv_files,
        "rows": len(rows), "successful": successful, "unique_ids": unique_ids,
        "input_min": min(inputs) if inputs else None, "input_max": max(inputs) if inputs else None,
        "output_min": min(outputs) if outputs else None, "output_max": max(outputs) if outputs else None,
    }
    metrics = metric_delta(after, before)
    (work / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metadata = {
        "role": args.role, "profile": os.environ.get("PROFILE", "green-128k1k"),
        "input_len": args.input_len, "output_len": args.output_len,
        "input_tolerance": args.input_tolerance, "concurrency": args.concurrency,
        "data_num": args.data_num, "repeat_rate": float(args.repeat_rate),
        "dataset": args.dataset, "perf_mode": args.perf_mode,
        "started": started, "finished": finished, "wall_seconds": finished - started,
        "return_code": process.returncode, "details": details,
        "cache": metrics, "service_image": os.environ.get("SERVICE_IMAGE", ""),
        "three_op_commit": os.environ.get("THREE_OP_COMMIT", ""),
    }
    (work / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"=== SUMMARY [{args.name}] rc={process.returncode} wall={finished-started:.2f}s ===", flush=True)
    print(f"Completion: {successful}/{len(rows)} (expected_out={args.output_len}, out=[{details['output_min']},{details['output_max']}], in=[{details['input_min']},{details['input_max']}])", flush=True)
    print(f"Cache: {metrics['prefix_cache_hits']:.0f}/{metrics['prefix_cache_queries']:.0f} ({metrics['prefix_cache_rate']*100:.3f}%)", flush=True)
    if len(csv_files) == 1:
        print("AISBench stable result:", Path(csv_files[0]).read_text(encoding="utf-8").strip(), flush=True)

    valid_inputs = bool(inputs) and min(inputs) >= args.input_len - args.input_tolerance and max(inputs) <= args.input_len + args.input_tolerance
    valid_outputs = bool(outputs) and min(outputs) == args.output_len and max(outputs) == args.output_len
    if (process.returncode != 0 or len(details_files) != 1 or len(csv_files) != 1
            or len(rows) != args.data_num or successful != args.data_num or not unique_ids
            or not valid_inputs or not valid_outputs):
        raise SystemExit("Invalid AISBench run. See run.log, run_metadata.json and metrics.json.")


if __name__ == "__main__":
    main()
