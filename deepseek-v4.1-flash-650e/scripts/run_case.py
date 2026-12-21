#!/usr/bin/env python3
"""AISBench runner with warmup, AISBench, and Prometheus sampling."""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

BASE = Path("/bench")
MODEL_PATH = "/home/weights/DeepSeek-V4.1-Flash-1214"
MODEL_NAME = "dsv4_1"
P_PODS = [f"{os.environ['P_IP']}:{p}" for p in range(7100, 7108)]
D_PODS = [f"{os.environ['D_IP']}:{p}" for p in range(7100, 7108)]

def fetch_metrics(pod: str) -> dict:
    try:
        with urllib.request.urlopen(f"http://{pod}/metrics", timeout=2) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in (
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:generation_tokens_total",
            "vllm:prompt_tokens_total",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
            "vllm:external_prefix_cache_hits_total",
            "vllm:external_prefix_cache_queries_total",
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_drafts_total",
        ):
            if line.startswith(key):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[1])
                    except ValueError:
                        pass
    return out

def snapshot_pods(pods: list[str]) -> dict:
    agg = {}
    per_pod = []
    for pod in pods:
        m = fetch_metrics(pod)
        per_pod.append(m)
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v
    agg["_per_pod_running"] = [int(m.get("vllm:num_requests_running", 0)) for m in per_pod]
    agg["_ts"] = time.time()
    return agg

def warmup_pods(pods: list[str], prompt_text: str, rounds: int = 2):
    print(f"[warmup] Sending prompt (chars={len(prompt_text)}) to {len(pods)} pods x {rounds} rounds...", flush=True)
    body = json.dumps({
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }).encode("utf-8")
    for r in range(rounds):
        errs = 0
        def send_one(pod):
            req = urllib.request.Request(
                f"http://{pod}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        # Send concurrently across 8 pods so DP ranks don't stall on dummy steps
        results = {}
        threads = []
        def worker(p):
            try:
                results[p] = send_one(p)
            except Exception as e:
                results[p] = {"error": str(e)}
        for pod in pods:
            t = threading.Thread(target=worker, args=(pod,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        usages = []
        for pod in pods:
            res = results.get(pod, {})
            if "error" in res:
                errs += 1
                print(f"  [warmup r{r}] {pod} ERROR: {res['error']}", flush=True)
            else:
                u = res.get("usage", {})
                pt = u.get("prompt_tokens")
                ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                usages.append((pt, ct))
        print(f"  [warmup r{r}] errs={errs} sample_usage(prompt,cached)={usages[:4]}", flush=True)
        if errs:
            raise RuntimeError(f"Warmup failed with {errs} errors")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--role", choices=["p", "d", "e2e"], required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--input-len", type=int, required=True)
    p.add_argument("--output-len", type=int, required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--data-num", type=int, required=True)
    p.add_argument("--repeat-rate", default="0")
    p.add_argument("--dataset", required=True)
    p.add_argument("--perf-mode", choices=["default_perf", "stable_stage"], required=True)
    args = p.parse_args()

    work = Path("/results") / args.name
    work.mkdir(parents=True)

    for fname in ("aisbench_test.py", "default_api.py", "save_file.py", "cal_prefix_hit_rate.py", "data_picker.py", "generate_dataset.py"):
        shutil.copy2(BASE / fname, work / fname)

    pods = P_PODS if args.role == "p" else D_PODS
    npu_num = 16 if args.role == "e2e" else 8

    (work / "config.py").write_text(f'''DATASET_PATH = "{work}"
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
''', encoding="utf-8")

    # Snapshot before
    before_p = snapshot_pods(P_PODS) if args.role in ("p", "e2e") else {}
    before_d = snapshot_pods(D_PODS) if args.role in ("d", "e2e") else {}
    samples = []
    stop_ev = threading.Event()
    sample_pods = D_PODS if args.role in ("d", "e2e") else P_PODS

    def sampler():
        while not stop_ev.is_set():
            samples.append(snapshot_pods(sample_pods))
            stop_ev.wait(1.0)

    t_samp = threading.Thread(target=sampler, daemon=True)
    t_samp.start()

    cmd = [
        sys.executable, str(work / "aisbench_test.py"),
        "--input_len", str(args.input_len),
        "--output_len", str(args.output_len),
        "--data_num", str(args.data_num),
        "--concurrency", str(args.concurrency),
        "--request_rate", "0",
        "--test_type", "stream",
        "--npu_num", str(npu_num),
        "--dataset_type", "prefix_cache",
        "--repeat_rate", str(args.repeat_rate),
        "--dp", "8",
        "--dataset", args.dataset,
    ]
    print(f"[run] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    proc = subprocess.run(cmd, cwd=str(work), env=env, stdout=open(work / "run.log", "w"), stderr=subprocess.STDOUT)
    t1 = time.time()
    stop_ev.set()
    t_samp.join(timeout=5)

    after_p = snapshot_pods(P_PODS) if args.role in ("p", "e2e") else {}
    after_d = snapshot_pods(D_PODS) if args.role in ("d", "e2e") else {}

    (work / "samples.json").write_text(json.dumps({
        "t0": t0, "t1": t1, "rc": proc.returncode,
        "before_p": before_p, "after_p": after_p,
        "before_d": before_d, "after_d": after_d,
        "samples": samples,
    }), encoding="utf-8")

    # Parse completion details
    details_files = glob.glob(str(work / "output/*/performances/*/gsm8k_details.jsonl"))
    ok_n, tot_n, min_out, max_out, min_in, max_in = 0, 0, -1, -1, -1, -1
    rows = []
    if details_files:
        rows = [json.loads(l) for l in open(details_files[0])]
        tot_n = len(rows)
        ok_n = sum(1 for r in rows if r.get("success", False) and r.get("output_tokens") == args.output_len)
        outs = [r.get("output_tokens", -1) for r in rows]
        ins = [r.get("input_tokens", -1) for r in rows]
        if outs:
            min_out, max_out, min_in, max_in = min(outs), max(outs), min(ins), max(ins)

    # Auxiliary server estimate. Use the AISBench stable_stage CSV for scoring.
    srv_steady_tps = 0.0
    srv_peak_run = max((int(s.get("vllm:num_requests_running", 0)) for s in samples), default=0)
    if args.role in ("d", "e2e") and len(samples) >= 10:
        active = [s for s in samples if s.get("vllm:num_requests_running", 0) >= max(1, 0.7 * srv_peak_run)]
        if len(active) >= 4:
            lo = len(active) // 5
            hi = len(active) - max(1, len(active) // 5)
            if hi > lo:
                dt = active[hi]["_ts"] - active[lo]["_ts"]
                dtok = active[hi].get("vllm:generation_tokens_total", 0) - active[lo].get("vllm:generation_tokens_total", 0)
                if dt > 0:
                    srv_steady_tps = dtok / dt

    print(f"=== SUMMARY [{args.name}] rc={proc.returncode} wall={t1-t0:.2f}s ===", flush=True)
    print(f"Completion: {ok_n}/{tot_n} (expected_out={args.output_len}, out=[{min_out},{max_out}], in=[{min_in},{max_in}])", flush=True)
    if (work / "aisbench_result.csv").exists():
        print("AISBench CSV:", flush=True)
        print((work / "aisbench_result.csv").read_text(encoding="utf-8").strip(), flush=True)
    csvs = glob.glob(str(work / "output/*/performances/*/gsm8k.csv"))
    if csvs:
        print("AISBench gsm8k.csv:", flush=True)
        print(Path(csvs[0]).read_text(encoding="utf-8").strip(), flush=True)
    if before_p and after_p:
        dp_q = after_p.get("vllm:prefix_cache_queries_total", 0) - before_p.get("vllm:prefix_cache_queries_total", 0)
        dp_h = after_p.get("vllm:prefix_cache_hits_total", 0) - before_p.get("vllm:prefix_cache_hits_total", 0)
        dp_p = after_p.get("vllm:prompt_tokens_total", 0) - before_p.get("vllm:prompt_tokens_total", 0)
        print(f"P metrics: prompt_tok={dp_p:.0f}, prefix_hit={dp_h:.0f}/{dp_q:.0f} ({100*dp_h/dp_q if dp_q else 0:.2f}%)", flush=True)
    if before_d and after_d:
        dd_g = after_d.get("vllm:generation_tokens_total", 0) - before_d.get("vllm:generation_tokens_total", 0)
        dd_q = after_d.get("vllm:prefix_cache_queries_total", 0) - before_d.get("vllm:prefix_cache_queries_total", 0)
        dd_h = after_d.get("vllm:prefix_cache_hits_total", 0) - before_d.get("vllm:prefix_cache_hits_total", 0)
        dd_eh = after_d.get("vllm:external_prefix_cache_hits_total", 0) - before_d.get("vllm:external_prefix_cache_hits_total", 0)
        dd_acc = after_d.get("vllm:spec_decode_num_accepted_tokens_total", 0) - before_d.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        dd_dr = after_d.get("vllm:spec_decode_num_drafts_total", 0) - before_d.get("vllm:spec_decode_num_drafts_total", 0)
        mean_acc = 1.0 + (dd_acc / dd_dr) if dd_dr else 0.0
        print(f"D metrics: gen_tok={dd_g:.0f}, prefix_hit={dd_h:.0f}/{dd_q:.0f} ({100*dd_h/dd_q if dd_q else 0:.2f}%), ext_hit={dd_eh:.0f}, mean_accept_len={mean_acc:.2f}, peak_run={srv_peak_run}, srv_steady_out_tps={srv_steady_tps:.1f}", flush=True)

    if (proc.returncode or len(details_files) != 1 or len(csvs) != 1
            or len({r["id"] for r in rows}) != tot_n
            or ok_n != tot_n or tot_n != args.data_num):
        raise SystemExit("Invalid AISBench run. Inspect run.log and completion details.")

if __name__ == "__main__":
    main()
