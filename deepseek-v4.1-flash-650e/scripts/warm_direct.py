#!/usr/bin/env python3
"""Warm a role's eight direct vLLM pods with the fixed 128K prefix."""
from __future__ import annotations
import argparse, json, os, threading, urllib.request
from pathlib import Path

MODEL = os.environ.get('MODEL_NAME', 'dsv4_1')

def post(pod: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps({'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}],
                       'max_tokens': max_tokens, 'temperature': 0, 'stream': False}, ensure_ascii=False).encode()
    req = urllib.request.Request(f'http://{pod}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read().decode())

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=('p', 'd', 'both'), required=True)
    parser.add_argument('--prefix-file', default='/bench/b6_datasets/p128k_warm.json')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=1)
    args = parser.parse_args()
    prompt = json.loads(Path(args.prefix_file).read_text(encoding='utf-8'))['question']
    p_ip, d_ip = os.environ['P_IP'], os.environ['D_IP']
    roles = ('p', 'd') if args.role == 'both' else (args.role,)
    for role in roles:
        ip = p_ip if role == 'p' else d_ip
        pods = [f'{ip}:{port}' for port in range(7100, 7108)]
        for round_no in range(args.rounds):
            results: dict[str, object] = {}
            def worker(pod: str) -> None:
                try: results[pod] = post(pod, prompt, args.max_tokens)
                except Exception as exc: results[pod] = exc
            threads = [threading.Thread(target=worker, args=(pod,)) for pod in pods]
            for thread in threads: thread.start()
            for thread in threads: thread.join()
            errors = [(pod, result) for pod, result in results.items() if isinstance(result, Exception)]
            if errors: raise SystemExit(f'warmup failed role={role} round={round_no}: {errors}')
            usages = []
            for pod in pods:
                usage = results[pod].get('usage', {})
                usages.append((usage.get('prompt_tokens'), (usage.get('prompt_tokens_details') or {}).get('cached_tokens')))
            print(f'WARM_PASS role={role} round={round_no + 1}/{args.rounds} prompt_cached_sample={usages[:2]}', flush=True)

if __name__ == '__main__': main()
