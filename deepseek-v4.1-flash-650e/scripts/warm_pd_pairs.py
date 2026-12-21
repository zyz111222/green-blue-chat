"""在空闲的 8P×8D 服务上预热 Mooncake 通路。应在 EPLB 业务预热及计分前运行。
使用与 load_balance_proxy_server_example 相同的 P 返回 KV 参数再转发 D 的协议。
每轮每个实例只接收一个请求，逐个核验 D 的外部缓存命中增量。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", required=True, help="P 机器的 IPv4 或主机名")
    parser.add_argument("--d", required=True, help="D 机器的 IPv4 或主机名")
    parser.add_argument("--model", default="dsv4_1")
    parser.add_argument("--first-port", type=int, default=7100)
    args = parser.parse_args()

    def url(host, rank):
        return f"http://{host}:{args.first_port + rank}"

    def hits(rank):
        with urllib.request.urlopen(url(args.d, rank) + "/metrics", timeout=10) as resp:
            lines = resp.read().decode().splitlines()
        return int(sum(float(line.split()[-1]) for line in lines
                       if line.startswith("vllm:external_prefix_cache_hits_total{")))

    def call(host, rank, data, uid):
        req = urllib.request.Request(
            url(host, rank) + "/v1/chat/completions",
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-Request-Id": uid},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            reply = json.load(resp)
        if reply["usage"]["completion_tokens"] != 1:
            raise RuntimeError(f"{host} rank {rank} unexpected output length")
        return reply

    def warm(pair):
        p, d = pair
        uid = str(uuid.uuid4())
        msg = uid + " Read this warmup text." * 200
        data = dict(model=args.model, messages=[dict(role="user", content=msg)],
                    stream=False, max_tokens=1, temperature=0)
        before = hits(d)
        start = time.monotonic()
        params = dict(do_remote_decode=True, do_remote_prefill=False,
                      remote_engine_id=None, remote_block_ids=None,
                      remote_host=None, remote_port=None)
        result = call(args.p, p, dict(data, kv_transfer_params=params), uid)
        kv = result.get("kv_transfer_params")
        if not kv:
            raise RuntimeError(f"P{p} did not supply KV transfer parameters")
        call(args.d, d, dict(data, kv_transfer_params=kv), uid)
        for _ in range(20):
            delta = hits(d) - before
            if delta > 0:
                return p, d, delta, time.monotonic() - start
            time.sleep(0.1)
        raise RuntimeError(f"P{p} -> D{d} external hit counter did not increase")

    start = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        for offset in range(8):
            pairs = [(p, (p + offset) % 8) for p in range(8)]
            for p, d, delta, elapsed in pool.map(warm, pairs):
                print(f"P{p} -> D{d} external_hits={delta} wall={elapsed:.3f}s", flush=True)
    print(f"Verified 64/64 pairs in {time.monotonic() - start:.2f}s")


if __name__ == "__main__":
    main()
