"""Read AISBench stable summaries. Accept one run or one matching a/b/c set."""
import json
from pathlib import Path
import statistics
import sys


def score(path):
    summary = json.loads(path.read_text(encoding="utf-8"))

    def metric(key):
        return float(str(summary[key]["stable"]).split()[0])

    n = metric("Total Requests")
    if (n <= 0 or metric("Failed Requests") or metric("Success Requests") != n
            or metric("Total Generated Tokens") != n * 1024):
        raise ValueError(f"Invalid stable window in {path}")
    return int(metric("Max Concurrency")), int(n), metric("Request Throughput"), metric("Output Token Throughput")


def main(dirs):
    if len(dirs) not in (1, 3):
        raise SystemExit("Provide one local run directory or three matching a/b/c directories")
    cases, profiles, qps, tps = set(), set(), [], []
    for arg in dirs:
        folder = Path(arg)
        case = folder.name.split(".")[0]
        cases.add(case)
        profiles.add((folder / "profile.txt").read_text())
        path, = (folder / "result/output").glob("*/performances/*/gsm8k.json")
        cc, count, q, t = score(path)
        if cc != {"e16": 112, "e128": 128}[case[:-1]]:
            raise SystemExit("Concurrency differs from case")
        print(case, "C", cc, "window", count, "QPS", q, "tok/s", t)
        qps.append(q)
        tps.append(t)
    if len(dirs) == 3:
        if len(profiles) != 1 or cases not in ({"e16a","e16b","e16c"}, {"e128a","e128b","e128c"}):
            raise SystemExit("Do not mix D profiles, input lengths or duplicate runs")
        print("Median QPS", statistics.median(qps), "tok/s", statistics.median(tps))


if __name__ == "__main__":
    main(sys.argv[1:])
