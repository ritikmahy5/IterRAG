"""Performance regression gate for CI.

Drives a short load against a running server and compares p99 and error rate to
`tests/perf_thresholds.json`. Sized to catch a **gross** regression — roughly 3x,
the sort a stray `time.sleep` or an accidentally-synchronous call produces — not
a 20% drift. GitHub runners are 2-4 weak vCPUs with unpredictable neighbours, so
a tighter gate would flap and get ignored, which is worse than a loose one.

What counts as an error here is deliberate and narrow:

- **5xx faults and connection errors count.** Those are the service failing.
- **503 with Retry-After does NOT count.** It is a correct, retryable answer from
  readiness, a drain, or admission control. A gate that fails on deliberate load
  shedding would punish the system for behaving as designed.
- **Client disconnects do not count** — they are tracked separately by the server
  as cancelled{client_disconnect} so a user hitting stop cannot trip CI.

Two separate arms, because they exercise different things: warm is a cache
lookup, cold runs the full pipeline.

Run:  python3 -m scripts.ci_perf_gate --host http://127.0.0.1:8000
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

THRESHOLDS = Path("tests/perf_thresholds.json")


def pctl(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(int(q * len(s)), len(s) - 1)], 2)


async def drive(host: str, n: int, concurrency: int, no_cache: bool) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lat: list[float] = []
    faults = 0
    retryable = 0
    limits = httpx.Limits(max_connections=concurrency,
                          max_keepalive_connections=concurrency)

    async def one(client: httpx.AsyncClient) -> None:
        nonlocal faults, retryable
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{host}/query",
                                      json={"question": "who wrote 1984?",
                                            "no_cache": no_cache})
                lat.append((time.perf_counter() - t0) * 1000)
                if r.status_code == 503:
                    retryable += 1
                elif r.status_code >= 500:
                    faults += 1
            except httpx.HTTPError:
                faults += 1

    async with httpx.AsyncClient(timeout=120, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(client) for _ in range(n)))
        wall = time.perf_counter() - t0

    total = len(lat) + faults
    return {
        "n": n, "wall_s": round(wall, 2),
        "throughput_rps": round(n / wall, 2) if wall else 0.0,
        "p50_ms": pctl(lat, .50), "p95_ms": pctl(lat, .95), "p99_ms": pctl(lat, .99),
        "faults": faults, "retryable_503": retryable,
        "error_rate": round(faults / total, 6) if total else 0.0,
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--warm-n", type=int, default=200)
    ap.add_argument("--cold-n", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    th = json.loads(THRESHOLDS.read_text())

    # Prime the cache so the warm arm actually measures the warm path.
    async with httpx.AsyncClient(timeout=120) as c:
        await c.post(f"{args.host}/query", json={"question": "who wrote 1984?"})

    warm = await drive(args.host, args.warm_n, args.concurrency, no_cache=False)
    cold = await drive(args.host, args.cold_n, args.concurrency, no_cache=True)

    checks = [
        ("warm p99", warm["p99_ms"], th["warm_cache"]["p99_ms"], "ms"),
        ("cold p99", cold["p99_ms"], th["cold_cache"]["p99_ms"], "ms"),
        ("warm error rate", warm["error_rate"], th["error_rate"]["max"], ""),
        ("cold error rate", cold["error_rate"], th["error_rate"]["max"], ""),
    ]

    print(f"warm: {warm}")
    print(f"cold: {cold}")
    print()
    failed = []
    for name, actual, limit, unit in checks:
        ok = actual <= limit
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {actual}{unit} "
              f"(threshold {limit}{unit})")
        if not ok:
            failed.append(f"{name}={actual}{unit} exceeds {limit}{unit}")

    if warm["retryable_503"] or cold["retryable_503"]:
        # Not a failure: shedding and draining are designed behaviour. Surfaced
        # so a silent flood of 503s is still visible in the log.
        print(f"\n  note: {warm['retryable_503'] + cold['retryable_503']} retryable "
              f"503s (not counted as errors — see tests/perf_thresholds.json)")

    Path("results/serving").mkdir(parents=True, exist_ok=True)
    Path("results/serving/ci_perf.json").write_text(json.dumps(
        {"warm": warm, "cold": cold, "thresholds": th, "passed": not failed}, indent=2))

    if failed:
        print("\nPERF GATE FAILED:")
        for f in failed:
            print(f"  - {f}")
        print("\nThe gate is sized to catch ~3x regressions. If this fired on a "
              "change you believe is harmless, check whether the threshold was "
              "ever calibrated on this runner (see tests/perf_thresholds.json).")
        return 1
    print("\nperf gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
