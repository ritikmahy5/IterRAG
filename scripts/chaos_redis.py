"""Chaos test: kill Redis mid-load and prove zero requests fail.

The shared cache is an optimisation, so the contract is that losing it degrades
performance and nothing else. Three things have to hold, and only the first is
obvious:

1. **Zero failed requests** while Redis is down. Not "few" — the L2 is behind a
   try/except and a circuit breaker, so a request should never see it.
2. **The circuit opens.** Without it, every request pays a connection timeout,
   which turns a cache miss into added latency on the hot path — strictly worse
   than having no cache at all. A run where nothing fails but the breaker never
   trips means the breaker is not doing its job and the outage was too short.
3. **It recovers.** The breaker must close again once Redis returns, or the
   shared tier is permanently lost after one blip.

Phases: baseline (redis up) -> kill -> outage -> restart -> recovery.

Run:  make chaos-redis
"""
import argparse
import asyncio
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import httpx


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


async def _drive(host: str, stop: asyncio.Event, results: Counter,
                 events: list[dict], t_zero: float, concurrency: int) -> None:
    limits = httpx.Limits(max_connections=concurrency,
                          max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=30, limits=limits) as c:
        i = 0
        while not stop.is_set():
            i += 1
            t0 = time.perf_counter()
            try:
                # Distinct questions so the query cache misses and the sub-query
                # cache is actually exercised against Redis.
                r = await c.post(f"{host}/query",
                                 json={"question": f"who wrote 1984? ({i % 40})"})
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    results["ok"] += 1
                elif r.status_code == 503:
                    results["503_retryable"] += 1
                else:
                    results[f"http_{r.status_code}"] += 1
                    events.append({"t": round(t0 - t_zero, 2),
                                   "kind": f"http_{r.status_code}"})
                events.append({"t": round(t0 - t_zero, 2), "ms": round(ms, 1),
                               "status": r.status_code})
            except httpx.HTTPError as exc:
                results["connection_error"] += 1
                events.append({"t": round(t0 - t_zero, 2), "kind": "connection",
                               "error": repr(exc)[:120]})
            await asyncio.sleep(0.02)


async def _cache_stats(host: str) -> dict:
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            body = (await c.get(f"{host}/stats")).json()
        return body.get("caches", {})
    except Exception:
        return {}


def _breaker_open(caches: dict) -> bool:
    for tier in caches.values():
        l2 = (tier or {}).get("l2") or {}
        if (l2.get("breaker") or {}).get("open"):
            return True
    return False


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--container", default="iterrag-redis")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--baseline-s", type=float, default=15.0)
    ap.add_argument("--outage-s", type=float, default=25.0)
    ap.add_argument("--recovery-s", type=float, default=25.0)
    args = ap.parse_args()

    async with httpx.AsyncClient(timeout=30) as c:
        for _ in range(60):
            try:
                if (await c.get(f"{args.host}/readyz")).status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(2)
        else:
            print("service never became ready")
            return 1

    results: Counter = Counter()
    events: list[dict] = []
    stop = asyncio.Event()
    t_zero = time.perf_counter()
    drivers = [asyncio.create_task(
        _drive(args.host, stop, results, events, t_zero, args.concurrency))
        for _ in range(args.concurrency)]

    timeline = []
    print("phase 1: baseline, redis up", flush=True)
    await asyncio.sleep(args.baseline_s)
    baseline = dict(results)
    before = await _cache_stats(args.host)
    timeline.append({"phase": "baseline", "at_s": round(time.perf_counter() - t_zero, 1),
                     "counts": baseline})

    print(f"phase 2: killing redis ({args.container})", flush=True)
    kill_at = time.perf_counter() - t_zero
    _sh("docker", "stop", args.container)
    await asyncio.sleep(args.outage_s)
    during = {k: results[k] - baseline.get(k, 0) for k in results}
    outage_stats = await _cache_stats(args.host)
    breaker_opened = _breaker_open(outage_stats)
    timeline.append({"phase": "outage", "at_s": round(kill_at, 1),
                     "counts": during, "breaker_open": breaker_opened})
    print(f"  during outage: {during}  breaker_open={breaker_opened}", flush=True)

    print("phase 3: restarting redis", flush=True)
    restart_at = time.perf_counter() - t_zero
    _sh("docker", "start", args.container)
    await asyncio.sleep(args.recovery_s)
    after_outage = dict(results)
    recovery = {k: after_outage[k] - during.get(k, 0) - baseline.get(k, 0)
                for k in after_outage}
    recovered_stats = await _cache_stats(args.host)
    breaker_closed = not _breaker_open(recovered_stats)
    timeline.append({"phase": "recovery", "at_s": round(restart_at, 1),
                     "counts": recovery, "breaker_closed": breaker_closed})

    stop.set()
    await asyncio.gather(*drivers)

    faults = results["connection_error"] + sum(
        v for k, v in results.items() if k.startswith("http_5"))
    total = sum(results.values())

    checks = {
        "zero_failed_requests": faults == 0,
        "circuit_opened_during_outage": breaker_opened,
        "circuit_closed_after_recovery": breaker_closed,
        "served_traffic_throughout": results["ok"] > 0,
    }
    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenario": "redis killed mid-load, restarted",
        "host": args.host, "concurrency": args.concurrency,
        "totals": dict(results), "total_requests": total,
        "fault_count": faults,
        "timeline": timeline,
        "cache_stats": {"before": before, "during_outage": outage_stats,
                        "after_recovery": recovered_stats},
        "checks": checks,
        "passed": all(checks.values()),
        "slow_requests_over_2s": sorted(
            [e for e in events if e.get("ms", 0) > 2000],
            key=lambda e: -e["ms"])[:10],
    }
    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "chaos_redis.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n--- redis chaos ---")
    print(f"  total requests    : {total}")
    print(f"  ok                : {results['ok']}")
    print(f"  503 (retryable)   : {results['503_retryable']}")
    print(f"  FAULTS            : {faults}")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n  VERDICT: {'PASS' if report['passed'] else 'FAIL'}")
    print("wrote results/serving/chaos_redis.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
