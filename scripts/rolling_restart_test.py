"""Does a rolling restart under load produce zero client-visible 5xx?

This is the test that makes the Phase 1 lifecycle work visible. Three mechanisms
have to cooperate, and each of them was written against a specific measurement:

- **preStop sleep (10s).** Kubernetes removes the endpoint and sends SIGTERM
  concurrently, with no ordering guarantee, and uvicorn closes its listening
  socket ~11ms after SIGTERM. Without the sleep, kube-proxy is still routing to a
  socket that is already refusing connections. The readiness flip cannot win that
  race and is not what protects this path.
- **uvicorn --timeout-graceful-shutdown.** Uvicorn holds in-flight requests open
  *before* running lifespan shutdown, so a wait loop in application code cannot
  bound the drain. This flag is what does.
- **CancelledError -> 503.** When the graceful deadline does expire, uvicorn
  cancels outstanding tasks. `asyncio.CancelledError` derives from
  `BaseException`, so a catch-all `except Exception` never sees it and the client
  receives a bare 500 — a 5xx on every restart that overruns its grace period.

Failure taxonomy matters here. A **503 with Retry-After** is a correct, retryable
answer and is counted separately from a 5xx *fault*: the deployment promise is
"no request fails without a retryable answer", not "no request is ever refused".
Connection errors are counted separately again, because those are the ones
preStop exists to eliminate.

Run:  make rolling-restart
"""
import argparse
import asyncio
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import httpx


async def _driver(host: str, stop: asyncio.Event, results: Counter,
                  latencies: list[float], failures: list[dict],
                  no_cache: bool, samples: list[dict], t_zero: float) -> None:
    """Drive steady load until told to stop, classifying every outcome."""
    limits = httpx.Limits(max_connections=8, max_keepalive_connections=8)
    async with httpx.AsyncClient(timeout=30, limits=limits) as c:
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                r = await c.post(f"{host}/query",
                                 json={"question": "who wrote 1984?",
                                       "no_cache": no_cache})
                ms = (time.perf_counter() - t0) * 1000
                latencies.append(ms)
                samples.append({"t": round(t0 - t_zero, 2), "ms": round(ms, 1),
                                "status": r.status_code})
                if r.status_code == 200:
                    results["ok"] += 1
                elif r.status_code == 503:
                    # Retryable by design: draining, not ready, or shed.
                    results["503_retryable"] += 1
                elif 500 <= r.status_code < 600:
                    results["5xx_fault"] += 1
                    failures.append({"kind": "http", "status": r.status_code,
                                     "body": r.text[:200]})
                else:
                    results[f"{r.status_code}"] += 1
            except httpx.HTTPError as exc:
                # Connection refused / reset: what preStop exists to prevent.
                results["connection_error"] += 1
                failures.append({"kind": "connection", "error": repr(exc)[:200]})
            await asyncio.sleep(0.05)


def _sh(*cmd: str, check: bool = True) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
    return out.stdout.strip()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--deployment", default="iterrag-serve")
    ap.add_argument("--concurrency", type=int, default=8)
    # Cache hits complete in ~6ms, so the window in which a request is
    # in flight when its pod gets SIGTERM is ~6ms wide — a pass then says
    # more about luck than about draining. no_cache forces the full pipeline
    # (~250ms), widening that window ~40x so the drain is actually exercised.
    ap.add_argument("--no-cache", action="store_true", default=False)
    ap.add_argument("--settle-s", type=float, default=10.0)
    ap.add_argument("--timeout-s", type=int, default=900)
    args = ap.parse_args()

    print(f"warming up against {args.host} ...", flush=True)
    async with httpx.AsyncClient(timeout=30) as c:
        for _ in range(60):
            try:
                if (await c.get(f"{args.host}/readyz")).status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(2)
        else:
            raise SystemExit("service never became ready")

    stop = asyncio.Event()
    t_zero = time.perf_counter()
    samples: list[dict] = []
    results: Counter = Counter()
    latencies: list[float] = []
    failures: list[dict] = []
    drivers = [asyncio.create_task(
        _driver(args.host, stop, results, latencies, failures, args.no_cache,
                samples, t_zero))
        for _ in range(args.concurrency)]

    await asyncio.sleep(args.settle_s)
    baseline = dict(results)
    print(f"baseline before restart: {baseline}", flush=True)

    print("triggering rolling restart ...", flush=True)
    restart_at = time.perf_counter() - t_zero
    t0 = time.perf_counter()
    _sh("kubectl", "rollout", "restart", f"deployment/{args.deployment}")
    _sh("kubectl", "rollout", "status", f"deployment/{args.deployment}",
        f"--timeout={args.timeout_s}s")
    restart_s = time.perf_counter() - t0
    print(f"rollout complete in {restart_s:.1f}s", flush=True)

    await asyncio.sleep(args.settle_s)
    stop.set()
    await asyncio.gather(*drivers)

    during = {k: results[k] - baseline.get(k, 0) for k in results}
    total = sum(results.values())
    faults = results["5xx_fault"] + results["connection_error"]
    lat = sorted(latencies)

    def pct(q: float) -> float:
        return round(lat[min(int(q * len(lat)), len(lat) - 1)], 1) if lat else 0.0

    report = {
        "host": args.host,
        "deployment": args.deployment,
        "client_concurrency": args.concurrency,
        "no_cache": args.no_cache,
        "rollout_seconds": round(restart_s, 1),
        "totals": dict(results),
        "during_and_after_restart": during,
        "total_requests": total,
        "fault_count": faults,
        "fault_rate": round(faults / total, 6) if total else 0.0,
        "retryable_503_count": results["503_retryable"],
        "latency_ms": {"p50": pct(0.50), "p95": pct(0.95), "p99": pct(0.99),
                       "max": round(lat[-1], 1) if lat else 0.0},
        "slow_requests_over_5s": sorted(
            [x for x in samples if x["ms"] > 5000], key=lambda x: -x["ms"])[:20],
        "count_over_5s": sum(1 for x in samples if x["ms"] > 5000),
        "restart_triggered_at_s": round(restart_at, 2),
        "raw_samples": samples,
        "failures_sample": failures[:20],
        "passed": faults == 0,
    }

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rolling_restart.json").write_text(json.dumps(report, indent=2))

    print("\n--- rolling restart under load ---")
    print(f"  total requests      : {total}")
    print(f"  ok                  : {results['ok']}")
    print(f"  503 (retryable)     : {results['503_retryable']}")
    print(f"  5xx FAULTS          : {results['5xx_fault']}")
    print(f"  connection errors   : {results['connection_error']}")
    print(f"  latency p50/p95/p99 : {pct(.5)}/{pct(.95)}/{pct(.99)} ms  "
          f"max={round(lat[-1],1) if lat else 0} ms")
    slow = sorted([x for x in samples if x["ms"] > 5000], key=lambda x: -x["ms"])
    print(f"  requests over 5s    : {len(slow)}")
    for x in slow[:5]:
        print(f"      t=+{x['t']}s took {x['ms']}ms (status {x['status']}), "
              f"restart at t=+{restart_at:.1f}s")
    print(f"  VERDICT             : {'PASS' if faults == 0 else 'FAIL'}")
    if failures:
        print("  first failures:")
        for f in failures[:5]:
            print(f"    {f}")
    print("\nwrote results/serving/rolling_restart.json")
    raise SystemExit(0 if faults == 0 else 1)


if __name__ == "__main__":
    asyncio.run(main())
