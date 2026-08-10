"""Chaos scenarios: a hung generator, and a burst well past capacity.

Both ask the same question in different ways — when the service is pushed past
what it can do, does it *fail* or does it *degrade*? — and both are written to
report what actually happens rather than to confirm a hoped-for answer.

**Hung generator.** Inject latency far above `SERVE_TIMEOUT_S` and check three
things: the deadline fires, the client gets a status it can act on, and the
service still accepts new work afterwards. The third is the interesting one.
A timed-out request releases the semaphore but its worker thread keeps running
the uncancellable pipeline call, so capacity silently drops by one until it
finishes. With enough concurrent hangs the pool is fully occupied by orphans
while the semaphore believes it is free — this measures how much that costs.

**Burst.** The plan's original claim was that shedding keeps accepted-request p99
bounded. Admission control is deferred, so there is nothing to shed and that
claim cannot be tested. What *can* be tested is the honest remainder: does an
unshed service recover to baseline after a burst, and how long does it take?

Run:  make chaos
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.concurrency_sweep import _free_port, _wait_ready  # noqa: E402
from scripts.loadtest import run_meta  # noqa: E402


def _boot(port: int, log_dir: Path, extra: dict[str, str]) -> subprocess.Popen:
    env = {**os.environ, "SERVE_GENERATOR": "mock", "SERVE_CORPUS_QUERIES": "20",
           "SERVE_REQUEST_LOG": str(log_dir / f"req_{port}.jsonl"), **extra}
    log = log_dir / f"server_{port}.log"
    with log.open("w") as fh:
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.serving.app:app",
             "--port", str(port), "--log-level", "warning"],
            env=env, stdout=fh, stderr=subprocess.STDOUT)


async def _gauges(host: str) -> dict:
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            body = (await c.get(f"{host}/metrics")).text
    except Exception:
        return {}
    out = {}
    for line in body.splitlines():
        for name in ("iterrag_queue_depth", "iterrag_inflight_requests",
                     "iterrag_orphaned_workers"):
            if line.startswith(name + " "):
                out[name.replace("iterrag_", "")] = float(line.split()[-1])
    return out


async def scenario_hung_generator(log_dir: Path) -> dict:
    """Generator hangs for 30s against a 5s deadline."""
    port = _free_port()
    host = f"http://127.0.0.1:{port}"
    proc = _boot(port, log_dir, {
        "SERVE_MOCK_LATENCY_S": "30",     # far past the deadline
        "SERVE_TIMEOUT_S": "5",
        "SERVE_MAX_CONCURRENCY": "2",
        "SERVE_WARMUP": "0",              # warmup would itself hang for 30s
    })
    try:
        await _wait_ready(host, proc=proc, log_path=log_dir / f"server_{port}.log")

        async with httpx.AsyncClient(timeout=60) as c:
            # Occupy every worker slot with a hanging request.
            t0 = time.perf_counter()
            hung = await asyncio.gather(*(
                c.post(f"{host}/query", json={"question": f"hang {i}", "no_cache": True})
                for i in range(2)))
            deadline_s = time.perf_counter() - t0
            statuses = [r.status_code for r in hung]
            bodies = [r.json() for r in hung]
            retry_after = [r.headers.get("retry-after") for r in hung]

            after_timeout = await _gauges(host)

            # Does the service still accept work while the orphans run on?
            t1 = time.perf_counter()
            try:
                follow = await c.post(f"{host}/query",
                                      json={"question": "still alive?"}, timeout=45)
                follow_status, follow_ms = follow.status_code, (time.perf_counter() - t1) * 1000
                follow_err = None
            except Exception as exc:
                follow_status, follow_ms, follow_err = None, None, repr(exc)[:120]

            probes = {}
            for probe in ("livez", "readyz"):
                try:
                    probes[probe] = (await c.get(f"{host}/{probe}", timeout=5)).status_code
                except Exception as exc:
                    probes[probe] = repr(exc)[:60]

        return {
            "scenario": "hung generator (30s latency, 5s deadline)",
            "deadline_fired_after_s": round(deadline_s, 2),
            "statuses": statuses,
            "retry_after_headers": retry_after,
            "degraded_flags": [b.get("degraded") for b in bodies],
            "gauges_after_timeout": after_timeout,
            "followup_status": follow_status,
            "followup_ms": round(follow_ms, 1) if follow_ms else None,
            "followup_error": follow_err,
            "probes_during_hang": probes,
            "checks": {
                "deadline_fired_near_timeout": 4.0 <= deadline_s <= 12.0,
                "client_got_actionable_status": all(s == 503 for s in statuses),
                "retry_after_present": all(r is not None for r in retry_after),
                "orphans_tracked": after_timeout.get("orphaned_workers", 0) > 0,
                "liveness_unaffected": probes.get("livez") == 200,
                "service_not_deadlocked": follow_status in (200, 503),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


async def scenario_burst(log_dir: Path, burst_multiple: int) -> dict:
    """Baseline -> burst well past capacity -> measure recovery."""
    port = _free_port()
    host = f"http://127.0.0.1:{port}"
    proc = _boot(port, log_dir, {"SERVE_MAX_CONCURRENCY": "2", "SERVE_TIMEOUT_S": "60"})
    try:
        await _wait_ready(host, proc=proc, log_path=log_dir / f"server_{port}.log")

        async def measure(concurrency: int, n: int) -> dict:
            lat, faults = [], 0
            sem = asyncio.Semaphore(concurrency)
            limits = httpx.Limits(max_connections=concurrency,
                                  max_keepalive_connections=concurrency)

            async def one(c: httpx.AsyncClient, i: int) -> None:
                nonlocal faults
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        r = await c.post(f"{host}/query",
                                         json={"question": f"burst {i}", "no_cache": True})
                        lat.append((time.perf_counter() - t0) * 1000)
                        if r.status_code >= 500 and r.status_code != 503:
                            faults += 1
                    except httpx.HTTPError:
                        faults += 1

            async with httpx.AsyncClient(timeout=180, limits=limits) as c:
                t0 = time.perf_counter()
                await asyncio.gather(*(one(c, i) for i in range(n)))
                wall = time.perf_counter() - t0
            lat.sort()

            def p(q: float) -> float:
                return round(lat[min(int(q * len(lat)), len(lat) - 1)], 1) if lat else 0.0

            return {"concurrency": concurrency, "n": n, "wall_s": round(wall, 2),
                    "rps": round(n / wall, 2) if wall else 0.0,
                    "p50_ms": p(.5), "p99_ms": p(.99), "faults": faults}

        baseline = await measure(2, 12)
        burst = await measure(2 * burst_multiple, 12 * burst_multiple)

        # Recovery: repeat the baseline shape until it comes back within 25%.
        target = baseline["p50_ms"] * 1.25
        recovery_s, recovered = None, False
        t0 = time.perf_counter()
        for _ in range(12):
            probe = await measure(2, 6)
            if probe["p50_ms"] <= target:
                recovery_s, recovered = round(time.perf_counter() - t0, 1), True
                break
            await asyncio.sleep(2)
        post = await measure(2, 12)

        return {
            "scenario": f"burst at {burst_multiple}x baseline concurrency",
            "baseline": baseline, "burst": burst, "after": post,
            "recovery_seconds": recovery_s,
            "checks": {
                "no_faults_during_burst": burst["faults"] == 0,
                "recovered_to_baseline": recovered,
                "throughput_did_not_collapse": burst["rps"] >= baseline["rps"] * 0.5,
            },
            "note": (
                "The original plan asked whether shedding keeps accepted-request "
                "p99 bounded. Admission control is deferred, so there is nothing "
                "to shed and that claim is untested. What is tested here is the "
                "honest remainder: an unshed service under burst -- does it fail, "
                "and does it recover?"
            ),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burst-multiple", type=int, default=10)
    args = ap.parse_args()
    log_dir = Path(tempfile.mkdtemp(prefix="chaos-"))
    print(f"logs: {log_dir}\n", flush=True)

    results = {}
    print("scenario 1: hung generator", flush=True)
    results["hung_generator"] = await scenario_hung_generator(log_dir)
    for k, v in results["hung_generator"]["checks"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")

    print(f"\nscenario 2: burst at {args.burst_multiple}x", flush=True)
    results["burst"] = await scenario_burst(log_dir, args.burst_multiple)
    for k, v in results["burst"]["checks"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")

    all_checks = {f"{name}.{k}": v
                  for name, r in results.items()
                  for k, v in r["checks"].items()}
    passed = all(all_checks.values())

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "chaos.json").write_text(json.dumps({
        "run_meta": run_meta("serving chaos scenarios"),
        "scenarios": results, "checks": all_checks, "passed": passed,
    }, indent=2) + "\n")

    print(f"\nVERDICT: {'PASS' if passed else 'FAIL'}")
    if not passed:
        print("  failing:", [k for k, v in all_checks.items() if not v])
    print("wrote results/serving/chaos.json")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
