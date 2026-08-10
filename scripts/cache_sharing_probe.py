"""Does a shared L2 actually buy anything? Measure it across processes.

The chaos run showed `l2_hit_rate = 0.00` even with Redis healthy — and that is
not a bug. A single process's L1 already covers its own working set, so the
shared tier is only ever *written*. Its value shows up when a **second** process
needs what the first already computed.

That is not a hypothetical here. The capacity work established that this service
scales by processes (the bottleneck is the GIL), so N processes on one host means
N independently cold caches. This measures what that costs and what sharing
recovers.

Design: process A answers every question (populating whichever cache is
configured). Process B, freshly started and never having seen them, answers the
same questions. B's hit rate is the whole result.

    memory backend -> B starts cold      (expected hit rate ~0)
    redis  backend -> B inherits A's work (expected hit rate ~1)

Run:  make cache-sharing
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


def _boot(port: int, backend: str, redis_url: str, log_dir: Path,
          corpus: int) -> subprocess.Popen:
    env = {
        **os.environ,
        "SERVE_GENERATOR": "mock",
        "SERVE_MAX_CONCURRENCY": "2",
        "SERVE_CORPUS_QUERIES": str(corpus),
        "SERVE_CACHE_BACKEND": backend,
        "SERVE_REDIS_URL": redis_url,
        "SERVE_REQUEST_LOG": str(log_dir / f"requests_{port}.jsonl"),
    }
    log = log_dir / f"server_{backend}_{port}.log"
    with log.open("w") as fh:
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.serving.app:app",
             "--port", str(port), "--log-level", "warning"],
            env=env, stdout=fh, stderr=subprocess.STDOUT)


async def _ask_all(host: str, questions: list[str]) -> dict:
    hits = 0
    latencies = []
    async with httpx.AsyncClient(timeout=120) as c:
        for q in questions:
            t0 = time.perf_counter()
            r = await c.post(f"{host}/query", json={"question": q})
            latencies.append((time.perf_counter() - t0) * 1000)
            if r.status_code == 200 and r.json().get("cache_hit"):
                hits += 1
    latencies.sort()
    return {
        "n": len(questions),
        "cache_hits": hits,
        "hit_rate": round(hits / len(questions), 3) if questions else 0.0,
        "p50_ms": round(latencies[len(latencies) // 2], 1) if latencies else 0.0,
        "mean_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
    }


async def run_arm(backend: str, redis_url: str, corpus: int,
                  log_dir: Path) -> dict:
    """Process A populates; a freshly-started process B is then measured."""
    if backend == "redis":
        # Start from an empty shared cache so A genuinely populates it.
        try:
            import redis
            redis.Redis.from_url(redis_url).flushdb()
        except Exception:
            pass

    port_a, port_b = _free_port(), _free_port()
    a = _boot(port_a, backend, redis_url, log_dir, corpus)
    host_a = f"http://127.0.0.1:{port_a}"
    try:
        await _wait_ready(host_a, proc=a,
                          log_path=log_dir / f"server_{backend}_{port_a}.log")
        async with httpx.AsyncClient(timeout=30) as c:
            questions = (await c.get(f"{host_a}/questions")).json()["questions"]

        warm = await _ask_all(host_a, questions)          # A populates

        # B starts only now, so it cannot have observed any of A's traffic.
        b = _boot(port_b, backend, redis_url, log_dir, corpus)
        host_b = f"http://127.0.0.1:{port_b}"
        try:
            await _wait_ready(host_b, proc=b,
                              log_path=log_dir / f"server_{backend}_{port_b}.log")
            cold = await _ask_all(host_b, questions)      # B measured
            async with httpx.AsyncClient(timeout=10) as c:
                stats_b = (await c.get(f"{host_b}/stats")).json().get("caches", {})
        finally:
            b.terminate()
            b.wait(timeout=30)
    finally:
        a.terminate()
        a.wait(timeout=30)

    return {
        "backend": backend,
        "process_a_populating": warm,
        "process_b_second_process": cold,
        "process_b_cache_stats": stats_b,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--redis-url", default="redis://localhost:6379/14")
    ap.add_argument("--corpus", type=int, default=20)
    args = ap.parse_args()

    log_dir = Path(tempfile.mkdtemp(prefix="cachesharing-"))
    print(f"logs: {log_dir}", flush=True)

    arms = {}
    for backend in ("memory", "redis"):
        print(f"\n=== backend={backend} ===", flush=True)
        arms[backend] = await run_arm(backend, args.redis_url, args.corpus, log_dir)
        b = arms[backend]["process_b_second_process"]
        print(f"  process B: hit_rate={b['hit_rate']} "
              f"p50={b['p50_ms']}ms mean={b['mean_ms']}ms", flush=True)

    mem = arms["memory"]["process_b_second_process"]
    red = arms["redis"]["process_b_second_process"]
    verdict = {
        "question": "does a second process inherit the first's cache?",
        "memory_backend_hit_rate": mem["hit_rate"],
        "redis_backend_hit_rate": red["hit_rate"],
        "hit_rate_gain": round(red["hit_rate"] - mem["hit_rate"], 3),
        "latency_p50_ms": {"memory": mem["p50_ms"], "redis": red["p50_ms"]},
        "speedup_p50": round(mem["p50_ms"] / red["p50_ms"], 2) if red["p50_ms"] else None,
    }

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache_sharing.json").write_text(json.dumps({
        "experiment": "second-process cache hit rate, local vs shared",
        "run_meta": run_meta("cache sharing probe"),
        "corpus_questions": args.corpus,
        "arms": arms, "verdict": verdict,
    }, indent=2) + "\n")

    print("\nbackend | process-B hit rate | p50 ms")
    print(f" memory | {mem['hit_rate']:>18} | {mem['p50_ms']:>6}")
    print(f" redis  | {red['hit_rate']:>18} | {red['p50_ms']:>6}")
    print("\nwrote results/serving/cache_sharing.json")


if __name__ == "__main__":
    asyncio.run(main())
