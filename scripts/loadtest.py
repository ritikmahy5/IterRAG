"""Async load test for the IterRAG serving API.

Fires requests at increasing concurrency against a running server, for cold cache
(compute every request) and warm cache (repeat a small set → hits). Reports, per
concurrency level: throughput (req/s), client-side latency p50/p95/p99 (wall time,
includes queueing), and server-side total-latency p50/p95/p99 (from `latency_ms`).
The client−server gap is the queueing delay under load.

Run a server first (any generator; `SERVE_GENERATOR=mock` isolates serving overhead):
    SERVE_GENERATOR=mock uvicorn src.serving.app:app --port 8000
    python3 scripts/loadtest.py --host http://127.0.0.1:8000 --n 200

Saves raw JSON to results/serving/ and a plot.
"""
import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx


def run_meta(note: str) -> dict:
    """Everything needed to decide whether this artifact is comparable to another.

    The commit SHA is the point: it turns the staleness check from a discipline
    someone has to remember into a property of the file. An unrecorded
    SERVE_MAX_CONCURRENCY once made two runs look 2.7x apart and cost a wrong
    conclusion about run-to-run variance.
    """
    def _sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=5).stdout.strip() or None
        except Exception:
            return None

    versions = {}
    for mod in ("torch", "faiss", "transformers"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None

    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": _sh("git", "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_sh("git", "status", "--porcelain")),
        "note": note,
        "env": {k: os.environ.get(k) for k in (
            "SERVE_MAX_CONCURRENCY", "SERVE_GENERATOR", "SERVE_LOG_LEVEL",
            "SERVE_TIMEOUT_S", "SERVE_THREADS_PER_WORKER", "OMP_NUM_THREADS",
        )},
        "host": {
            "platform": platform.platform(),
            "cpu": _sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "logical_cpus": os.cpu_count(),
        },
        "python": sys.version.split()[0],
        "versions": versions,
    }


def pctl(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(int(q * len(s)), len(s) - 1)], 2)


async def _one(client, url, question, no_cache):
    t0 = time.perf_counter()
    r = await client.post(url, json={"question": question, "no_cache": no_cache})
    client_ms = (time.perf_counter() - t0) * 1000
    body = r.json()
    return client_ms, body.get("latency_ms", {}).get("total", 0.0), body.get("cache_hit", False)


async def run_level(host, questions, concurrency, n, no_cache):
    url = f"{host}/query"
    sem = asyncio.Semaphore(concurrency)
    client_ms, server_ms, hits = [], [], 0

    async def task(i):
        nonlocal hits
        async with sem:
            c, s, h = await _one(client, url, questions[i % len(questions)], no_cache)
            client_ms.append(c); server_ms.append(s); hits += int(h)

    # Pin the pool to the concurrency level and keep connections alive. Without
    # this httpx opens far more sockets than are ever in flight, and a warm run
    # of ~20k requests exhausts ephemeral ports against 127.0.0.1 —
    # "httpx.ConnectError: All connection attempts failed", which looks like a
    # server failure and is not one.
    limits = httpx.Limits(max_connections=concurrency,
                          max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=120, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(task(i) for i in range(n)))
        wall = time.perf_counter() - t0

    return {
        "concurrency": concurrency, "n": n, "wall_s": round(wall, 2),
        "throughput_rps": round(n / wall, 2), "cache_hits": hits,
        "client_ms": {"p50": pctl(client_ms, .5), "p95": pctl(client_ms, .95), "p99": pctl(client_ms, .99)},
        "server_ms": {"p50": pctl(server_ms, .5), "p95": pctl(server_ms, .95), "p99": pctl(server_ms, .99)},
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--levels", default="1,4,16,64")
    ap.add_argument("--tag", default="mock")
    # Server-side config is not discoverable from the client, and an unrecorded
    # SERVE_MAX_CONCURRENCY once made two runs look 2.7x apart for no reason
    # (see results/serving/concurrency_sweep.json). Record it explicitly.
    ap.add_argument("--note", default="",
                    help="free-text label recorded in the artifact's run_meta")
    # Warm-only runs matter because the warm path at high C completes n=200 in
    # ~80ms — far too short a window to measure anything. Separating the modes
    # allows a large n on the warm path without paying cold-path wall time.
    ap.add_argument("--mode", default="both", choices=["both", "cold", "warm"])
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]

    async with httpx.AsyncClient(timeout=30) as c:
        questions = (await c.get(f"{args.host}/questions")).json()["questions"]
    assert questions, "server returned no questions"
    print(f"loaded {len(questions)} questions from {args.host}")

    results = {"cold": [], "warm": []}
    modes = [("cold", True), ("warm", False)]
    if args.mode != "both":
        modes = [m for m in modes if m[0] == args.mode]
    for mode, no_cache in modes:
        if mode == "warm":  # prime the cache once so the warm run is all hits
            async with httpx.AsyncClient(timeout=120) as c:
                await asyncio.gather(*(c.post(f"{args.host}/query", json={"question": q}) for q in questions))
        for lvl in levels:
            res = await run_level(args.host, questions, lvl, args.n, no_cache)
            results[mode].append(res)
            print(f"[{mode}] C={lvl:>3}  {res['throughput_rps']:>7.1f} rps  "
                  f"client p50/p95/p99={res['client_ms']['p50']}/{res['client_ms']['p95']}/{res['client_ms']['p99']} ms  "
                  f"server p99={res['server_ms']['p99']} ms  hits={res['cache_hits']}/{args.n}")

    out_dir = Path("results/serving"); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"loadtest_{args.tag}.json").write_text(json.dumps(
        {"host": args.host, "n": args.n, "levels": levels, "mode": args.mode,
         "run_meta": run_meta(args.note), "results": results}, indent=2))
    _plot(results, out_dir / f"loadtest_{args.tag}.png", args.tag)
    print(f"wrote results/serving/loadtest_{args.tag}.json + .png")


def _plot(results, path, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for mode, color in (("cold", "#2f6db5"), ("warm", "#7AAE5C")):
        rows = results[mode]
        if not rows:                      # --mode cold/warm leaves one empty
            continue
        x = [r["concurrency"] for r in rows]
        ax1.plot(x, [r["throughput_rps"] for r in rows], "o-", color=color, label=mode)
        ax2.plot(x, [r["client_ms"]["p99"] for r in rows], "o-", color=color, label=f"{mode} p99")
        ax2.plot(x, [r["client_ms"]["p50"] for r in rows], "o--", color=color, alpha=0.6, label=f"{mode} p50")
    ax1.set_xlabel("concurrency"); ax1.set_ylabel("throughput (req/s)"); ax1.set_title(f"Throughput ({tag})")
    ax2.set_xlabel("concurrency"); ax2.set_ylabel("client latency (ms)"); ax2.set_title(f"Latency ({tag})")
    for a in (ax1, ax2):
        a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    asyncio.run(main())
