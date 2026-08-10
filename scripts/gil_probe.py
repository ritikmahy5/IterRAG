"""Is the serving bottleneck cores, or the GIL?

`results/SERVING.md` explains the throughput collapse under load as **intra-op
core saturation** — torch fanning one inference across all cores, so concurrent
requests contend for them. Two measurements say that mechanism is wrong:

- CPU utilisation never exceeds ~444% of the 1200% this 12-core box can deliver,
  at any worker cap. A core-contention story requires the cores to be busy.
- Throughput *falls* as the worker cap rises (X propto W^-0.59) while CPU stays
  roughly flat. Cores are not the constraint.

That signature — more threads, less throughput, low and flat CPU — is the GIL.
The pipeline is Python-heavy and only its C extensions release it, so adding
worker threads adds GIL contention rather than parallelism.

This tests it the only way that separates the two: hold total workers and total
offered concurrency constant and vary how many **processes** they are spread
across. Threads share a GIL; processes do not.

    1 process  x 8 workers
    2 processes x 4 workers
    4 processes x 2 workers

If cores were the constraint, aggregate throughput would be flat across these —
the same cores are doing the same work either way. If the GIL is the constraint,
throughput scales with process count.

Run:  make gil-probe
"""
import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.concurrency_sweep import _free_port, _wait_ready  # noqa: E402
from scripts.loadtest import run_level, run_meta  # noqa: E402


def _boot(port: int, workers: int, log_dir: Path,
          threads_per_worker: str | None = None) -> subprocess.Popen:
    """Boot one server.

    `threads_per_worker` matters for arm matching, not just tuning. OpenMP thread
    count is a *separate axis* from executor workers: left at default, every
    process spawns its own full-width OMP pool, so a 4-process arm carries ~4x
    the OMP threads of a 1-process arm and the two are not comparable on CPU.
    Pin it to hold that axis fixed across arms.
    """
    env = {**os.environ, "SERVE_GENERATOR": "mock",
           "SERVE_MAX_CONCURRENCY": str(workers),
           # Each process gets its own request log. All processes appending to
           # one path is a cross-process serialisation point whose cost grows
           # with process count — exactly the axis under test.
           "SERVE_REQUEST_LOG": str(log_dir / f"requests_p{port}.jsonl")}
    if threads_per_worker:
        env["SERVE_THREADS_PER_WORKER"] = threads_per_worker
        env["OMP_NUM_THREADS"] = threads_per_worker
        env["MKL_NUM_THREADS"] = threads_per_worker
    log = log_dir / f"server_p{port}.log"
    with log.open("w") as fh:
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.serving.app:app",
             "--port", str(port), "--log-level", "warning"],
            env=env, stdout=fh, stderr=subprocess.STDOUT)


def _proc_stats(pids: list[int]) -> tuple[float, float]:
    """(summed %CPU, summed RSS in MB). 100% CPU == one fully busy core.

    RSS matters as much as throughput here: every process loads its own model
    and FAISS index, so the per-process footprint decides whether N processes in
    one pod beats N pods with one process each. Phase 5 should pick from this
    number rather than defaulting to `--workers N`.
    """
    cpu = rss = 0.0
    for pid in pids:
        try:
            out = subprocess.run(["ps", "-p", str(pid), "-o", "%cpu=,rss="],
                                 capture_output=True, text=True, timeout=5)
            parts = out.stdout.split()
            if len(parts) >= 2:
                cpu += float(parts[0])
                rss += float(parts[1]) / 1024.0        # ps reports KB on macOS
        except Exception:
            pass
    return cpu, rss


async def run_arm(procs: int, workers: int, n_per_proc: int, log_dir: Path,
                  threads_per_worker: str | None = None) -> dict:
    """Run `procs` servers of `workers` threads each, saturating every one.

    Offered concurrency is set per process at 4x its worker count, so the pool is
    driven well past saturation in every cell regardless of shape. Holding a
    *total* concurrency constant instead would under-drive the wide cells.
    """
    ports = [_free_port() for _ in range(procs)]
    handles = [_boot(p, workers, log_dir, threads_per_worker) for p in ports]
    try:
        for port, proc in zip(ports, handles, strict=True):
            await _wait_ready(f"http://127.0.0.1:{port}", proc=proc,
                              log_path=log_dir / f"server_p{port}.log")
        async with httpx.AsyncClient(timeout=30) as c:
            questions = (await c.get(f"http://127.0.0.1:{ports[0]}/questions")
                         ).json()["questions"]

        per_c = workers * 4
        pids = [h.pid for h in handles]
        cpu_samples: list[float] = []
        rss_samples: list[float] = []

        async def sample() -> None:
            await asyncio.sleep(3)          # let the run reach steady state
            while True:
                cpu, rss = _proc_stats(pids)
                cpu_samples.append(cpu)
                rss_samples.append(rss)
                await asyncio.sleep(1)

        sampler = asyncio.create_task(sample())
        t0 = time.perf_counter()
        results = await asyncio.gather(*(
            run_level(f"http://127.0.0.1:{p}", questions, per_c, n_per_proc,
                      no_cache=True) for p in ports))
        wall = time.perf_counter() - t0
        sampler.cancel()

        cache_stats = []
        async with httpx.AsyncClient(timeout=10) as c:
            for p in ports:
                try:
                    m = (await c.get(f'http://127.0.0.1:{p}/metrics')).json()
                    cache_stats.append({'caches': m.get('caches'),
                                        'request_log': m.get('request_log'),
                                        'requests': m.get('requests')})
                except Exception:
                    pass
        rss_total = round(statistics.median(rss_samples), 1) if rss_samples else None
        return {
            "processes": procs, "workers_per_process": workers,
            "total_workers": procs * workers,
            "threads_per_worker": threads_per_worker,
            "total_n": n_per_proc * procs, "concurrency_per_process": per_c,
            "wall_s": round(wall, 2),
            "aggregate_rps": round(sum(r["throughput_rps"] for r in results), 3),
            "per_process_rps": [r["throughput_rps"] for r in results],
            "server_p50_ms": round(statistics.median(
                [r["server_ms"]["p50"] for r in results]), 1),
            "cpu_percent_mean": round(statistics.mean(cpu_samples), 1) if cpu_samples else None,
            "cpu_percent_max": round(max(cpu_samples), 1) if cpu_samples else None,
            "rss_mb_total": rss_total,
            "rss_mb_per_process": round(rss_total / procs, 1) if rss_total else None,
            "rss_series_mb": [round(x, 1) for x in rss_samples],
            "rss_first_mb": round(rss_samples[0], 1) if rss_samples else None,
            "rss_last_mb": round(rss_samples[-1], 1) if rss_samples else None,
            "cache_stats_per_process": cache_stats,
        }
    finally:
        for h in handles:
            h.terminate()
        for h in handles:
            try:
                h.wait(timeout=30)
            except subprocess.TimeoutExpired:
                h.kill()
                h.wait(timeout=10)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", default="1,2,4")
    ap.add_argument("--workers", default="2,4",
                    help="worker threads PER PROCESS (swept, not divided)")
    ap.add_argument("--n-per-process", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cells", default="",
                    help="explicit PxW cells, e.g. '1x8,2x4,4x2'; overrides "
                         "the --processes x --workers cross product")
    ap.add_argument("--threads-per-worker", default="",
                    help="pin OMP/torch/faiss threads per process so arms are "
                         "matched on that axis; empty = library default")
    ap.add_argument("--p-cores", type=int, default=0,
                    help="performance-core count; 0 = unknown")
    args = ap.parse_args()

    procs = [int(x) for x in args.processes.split(",")]
    wpp = [int(x) for x in args.workers.split(",")]
    tpw_list = args.threads_per_worker.split(",") if args.threads_per_worker else [""]
    log_dir = Path(tempfile.mkdtemp(prefix="gilprobe-"))
    cores = os.cpu_count() or 1
    print(f"cores={cores} (so {cores * 100}% is full utilisation)  logs: {log_dir}",
          flush=True)

    # Cross product, not processes alone: the deliverable is a formula over both
    # axes that the Dockerfile and HPA can consume.
    if args.cells:
        cells = [tuple(int(x) for x in c.split('x')) for c in args.cells.split(',')]
        procs = sorted({c[0] for c in cells})
        wpp = sorted({c[1] for c in cells})
    else:
        cells = [(p, w) for p in procs for w in wpp]
    rows = []
    for rep in range(args.repeats):                 # interleaved by construction
        for (p, w), tpw in [(c, t) for c in cells for t in tpw_list]:
            r = await run_arm(p, w, args.n_per_process, log_dir, tpw or None)
            r["repeat"] = rep
            rows.append(r)
            print(f"[rep {rep}] {p}p x {w}W t={tpw or 'def':<3} ({p * w:>2} thr): "
                  f"{r['aggregate_rps']:>6.2f} rps  "
                  f"p50={r['server_p50_ms']:>7.0f} ms  "
                  f"cpu={r['cpu_percent_mean']:>6.1f}%  "
                  f"rss={r['rss_mb_total']:>7.1f} MB "
                  f"({r['rss_mb_per_process']} MB/proc)", flush=True)

    summary = []
    for (p, w), tpw in [(c, t) for c in cells for t in tpw_list]:
        got = [r for r in rows if r["processes"] == p
               and r["workers_per_process"] == w
               and (r.get("threads_per_worker") or "") == tpw]
        if not got:
            continue
        rps = sorted(r["aggregate_rps"] for r in got)
        med = statistics.median(rps)
        summary.append({
            "processes": p, "workers_per_process": w, "total_threads": p * w,
            "threads_per_worker": tpw or "library default",
            "rss_first_mb": round(statistics.median(
                [r["rss_first_mb"] for r in got if r["rss_first_mb"]]), 1),
            "rss_last_mb": round(statistics.median(
                [r["rss_last_mb"] for r in got if r["rss_last_mb"]]), 1),
            "aggregate_rps": {"median": round(med, 3), "min": rps[0], "max": rps[-1]},
            "cpu_percent_mean": round(statistics.median(
                [r["cpu_percent_mean"] for r in got if r["cpu_percent_mean"]]), 1),
            "rss_mb_total": round(statistics.median(
                [r["rss_mb_total"] for r in got if r["rss_mb_total"]]), 1),
            "rss_mb_per_process": round(statistics.median(
                [r["rss_mb_per_process"] for r in got if r["rss_mb_per_process"]]), 1),
            "spread_pct": round((rps[-1] - rps[0]) / med * 100, 2) if med else 0.0,
        })

    best = max(summary, key=lambda s: s["aggregate_rps"]["median"])
    by_cell = {(s["processes"], s["workers_per_process"]): s for s in summary}

    def scaling(w: int) -> dict:
        """Process-scaling efficiency at fixed workers-per-process."""
        out = {}
        base_cell = by_cell.get((1, w))
        if not base_cell:
            return out
        b = base_cell["aggregate_rps"]["median"]
        for p in procs:
            c = by_cell.get((p, w))
            if c and b:
                out[f"{p}proc"] = {
                    "rps": c["aggregate_rps"]["median"],
                    "speedup": round(c["aggregate_rps"]["median"] / b, 2),
                    "efficiency": round(c["aggregate_rps"]["median"] / b / p, 2),
                    "total_threads": p * w,
                }
        return out

    verdict = {
        "hypothesis": "GIL-bound below the P-core count, core-bound above it",
        "note": ("Isolate the process effect at FIXED workers-per-process. "
                 "Comparing 1x8W against 2x4W conflates process scaling with the "
                 "worker-cap effect and overstates the former."),
        "p_cores_declared": args.p_cores or None,
        "process_scaling_at_fixed_workers": {f"{w}W": scaling(w) for w in wpp},
        "best": f"{best['processes']} proc x {best['workers_per_process']}W",
        "best_rps": best["aggregate_rps"]["median"],
        "best_total_threads": best["total_threads"],
        "peak_cpu_percent_of_available": f"{best['cpu_percent_mean']} of {cores * 100}",
        "rss_mb_per_process": best["rss_mb_per_process"],
    }

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "gil_probe.json").write_text(json.dumps({
        "experiment": "aggregate throughput vs (processes x workers-per-process)",
        "cores": cores, "p_cores_declared": args.p_cores or None,
        "threads_per_worker": args.threads_per_worker or "library default (UNCONTROLLED)",
        "generator": "mock", "cache": "cold (no_cache=True) in every arm",
        "run_meta": run_meta("GIL vs core-saturation probe"),
        "runs": rows, "summary": summary, "verdict": verdict,
    }, indent=2))

    print("\nproc x W | threads | aggregate rps |   cpu% |  RSS MB | MB/proc | spread")
    for s in sorted(summary, key=lambda s: -s["aggregate_rps"]["median"]):
        print(f"{s['processes']:>4}x{s['workers_per_process']:<2} t={str(s['threads_per_worker'])[:3]:<3} | {s['total_threads']:>5} "
              f"| {s['aggregate_rps']['median']:>13.2f} | {s['cpu_percent_mean']:>6.1f} "
              f"| {s['rss_mb_total']:>7.1f} | {s['rss_mb_per_process']:>7.1f} "
              f"| {s['spread_pct']:>5.1f}%")
    print("\nprocess scaling at fixed workers-per-process:")
    for w in wpp:
        for label, v in scaling(w).items():
            print(f"  {w}W {label:>6}: {v['rps']:>6.2f} rps  {v['speedup']:>5.2f}x  "
                  f"efficiency {v['efficiency']:>5.2f}  ({v['total_threads']} threads)")
    print(f"\nbest: {verdict['best']} -> {verdict['best_rps']} rps "
          f"({verdict['best_total_threads']} threads, "
          f"{verdict['rss_mb_per_process']} MB/proc)")
    print("wrote results/serving/gil_probe.json")


if __name__ == "__main__":
    asyncio.run(main())
