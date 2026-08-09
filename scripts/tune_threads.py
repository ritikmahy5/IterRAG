"""Is the worker cap the problem, or is thread oversubscription?

`concurrency_sweep.json` showed throughput *degrading* with the worker cap
(X propto W^-0.59) while service time grew super-linearly (S propto W^1.57).
That is the signature of oversubscription rather than of a badly chosen cap:
torch fans a single inference across every core, so W workers each doing that is
W-fold oversubscription, and the cost shows up as cache thrashing and context
switching.

If that diagnosis is right, the fix is to partition cores across workers instead
of letting each worker claim all of them — and the right W becomes a much less
interesting question. This sweeps the two together:

    W       in {2, 4, 8, 16}
    threads in {1, cores // W, unset (library default)}

Three thread pools have to agree or the partitioning leaks:
  - OMP_NUM_THREADS  — read by OpenMP at library load, so it MUST be in the
    environment before the interpreter imports torch. Set here on the child.
  - torch.set_num_threads    — intra-op pool.
  - faiss.omp_set_num_threads — FAISS runs its own OpenMP pool for dense
    retrieval, independent of torch's.
The last two are applied in-process by src/serving/threads.py from
SERVE_THREADS_PER_WORKER.

Decision rule: if partitioning materially raises achievable capacity, re-baseline
at the tuned config and let Phase 2's admission control sit on top of that. If it
does not, the question is closed with data.

Run:  make tune
"""
import argparse
import asyncio
import json
import os
import statistics
import tempfile
from pathlib import Path

from scripts.concurrency_sweep import run_arm


def _cores() -> int:
    return os.cpu_count() or 1


def _thread_settings(workers: int, cores: int) -> list[tuple[str, str | None]]:
    """(label, threads) pairs. None means 'leave library defaults alone'."""
    partitioned = max(1, cores // workers)
    settings: list[tuple[str, str | None]] = [
        ("default", None),
        ("one", "1"),
    ]
    # Only add the partitioned arm when it differs from the others, so the
    # sweep does not silently measure the same cell twice.
    if partitioned != 1:
        settings.append((f"cores_over_w({partitioned})", str(partitioned)))
    return settings


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="2,4,8,16")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    caps = [int(x) for x in args.workers.split(",")]
    cores = _cores()
    log_dir = Path(tempfile.mkdtemp(prefix="tune-"))
    print(f"cores={cores}  server logs: {log_dir}", flush=True)

    cells = [(w, label, threads)
             for w in caps
             for label, threads in _thread_settings(w, cores)]
    print(f"{len(cells)} cells x {args.repeats} repeats\n", flush=True)

    rows: list[dict] = []
    for rep in range(args.repeats):
        for w, label, threads in cells:            # interleaved across repeats
            extra = {}
            if threads is not None:
                extra["OMP_NUM_THREADS"] = threads
                extra["MKL_NUM_THREADS"] = threads
                extra["SERVE_THREADS_PER_WORKER"] = threads
            r = await run_arm(w, args.n, args.concurrency, log_dir, extra_env=extra)
            r.update({"repeat": rep, "threads_label": label,
                      "threads_per_worker": threads})
            rows.append(r)
            print(f"[rep {rep}] W={w:<3} threads={label:<18} "
                  f"rps={r['throughput_rps']:>6.2f}  "
                  f"server p50={r['server_ms']['p50']:>9.0f} ms  "
                  f"client p50={r['client_ms']['p50']:>9.0f} ms", flush=True)

    summary = []
    for w, label, threads in cells:
        got = [r for r in rows
               if r["workers"] == w and r["threads_label"] == label]
        rps = sorted(r["throughput_rps"] for r in got)
        srv = sorted(r["server_ms"]["p50"] for r in got)
        # statistics.median, NOT pctl(): pctl is built for large latency arrays,
        # where its index rounding is immaterial. Over 2-3 repeats it is simply
        # wrong — pctl(x, 0.5) on two samples takes index int(0.5*2)=1, i.e. the
        # MAX. That silently flattered every high-variance cell in the first run
        # of this sweep and inverted its verdict.
        med_rps = statistics.median(rps)
        summary.append({
            "workers": w, "threads_label": label, "threads_per_worker": threads,
            "throughput_rps": {"median": round(med_rps, 3),
                               "min": rps[0], "max": rps[-1]},
            "server_p50_ms": {"median": round(statistics.median(srv), 1),
                              "min": srv[0], "max": srv[-1]},
            "spread_pct": round((rps[-1] - rps[0]) / med_rps * 100, 2)
                          if med_rps else 0.0,
        })

    best = max(summary, key=lambda s: s["throughput_rps"]["median"])
    baseline = next((s for s in summary
                     if s["workers"] == 8 and s["threads_label"] == "default"), None)
    verdict = {}
    if baseline and baseline["throughput_rps"]["median"]:
        verdict = {
            "baseline_cell": "W=8, threads=default (the shipped default)",
            "baseline_rps": baseline["throughput_rps"]["median"],
            "best_cell": f"W={best['workers']}, threads={best['threads_label']}",
            "best_rps": best["throughput_rps"]["median"],
            "speedup": round(best["throughput_rps"]["median"]
                             / baseline["throughput_rps"]["median"], 2),
        }

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "thread_tuning.json").write_text(json.dumps({
        "experiment": "throughput vs (worker cap x threads per worker)",
        "cores": cores, "generator": "mock",
        "client_concurrency": args.concurrency, "n_per_run": args.n,
        "repeats": args.repeats, "interleaved": True,
        "runs": rows, "summary": summary, "verdict": verdict,
    }, indent=2))

    print("\n W | threads             | rps (median)  | server p50 | spread")
    for s in sorted(summary, key=lambda s: -s["throughput_rps"]["median"]):
        print(f"{s['workers']:>2} | {s['threads_label']:<19} "
              f"| {s['throughput_rps']['median']:>13.2f} "
              f"| {s['server_p50_ms']['median']:>9.0f} ms | {s['spread_pct']:>5.2f}%")
    if verdict:
        print(f"\nbaseline {verdict['baseline_cell']}: {verdict['baseline_rps']} rps")
        print(f"best     {verdict['best_cell']}: {verdict['best_rps']} rps "
              f"({verdict['speedup']}x)")
    print("\nwrote results/serving/thread_tuning.json")


if __name__ == "__main__":
    asyncio.run(main())
