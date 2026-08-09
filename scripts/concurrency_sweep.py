"""Confirmatory experiment: is the client-server latency gap really queueing?

`results/SERVING.md` attributes nearly all of the client-server latency gap at
high concurrency to queueing, by subtracting *unloaded* (C=1) compute from
*loaded* client latency. That books server-side contention inflation as queueing
delay. The corrected decomposition says there are three terms:

    client latency = unloaded compute + contention inflation + queueing

The first two are what the server itself measures (`latency_ms.total`); only the
third is the client-server gap. That claim is otherwise only *inferred*, from the
flatness of server p50 across C=16 and C=64.

This measures it. Hold client concurrency fixed at C=64 (deep queue guaranteed)
and vary the server's worker cap, SERVE_MAX_CONCURRENCY, over {4, 8, 16}.

Prediction, if the decomposition is right:
  - server p50 scales ~linearly with the worker cap (more workers contending for
    a fixed number of cores => each request genuinely runs slower), and
  - throughput stays ~flat (the box is already core-saturated, so adding workers
    redistributes the same capacity rather than adding any).

If instead server p50 stays flat while throughput rises with the cap, the
serving layer was never core-saturated and the "contention inflation" term does
not exist — in which case say so and drop the claim.

Run:  make concurrency-sweep
"""
import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.loadtest import run_level  # noqa: E402


def _free_port() -> int:
    """Grab an unused port. Each arm gets its own, so a terminated server's
    socket sitting in TIME_WAIT can never block the next arm from binding."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_ready(host: str, proc: subprocess.Popen | None = None,
                      log_path: Path | None = None,
                      timeout_s: float = 180.0) -> float:
    """Poll /healthz until ready. Returns seconds waited.

    Checks child liveness every iteration: an early exit (port already bound, an
    import error) is reported immediately with the server's own output, rather
    than being indistinguishable from a slow model load until the timeout.
    """
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=5) as c:
        while time.perf_counter() - t0 < timeout_s:
            if proc is not None and proc.poll() is not None:
                tail = ""
                if log_path and log_path.exists():
                    tail = "\n".join(log_path.read_text().splitlines()[-15:])
                raise RuntimeError(
                    f"server exited with code {proc.returncode} after "
                    f"{time.perf_counter() - t0:.1f}s\n--- server output ---\n{tail}"
                )
            try:
                if (await c.get(f"{host}/healthz")).json().get("ready"):
                    return time.perf_counter() - t0
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"server not ready within {timeout_s}s")


async def run_arm(workers: int, n: int, concurrency: int, log_dir: Path,
                  extra_env: dict[str, str] | None = None) -> dict:
    """Boot a server pinned to `workers` threads, load it, tear it down.

    `extra_env` is applied to the child only, which is the only way to set
    OMP_NUM_THREADS meaningfully — OpenMP reads it at library load, so it has to
    be in the environment before the interpreter imports torch.
    """
    port = _free_port()
    host = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "SERVE_GENERATOR": "mock",
        "SERVE_MAX_CONCURRENCY": str(workers),
        **(extra_env or {}),
    }
    # Captured, not discarded: a server that dies at boot must be diagnosable.
    log_path = log_dir / f"server_w{workers}_p{port}.log"
    with log_path.open("w") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.serving.app:app",
             "--port", str(port), "--log-level", "warning"],
            env=env, stdout=log_fh, stderr=subprocess.STDOUT,
        )
    try:
        await _wait_ready(host, proc=proc, log_path=log_path)
        async with httpx.AsyncClient(timeout=30) as c:
            questions = (await c.get(f"{host}/questions")).json()["questions"]
        # Cold only: warm-cache numbers are a dict lookup and say nothing about
        # worker contention.
        res = await run_level(host, questions, concurrency, n, no_cache=True)
        res["workers"] = workers
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="4,8,16")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    caps = [int(x) for x in args.workers.split(",")]
    log_dir = Path(tempfile.mkdtemp(prefix="concsweep-"))
    print(f"server logs: {log_dir}", flush=True)

    # Interleaved, not blocked: thermal drift is the dominant noise source, so
    # 4,8,16,4,8,16 keeps drift from being confounded with the worker cap.
    rows: list[dict] = []
    for rep in range(args.repeats):
        for w in caps:
            r = await run_arm(w, args.n, args.concurrency, log_dir)
            r["repeat"] = rep
            rows.append(r)
            print(f"[rep {rep}] W={w:<3} rps={r['throughput_rps']:>6.2f}  "
                  f"server p50={r['server_ms']['p50']:>9.0f} ms  "
                  f"client p50={r['client_ms']['p50']:>9.0f} ms  "
                  f"gap={r['client_ms']['p50'] - r['server_ms']['p50']:>9.0f} ms",
                  flush=True)

    summary = []
    for w in caps:
        got = [r for r in rows if r["workers"] == w]
        srv = sorted(r["server_ms"]["p50"] for r in got)
        cli = sorted(r["client_ms"]["p50"] for r in got)
        rps = sorted(r["throughput_rps"] for r in got)
        # statistics.median, NOT pctl(): over 2-3 repeats pctl(x, 0.5) takes
        # index int(0.5*n), which on two samples is the MAX, not the middle.
        # pctl stays correct for the large per-request latency arrays it was
        # written for; it is wrong as a repeat aggregator.
        med_srv, med_cli = statistics.median(srv), statistics.median(cli)
        summary.append({
            "workers": w,
            "server_p50_ms": {"median": round(med_srv, 1), "min": srv[0], "max": srv[-1]},
            "client_p50_ms": {"median": round(med_cli, 1), "min": cli[0], "max": cli[-1]},
            "throughput_rps": {"median": round(statistics.median(rps), 3),
                               "min": rps[0], "max": rps[-1]},
            "queueing_gap_ms": round(med_cli - med_srv, 2),
        })

    out = Path("results/serving")
    out.mkdir(parents=True, exist_ok=True)
    (out / "concurrency_sweep.json").write_text(json.dumps({
        "experiment": "server p50 vs SERVE_MAX_CONCURRENCY at fixed client concurrency",
        "generator": "mock",
        "client_concurrency": args.concurrency,
        "n_per_run": args.n,
        "repeats": args.repeats,
        "interleaved": True,
        "runs": rows,
        "summary": summary,
    }, indent=2))

    print("\nworkers | server p50 (median) | throughput (median) | queueing gap")
    for s in summary:
        print(f"{s['workers']:>7} | {s['server_p50_ms']['median']:>17.0f} ms "
              f"| {s['throughput_rps']['median']:>15.2f} | {s['queueing_gap_ms']:>9.0f} ms")
    print("\nwrote results/serving/concurrency_sweep.json")


if __name__ == "__main__":
    asyncio.run(main())
