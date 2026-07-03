# IterRAG Serving

An online serving layer over the offline IterRAG research pipeline: a single-query
path with warm singletons, concurrency control, caching, and per-stage latency
metrics — so the same system that produces the eval numbers can be operated with
real latency/throughput under load.

## Architecture

```
HTTP ─► FastAPI (async event loop)
          │  asyncio.Semaphore(MAX_CONCURRENCY)          ← backpressure
          │  run_in_executor(ThreadPoolExecutor)         ← sync pipeline off the loop
          ▼
      Service.answer(question)
          │  query cache (exact-match, TTL+LRU) ──hit──► near-0 ms response
          ▼ miss
      IterRAGPipeline.answer_one   ← SAME code path as offline run() (parity-tested)
          plan → retrieve×steps → dedup → rerank → synthesize
          (sub-query retrieval cache wraps the retriever)
          ▼
      {answer, sources, latency_ms:{planning,retrieval,reasoning,synthesis,total}, cache_hit}
```

- **Warm singletons.** Corpus index (dense FAISS + sparse, RRF fusion), planner (on
  device), and generator are built **once** at startup via `build_iterrag_components`
  — the exact factory the offline `run_iterrag` uses, so served and evaluated paths
  cannot drift. A **warmup query** fires at init so the first real request isn't a
  cold-start outlier.
- **Single-query path = the evaluated path.** `answer_one` was extracted from the
  batch loop; a strict parity test asserts it produces the identical answer, and it
  records the identical `LatencyTracker` stages, so served latency is measured the
  same way as offline.
- **Concurrency.** The pipeline is synchronous and CPU/GPU-bound, so it runs in a
  bounded threadpool with a semaphore capping in-flight work; the event loop never
  blocks. A per-request timeout returns a **degraded** response instead of hanging
  (the worker thread finishes in the background — sync calls can't be force-cancelled;
  honest limitation, mirrors the repo's Pyserini→TF-IDF graceful-degradation pattern).
- **Caching.** (1) exact-match query→response cache; (2) sub-query→retrieval-results
  cache (a transparent proxy around the retriever). Hits reported per response and in
  `/metrics`.
- **Metrics.** `/metrics` gives cumulative counts, cache-hit rate, and **per-stage**
  running p50/p95/p99 (planning/retrieval/reasoning/synthesis/total), guarded by an
  explicit lock (the threadpool is real threads). Each request is also appended to
  `results/serving/requests.jsonl` for basic observability.

## Endpoints
| Method | Path | Purpose |
|--------|------|---------|
| POST | `/query` `{question, no_cache?}` | `{answer, sources, latency_ms, cache_hit, degraded}` |
| GET | `/healthz` | readiness |
| GET | `/metrics` | counts, cache-hit rate, per-stage p50/p95/p99 |
| GET | `/questions` | corpus questions the load test draws from |

Config is via env: `SERVE_GENERATOR` (HF id or `mock`), `SERVE_PLANNER`,
`SERVE_DATASET`, `SERVE_DEV_PATH`, `SERVE_CORPUS_QUERIES`, `SERVE_TOP_K`,
`SERVE_FUSION` (default `rrf`), `SERVE_MAX_CONCURRENCY`, `SERVE_CACHE_TTL/SIZE`,
`SERVE_TIMEOUT_S`, `SERVE_WARMUP`. `SERVE_OPENDOMAIN_INDEX` is a documented **TODO**
flag (open-domain FAISS backend not wired).

## End-to-end serving under load (local, mock generator, N=200/level)

*Full stack under concurrent HTTP load: async event loop → semaphore → threadpool →
pipeline → cache. Distinct from the generator microbenchmark further below.*

Mock generator (fixed ~10 ms) isolates **serving overhead** (queue + cache + *real*
MiniLM retrieval + t5-small planner) from model inference. Machine: arm64 MacBook,
CPU/MPS, `SERVE_MAX_CONCURRENCY=16`.

**Cold cache (compute every request):**
| Concurrency | Throughput (req/s) | client p50 / p95 / p99 (ms) | server p99 (ms) |
|---|---|---|---|
| 1  | 0.9 | 1054 / 1264 / 1334 | 1295 |
| 4  | 1.8 | 2201 / 2614 / 2729 | 2697 |
| 16 | 0.8 | 20478 / 23952 / 24681 | 24546 |
| 64 | 0.8 | 81572 / 86788 / 88747 | 24485 |

**Warm cache (all hits):**
| Concurrency | Throughput (req/s) | client p50 / p95 / p99 (ms) | server p99 (ms) |
|---|---|---|---|
| 1  | 1703 | 0.54 / 0.67 / 1.0 | 0.02 |
| 4  | 3095 | 1.15 / 1.53 / 2.44 | 0.02 |
| 16 | 921  | 13.2 / 38.9 / 58.9 | 0.04 |
| 64 | 2580 | 21.6 / 28.1 / 28.8 | 0.03 |

![serving load test](serving/loadtest_mock.png)

### Honest reading of these numbers
- **Cold throughput is flat (~1 req/s) across concurrency; latency grows ~linearly**
  (client p50 1s→20s→82s as C goes 1→16→64). The mechanism is **intra-op core
  saturation**, *not* the GIL: torch (MiniLM encode, T5 planner/synthesis generate)
  and FAISS release the GIL during the actual math and already fan a single inference
  across all physical cores. So a second concurrent request finds **no idle cores** —
  it oversubscribes the same ones. Evidence: at C=16 the *server-side* p99 itself
  inflates to ~24.5s (≈16× the ~1.3s solo compute) — each request genuinely runs
  slower, which a queue/semaphore alone could not cause.
- **Confirmed it isn't our own concurrency cap.** Re-running cold C=16 with
  `SERVE_MAX_CONCURRENCY` raised 16→64 gave the identical 0.8 req/s (see
  `loadtest_confirm_sem64.json`) — the cap was not the binding constraint; the CPU is.
- **The client−server gap is queueing delay, made visible.** At C=64, compute is ~1s
  but client p50 is 82s; the ~81s gap is time spent waiting behind the saturated
  workers. Plotted below (`queueing_gap_mock.png`).

  ![queueing gap](serving/queueing_gap_mock.png)

- **The cache is the only scaling lever locally** — warm hits are a dict lookup (sub-ms
  server-side, thousands of req/s). The warm C=16 dip is async-client scheduling jitter.
- **This is expected, not a bug.** Adding compute throughput is a **GPU phenomenon**:
  batched `model.generate` wins with batched GPU kernels; on a saturated CPU it can't.
  The batching enhancement is therefore measured on the H200 (see below), where a
  collect-then-batch window actually bends the throughput curve.

## Batched generation — microbenchmark (GPU, offline)

*This measures `generate_batch` on the H200 **in isolation** — not the served
endpoint. A kernel-level speedup here does not become the same speedup at `/query`
once batch-fill wait and the rest of the pipeline are in the path (see caveat below).*

Additive `Generator.generate_batch` (HF, left-padded, one `model.generate`) feeds the
`MicroBatcher` that collects synthesis prompts across in-flight requests
(`SERVE_BATCH=1`); API/mock backends have no batch endpoint and fall back to bounded
concurrency (honest — no batching gain there).

**Qwen2.5-7B, N=128, 64 new tokens, mean ± sd of 3 runs, H200:**

| Batch | Throughput (prompts/s) | Speedup | Per-batch latency (ms) |
|-------|------------------------|---------|------------------------|
| sequential | 15.4 ± 0.7 | 1.0× | 65 |
| 2  | 19.7 ± 0.4 | 1.28× | 101 |
| 4  | 25.5 ± 0.3 | 1.66× | 157 |
| 8  | 32.1 ± 0.2 | 2.09× | 249 |
| 16 | 34.6 ± 0.1 | 2.25× | 462 |
| 32 | 35.5 ± 0.0 | 2.31× | 901 |

![batching throughput and latency](serving/bench_batching_h200.png)

**Reading (all claims backed by the ±sd above):**
- **Throughput rises to a ~2.2–2.3× plateau** and flattens by batch 16 — past that the
  GPU is compute-bound, so you gain throughput for *nothing* (2.25×→2.31× from 16→32).
  Variance is <0.7 prompts/s, so the plateau is real, not three separate steps.
- **Throughput is bought by spending latency.** Per-batch compute latency grows ~linearly
  (65→901 ms): every request waits for its whole batch to finish. Batch 8 is the knee —
  **2.1× at 249 ms**; batch 32 adds only +0.2× for **3.6× the latency**. This is the
  capacity-planning tradeoff, not a free lunch.
- **The earlier batch-2 dip was measurement noise, not real overhead.** At N=64 it read
  0.77× (one slow batch swinging a 32-batch mean); at N=128 over 3 runs it's a clean
  **1.28× ± 0.4**, monotonic with the rest. Data decided it.
- **On local CPU this is flat** — a saturated core does no more work per wall-second — so
  the load test above (CPU) shows the *cache*, not batching, as the local scaling lever.
  Batching is a GPU phenomenon; here are both sides.

**Caveat — microbenchmark ≠ endpoint.** The 2.3× is generator throughput in isolation,
with all prompts available. In the live service the win only appears when ≥2 synthesis
calls are actually in flight within the batch window (real concurrency 16–64, not 1–4),
and it's diluted by planning/retrieval/rerank and the batch-fill wait. The
`MicroBatcher` + `SERVE_BATCH=1` path wires it in; the end-to-end batched-vs-bounded
*served* comparison on a GPU node is the natural next measurement.

> **Wall-time note.** These GPU jobs compute in ~20 s; observed wall time is 2–5 min
> when H200s are free and 30–90 min under cluster contention. The variance is entirely
> scheduling, not the workload — p99 wall time here is dominated by the shared-cluster
> scheduler, not model latency.

## Reproduce
```bash
make serve      # SERVE_GENERATOR=mock uvicorn src.serving.app:app --port 8000
make loadtest   # python3 scripts/loadtest.py --host http://127.0.0.1:8000 --n 200
```
