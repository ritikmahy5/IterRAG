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
- **Metrics.** `/metrics` serves Prometheus exposition (RED, per-stage histograms,
  cache tiers, queue depth, inflight, orphaned workers); `/stats` keeps the JSON
  snapshot with per-stage running p50/p95/p99, guarded by an explicit lock (the
  threadpool is real threads). Logs are single-line JSON carrying a propagated
  `X-Request-ID`, and each request is appended to a JSONL request log by a single
  queue-backed writer thread rather than opened per request.

## Endpoints
| Method | Path | Purpose |
|--------|------|---------|
| POST | `/query` `{question, no_cache?}` | `{answer, sources, latency_ms, cache_hit, degraded}` |
| GET | `/livez` | process liveness — 200 as soon as the app is up |
| GET | `/readyz` | 200 only when built, warm and not draining; 503 otherwise |
| GET | `/healthz` | alias of `/readyz` (backwards compatibility) |
| GET | `/metrics` | **Prometheus exposition** |
| GET | `/stats` | JSON snapshot: counts, cache-hit rate, per-stage p50/p95/p99 |
| GET | `/questions` | corpus questions the load test draws from |

Error taxonomy: **422** validation, **503** overload / not-ready / draining (with
`Retry-After`), **504** upstream timeout, **500** unexpected — every body carrying
a request id, none carrying internals.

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

> **Correction (2026-08-09).** This section previously attributed the throughput
> collapse to **intra-op core saturation**. That mechanism is wrong, and the
> table above is measured at `SERVE_MAX_CONCURRENCY=16` — a setting that is
> itself ~3× off optimal. The *observations* stand; the explanation and the
> conclusion drawn from it do not. See
> [Correcting the mechanism](#correcting-the-mechanism-its-the-gil-not-cores)
> and issues [#3](https://github.com/ritikmahy5/IterRAG/issues/3) /
> [#4](https://github.com/ritikmahy5/IterRAG/issues/4).

### Honest reading of these numbers
- **Cold throughput is flat (~1 req/s) across concurrency; latency grows ~linearly**
  (client p50 1s→20s→82s as C goes 1→16→64). Each request genuinely runs slower —
  at C=16 the *server-side* p99 itself inflates to ~24.5s, which a queue or
  semaphore alone could not cause. That observation is correct and still needs a
  mechanism; the one originally given here was not it.
- **Confirmed it isn't our own concurrency cap.** Re-running cold C=16 with
  `SERVE_MAX_CONCURRENCY` raised 16→64 gave the identical 0.8 req/s (see
  `loadtest_confirm_sem64.json`) — raising the cap does not help. (What the cap
  *did* turn out to matter for is the opposite direction: **lowering** it helps.
  See below.)
- **The client−server gap is NOT all queueing.** The original claim — "compute is
  ~1s but client p50 is 82s, so ~81s is queueing" — subtracts *unloaded* (C=1)
  compute from *loaded* client latency, and books contention inflation as
  queueing. The gap decomposes into three terms:

      client latency = unloaded compute + contention inflation + queueing

  Measured at C=64 (`baseline_pre.json`): ~1.1s unloaded, ~6.5s contention
  inflation, ~53s queueing. Server-side p50 **saturates at ~7.6s** once
  concurrency exceeds the worker cap (7563ms at C=16 vs 7600ms at C=64 — flat),
  and only the excess above that is queueing.

  ![queueing gap](serving/queueing_gap_mock.png)

- **Warm-cache throughput figures are withdrawn.** The warm run completes n=200 in
  **~80 ms**, and across three captures of identical code it reads 2551 / 910 /
  269 req/s — a 9× spread that is scheduling noise in a sub-100ms sample, not a
  measurement. Per-request warm *latency* (sub-ms, a dict lookup) is sound; the
  aggregate throughput number is not. Tracked in
  [#3](https://github.com/ritikmahy5/IterRAG/issues/3); needs a duration-based
  harness, and connection churn was also inside the measured path.
- **"The cache is the only scaling lever locally" was wrong.** Process-level
  scaling is a far larger lever, and it was missed because the mechanism was
  misdiagnosed. See below.

### Correcting the mechanism: it's the GIL, not cores

Core saturation requires the cores to be busy. They are not. Mean CPU during
load, on a 12-core box where 1200% is full utilisation
(`results/serving/gil_probe.json`):

| worker cap | CPU | throughput |
|---|---|---|
| 4 | 347% | 1.64 req/s |
| 8 | 444% | 1.01 req/s |
| 16 | 421% | 0.75 req/s |

Peak **~37% of available CPU**, and throughput *falls* as workers rise. A
core-contention story cannot produce that shape.

**The decisive test.** Hold total worker threads at 8, pin OpenMP threads so
every arm is matched on that axis, and vary only how those threads are
distributed across *processes* — threads share a GIL, processes do not. Cold
cache in every arm:

| processes × workers | req/s | within-cell spread | CPU% | req/s per CPU% |
|---|---|---|---|---|
| 1 × 8 | 0.96 | 32.1% | 315 | 0.00306 |
| 2 × 4 | 2.92 | 0.7% | 658 | 0.00444 |
| **4 × 2** | **3.43** | 15.2% | 672 | **0.00511** |
| 8 × 1 | 2.60 | 3.5% | 540 | 0.00482 |

Two results. Throughput rises **3.6×** (0.96 → 3.43 req/s) purely from
redistributing the same threads. And the *same unit of CPU* buys **1.67×** more
throughput — which plain serialization behind a lock cannot produce, since that
predicts constant cycles-per-request with only utilisation rising. The surplus is
convoy overhead: context switches and cache thrash on every GIL handoff.

**Precision caveat, stated because the spread column demands it.** The
single-process cell varies 0.81–1.12 req/s across repeats (32%), and every ratio
above is divided by it. An earlier run of this same sweep gave 1.07 req/s there
and a 1.89× efficiency figure; this run gives 0.96 and 1.67×. The *direction*
reproduces unambiguously — processes scale, threads do not, and efficiency rises
rather than staying flat — but the multiplier should be read as "roughly 1.7×",
not to three significant figures. The earlier artifact was overwritten by a later
invocation of the same `make` target; this table is what
`results/serving/gil_probe.json` actually holds.
 That also explains the
super-linear service-time growth (S ∝ W^1.57, where plain serialization predicts
W^1.0 with *flat* throughput) and why a **lower** worker cap wins.

**Scope — this claim is bounded.** All of the above is measured under
`SERVE_GENERATOR=mock`, which isolates serving overhead. In that configuration
the GIL-held work is the T5 planner loop, the MiniLM encode, and Python-level
RRF/dedup/rerank. With a 7B generator on GPU, synthesis would dominate wall time
and the GIL-held fraction could fall substantially. This says *under the mock
generator the constraint is GIL contention rather than core saturation* — not
"it's the GIL" unqualified. Replacing one over-broad mechanism with another would
be no improvement. Free-threaded CPython would be the direct test; torch and
FAISS do not yet ship free-threaded wheels.

**What follows for deployment.** Scale by processes, one per pod, and let
replicas be the dial — see [`deploy/README.md`](../deploy/README.md). Also why
the HPA is on queue depth and not CPU: at ~35% utilisation under full saturation,
a CPU-target HPA would watch a saturated pod report a modest number and decline
to scale.

- **GPU batching is still a real and separate win.** Adding compute throughput on
  a *GPU* is what the batching enhancement measures (below); that result is
  unaffected by any of the above.

## Deployment and observability

Full rationale in [`deploy/README.md`](../deploy/README.md). Summary of what is
measured rather than assumed:

| | measured |
|---|---|
| Rolling restart under load | **400/400 OK**, zero 5xx, zero connection errors (kind, 3 replicas) |
| Container image | **562 MB** arm64 / 1744 MB amd64, from 3143 MB before excluding CUDA |
| Cold start, no network | **~16 s** to ready (`docker run --network none`) |
| Per-process memory | **PSS 930 MB** (`/proc/1/smaps_rollup`, ready state) |
| Capacity | **3.43 req/s** at 4 processes x 2 workers, vs 0.96 single-process |

![Grafana dashboard under load](serving/figures/grafana_dashboard_under_load.png)

The dashboard reads as one argument: **queue depth climbs to 22 while inflight
stays pinned at 2** (= `SERVE_MAX_CONCURRENCY`). Server-side work never exceeds
two concurrent requests, so everything above that line is time spent waiting —
the same decomposition the capacity investigation found at C=64, visible
per-second. Zero orphaned workers and zero errors throughout.

The rolling-restart p99 is 70s and is reported rather than buried: six requests
(exactly the fleet's in-flight capacity) were in flight when the rollout began
and were held for its duration rather than dropped. That is the drain working,
and an operational cost worth naming.

### Continuous integration

Four jobs: `lint` (ruff over `src/ tests/ scripts/`, mypy over `src/serving/`),
`test` (coverage gated at 85%, currently 92%), `docker` (build, per-architecture
image-size budget, and a `--network none` start proving `HF_HUB_OFFLINE=1` is a
real readiness contract), and `integration` (endpoints, error taxonomy, two-tier
cache assertion, perf gate).

The size budget is per-architecture because a single number does not transfer:
the same Dockerfile and the same pin build to 562 MB on arm64 and 1744 MB on
amd64, since the amd64 CPU torch wheel bundles MKL and x86 kernels. The gate's
real job is catching a CUDA regression, which would be ~3143 MB.

One CI failure was an infrastructure flake — Docker Hub timing out while
resolving the `# syntax=docker/dockerfile:1` frontend image. Rather than re-run
past it, the directive was removed: nothing here uses syntax-v1-only features, so
it was a network dependency on every build for no benefit. Eliminating the cause
beats a green badge.

### Make targets

| target | what it does |
|---|---|
| `make serve` | FastAPI on :8000, mock generator, no GPU |
| `make observe` | app + prometheus + grafana, dashboard provisioned |
| `make loadtest` | throughput + p50/p95/p99, cold vs warm |
| `make gil-probe` | throughput vs (processes x workers) — the GIL evidence |
| `make tune` | worker cap x threads-per-worker sweep |
| `make concurrency-sweep` | server p50 vs worker cap at fixed client concurrency |
| `make docker-build` | build the image and print its size |
| `make kind-up` / `kind-deploy` | local cluster + `kubectl apply -k` |
| `make cache-sharing` | second-process hit rate, local vs shared |
| `make chaos` | hung generator + 10x burst recovery |
| `make chaos-redis` | kill redis mid-load: zero failures, breaker opens/recovers |
| `make rolling-restart` | zero-5xx acceptance under load |
| `make test` / `lint` / `typecheck` / `workflow-lint` | the gates CI runs |

## Shared cache: measured, not assumed

`SERVE_CACHE_BACKEND=memory|redis` (default `memory`, so nothing new is needed
locally or in CI). With `redis`, an in-process L1 sits in front of a shared L2;
keys are `iterrag:v1:{namespace}:{sha256}` so a schema bump orphans stale entries
rather than serving values that a prompt change made *wrong* rather than merely
old. Values are JSON, never pickle — a cache reachable over the network must not
be a deserialisation gadget.

**Does sharing buy anything?** A second process answers the same questions the
first already computed (`results/serving/cache_sharing.json`):

| backend | second process hit rate | p50 |
|---|---|---|
| memory | **0.0** | 1178 ms |
| redis | **1.0** | **1.5 ms** |

**785x on p50 for the second process.** This matters more than it first appeared:
the capacity work showed this service scales by *processes*, so N processes on one
host means N independently cold caches — not just N replicas. Every process added
for throughput would otherwise start cold.

Note the corollary, visible in the chaos run: **`l2_hit_rate` is 0.00 for a
single process even with Redis healthy.** That is correct, not a bug — one
process's L1 already covers its own working set, so the shared tier is only ever
written. Its entire value is cross-process.

**A Redis outage must never fail a request.** Killing Redis mid-load
(`results/serving/chaos_redis.json`, `make chaos-redis`):

| | |
|---|---|
| requests | 3308 |
| **200 OK** | **3308** |
| 5xx / connection errors | **0** |
| throughput during outage | 94% of baseline |
| circuit opened during outage | yes (7 trips) |
| circuit closed after recovery | yes |

Every L2 call is wrapped and sits behind a circuit breaker. The breaker is not
decoration: without it every request pays a connection timeout during an outage,
which turns a cache miss into *added* latency on the hot path — strictly worse
than having no cache at all. With it, the service degrades to exactly its
no-Redis behaviour.

If Redis is configured but unreachable at startup, the service logs and falls
back to local caching rather than refusing to boot. A cache is an optimisation;
failing to start over one would turn a degraded dependency into an outage.

## Resilience

`make chaos` (`results/serving/chaos.json`) and `make chaos-redis`.

**Hung generator** — 30s of injected latency against a 5s deadline:

| check | result |
|---|---|
| deadline fires near the timeout | 5.01 s |
| client gets an actionable status | 503 + `Retry-After` |
| orphaned workers tracked | 2 |
| liveness unaffected | `/livez` 200 |
| service not deadlocked | follow-up answered |

The interesting part is the follow-up: it returned **503 after 5003 ms**, having
acquired a semaphore slot but never a worker thread. That is the orphan cascade,
observed rather than argued — a timed-out request releases the semaphore while
its thread keeps running the uncancellable pipeline call, so admission is granted
against capacity that no longer exists. The `iterrag_orphaned_workers` gauge
exists to make exactly this visible.

**Burst at 10× concurrency, before and after bounding the orphan leak.**

The first run showed p99 rising 33× and throughput *falling* under overload. The
obvious remedy was admission control — but the cheaper hypothesis was that the
**orphan cascade** was doing the damage: a timed-out request releases the
semaphore while its worker thread runs on, so admission is granted against
capacity that no longer exists. `answer_one` now takes an optional `deadline` and
abandons at the next pipeline stage boundary (planning → retrieval → reasoning →
synthesis), which bounds the leak to one stage instead of a whole request. The
parameter defaults to `None`, so the offline path is bit-identical and the
parity test is untouched.

| burst window (C=20) | before | after (2 runs) |
|---|---|---|
| throughput | 1.46 rps | **1.94 – 2.02** (+33–38%) |
| p99 | 32204 ms | **11221 – 11379** (−65%) |
| p50 | 10321 ms | 10074 – 10504 (unchanged) |
| recovery to baseline | 2.7 s | 2.6 – 2.8 s (unchanged) |

Baseline and post-burst phases are unchanged (2.32 → 2.31 rps, 976 → 986 ms p99),
so this costs nothing in normal operation. Within-arm spread across the two after
runs is 1–4%, against an effect of 65% on p99 — comfortably real.

**What this settles, and what it does not.** The extreme tail was the orphan
cascade, and it was fixable cheaply. What remains is p50 ≈ 10.3s under 10×
overload, **unchanged**, and that is not pathology — it is Little's law. Twenty
concurrent requests against ~2 rps of capacity *is* a ten-second wait. No amount
of leak-fixing changes it; only refusing work does.

So the case for admission control is now narrower and better founded than the
33× figure suggested: not "the service degrades catastrophically", but "under
sustained overload the median client waits ten seconds for an answer it would
rather have been refused in ten milliseconds". That is a real argument for
shedding, and a much smaller one.

**Known limitation, and it is visible in the other scenario.** The deadline can
only fire *at* a boundary, so the leak is bounded by the longest single stage —
not eliminated. The hung-generator scenario is exactly that pathological case: a
single 30s `generate()` call has no internal boundary, so `orphaned_workers`
still reads 2 and a follow-up request still waits a full deadline for a worker.
Bounding a leak to one stage only helps when a request spans several.

### Deferred, by decision

**Admission control** (bounded queue, arrival deadline, Little's-law predicted
wait over an EWMA of measured completion rate) is designed and not built — and
the case for it is now measured rather than asserted.

Two findings narrowed it. The GIL result meant "we are out of capacity" has a
cheaper answer than shedding: add a process. And the stage-deadline result above
showed the catastrophic part of the overload profile — a 33× p99 blowup — was an
orphan-cascade bug, not queueing, and cost one afternoon to fix.

What is left is the honest case: under 10× overload the **median** client waits
~10s, which is Little's law working exactly as it should, and no leak-fixing
touches it. Shedding would convert that ten-second wait into a ten-millisecond
refusal the client can act on. That is worth building, and it is a much smaller
claim than the original numbers implied.

`iterrag_shed_total` is already declared so the series name stays stable when it
lands. The gate would be **per-process**: capacity, queue and estimator are all
per-process, and cross-process coordination would add a distributed-systems
problem to solve one that does not exist. The harness needs open-loop arrivals
first — the current load generator is closed-loop, so it throttles itself and
cannot produce the overload the mechanism exists to handle.

**Still open on caching:** `TTLCache` is bounded by entry count, not bytes,
which is an OOM path on a long-running pod — 2048 entries of retrieved document
text against ~1.1 GB of container headroom. The shared L2 does not fix this; it
adds a second place the same unbounded values live.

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
