# IterRAG — Project Details

A complete factual reference for this project. Every number here is traceable to a
committed artifact under `results/`, and the file paths are given so any claim can be
checked at source.

**Repository:** https://github.com/ritikmahy5/IterRAG
**One line:** Multi-hop retrieval-augmented generation system with a production-grade
online serving layer — research pipeline plus the deployment, observability and
capacity engineering around it.

---

## 1. What the project is

Two halves that share one code path.

**Research half.** A multi-hop question-answering system built around *iterative
retrieve-reason*: instead of retrieving once from the original question, it generates a
reasoning sentence, then retrieves **using that sentence**, so the bridge entity named in
the reasoning pulls in the next-hop document that a one-shot query misses. A trained
planner decomposes questions into sub-queries; hybrid dense+sparse retrieval with
reciprocal-rank fusion gathers evidence; a reader synthesises the answer.

**Serving half.** The same `answer_one` code path exposed as an HTTP API — parity-tested
against the offline batch path so evaluated and served behaviour cannot drift — with
lifecycle management, an error taxonomy, structured logging, Prometheus metrics, a
two-tier cache, a container, Kubernetes manifests, CI, and chaos tests.

The serving half is where most of the engineering depth is, and it is the part that
produced a published-claim retraction backed by measurement.

---

## 2. Technologies

| Area | Used |
|---|---|
| ML / NLP | PyTorch, Transformers, sentence-transformers, FAISS, scikit-learn (TF-IDF fallback), Qwen2.5 (7B/32B), T5, MiniLM embeddings |
| Serving | Python 3.12, FastAPI, uvicorn, asyncio, ThreadPoolExecutor, Pydantic v2 |
| Data / caching | Redis (two-tier L1+L2 cache), TTL+LRU in-process cache |
| Observability | Prometheus (`prometheus-client`), Grafana, structured JSON logging, request-ID propagation |
| Infrastructure | Docker (multi-stage), Kubernetes (Deployment/Service/ConfigMap/HPA), kind, GitHub Actions |
| Tooling | pytest + coverage, ruff, mypy, Makefile-driven reproducible experiments |

---

## 2b. Repository structure and scale

```
src/
  data/        HotpotQA + 2WikiMultihopQA loaders, chunking
  models/      planner (T5), fusion MLP, generator (reader-agnostic)
  retrieval/   dense (FAISS), sparse (BM25 / TF-IDF fallback), hybrid + RRF, indexing
  pipeline/    iterrag_pipeline (retrieve-reason loop), baseline, factory, orchestrator
  training/    planner trainer, fusion trainer, losses
  serving/     app, service, cache, rediscache, prom, obs, errors, reqlog, threads, batching
tests/         196 tests
scripts/       reproducible experiments, load tests, chaos, probes
deploy/        k8s manifests, prometheus + grafana provisioning, corpus fixture
results/       verified_runs/ (research) and serving/ (engineering artifacts)
```

Roughly 1,900 lines in `src/serving/`, 2,600 in `tests/`, 3,300 in `scripts/` — the test
and experiment code together outweigh the serving implementation, which is deliberate for
a project whose claims are measurements.

**Packaging.** `pyproject.toml` splits dependencies into `serve` / `research` / `dev`
extras, so the serving image does not carry research-only weight (Pyserini's JVM, wandb,
Jupyter). `constraints.txt` pins the full transitive closure for reproducible installs,
with a separate `constraints-linux-cpu.txt` resolved inside the Docker builder. Ruff and
mypy configuration lives there too, scoped so the serving layer is held to a strict rule
set while research modules stay on a lighter one rather than being churned.

**Micro-batching** (`src/serving/batching.py`). A `MicroBatcher` collects concurrent
synthesis calls into a batch within a time window and maps results back to their callers,
so the GPU batching win measured in the microbenchmark is reachable from the online path.
Off by default (`SERVE_BATCH=0`) because on CPU it buys nothing — the batching gain is a
GPU phenomenon.

---

## 3. Research results

Distractor protocol (retrieval over each question's own provided paragraphs), Qwen2.5
reader scaled 7B→32B, bootstrap 95% CIs, local models on cluster H200/V100, no API.
Artifacts: `results/verified_runs/`.

| Dataset | Reader | Retrieval | Baseline F1 | IterRAG F1 |
|---|---|---|---|---|
| HotpotQA | 7B | top-5 | 0.480 | **0.590** |
| HotpotQA | 32B | top-5 | 0.555 | **0.611** |
| HotpotQA | 32B | read-all | 0.712 | **0.732** |
| 2WikiMultihopQA | 32B | top-5 | 0.447 | **0.542** |
| 2WikiMultihopQA | 32B | read-all | 0.584 | **0.658** |

**Open-domain** (full Wikipedia, 5.2M passages, BeIR/hotpotqa, bge-large dense index,
32B reader, N=300):

| System | Reader | HotpotQA F1 | Doc recall |
|---|---|---|---|
| PRISM | GPT-4o | 66.96 | — |
| DSP | GPT-3.5 | 62.9 | — |
| IRCoT | GPT-3 (175B) | 60.7 | — |
| **IterRAG iterative retrieve-reason** | Qwen2.5-32B | **56.8** | **0.808** |
| IterRAG parallel sub-queries | Qwen2.5-32B | 52.7 | 0.705 |
| Baseline single-shot | Qwen2.5-32B | 47.0 | 0.705 |

**The mechanism, stated precisely:** iterative retrieve-reason lifts document recall
0.705 → 0.808 and F1 52.7 → 56.8 by recovering the second-hop document one-shot
retrieval misses. Competitive with GPT-3-class published systems using an open 32B
reader; the remaining gap to PRISM tracks reader scale.

**Honest framing to keep:** two findings, not one. Reader scale is the dominant lever
(+0.095 F1 at 7B→32B on 2Wiki). IterRAG's advantage is largest when *retrieval is
imperfect* (+0.06–0.11 F1 at top-5) and shrinks once all gold context is supplied —
except on 2Wiki, where reranking still adds +0.074 by fighting lost-in-the-middle on long
multi-hop context.

**GPU batching microbenchmark** (Qwen2.5-7B, H200): batched `generate` reaches a ~2.3×
throughput plateau by batch 16, flat on CPU. Throughput is bought with latency (per-batch
65→901 ms); batch 8 is the knee at 2.1× / 249 ms. Artifact:
`results/serving/bench_batching_Qwen2.5-7B-Instruct_cuda.json`.

---

## 3b. Research architecture

**Datasets.** HotpotQA (90K train / 7.4K dev, distractor setting) and 2WikiMultihopQA.
Two retrieval protocols are evaluated separately and should never be conflated:
*distractor* (retrieval over each question's own provided paragraphs) and *open-domain*
(retrieval over full Wikipedia, 5.2M passages via BeIR/hotpotqa with a bge-large dense
index).

**Planner** (`src/models/planner.py`, `src/training/planner_trainer.py`). A T5 model
(t5-small backbone) fine-tuned to decompose a multi-hop question into ordered sub-queries,
each tagged with a retriever type and a fusion weight. Trained with lr 3e-4, batch 8, on
rule-based plans generated from HotpotQA supporting facts. `parse_plan` failures fall back
to a single-step plan rather than erroring — the pipeline degrades instead of failing.

**Retrieval** (`src/retrieval/`). Hybrid dense + sparse:
- *Dense* — FAISS index over `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- *Sparse* — Pyserini/Lucene BM25 where a JVM is available, with an automatic
  **scikit-learn TF-IDF fallback** when it is not. That fallback is why the container and
  laptop paths work without Java, and why scikit-learn is a serving dependency.
- *Fusion* — reciprocal-rank fusion by default, with a learned alternative (`FusionMLP`,
  `src/models/fusion.py`) trained to weight dense vs sparse scores.

**Reasoning engine** (`src/pipeline/iterrag_pipeline.py`). The core loop: for each plan
step, retrieve → generate a reasoning sentence naming the bridge entity → feed that
forward so the next retrieval is conditioned on it. Dedup by chunk id, optional rerank
against the original question to fight lost-in-the-middle, then synthesise.

**Synthesizer** (`src/models/generator.py`). Reader-agnostic — any HF model id works, plus
OpenAI/Anthropic paths. Evaluated with Qwen2.5 7B/32B and Llama-3.1-8B.

**Parity by construction.** `answer_one` was extracted from the batch evaluation loop, and
a strict test asserts it produces byte-identical output and records identical
`LatencyTracker` stages. This is what makes "the served path is the evaluated path" a
checked property rather than a claim — and it constrained every later serving change,
including the stage-boundary deadline, which defaults to off precisely to preserve it.

---

## 3c. Ablation and error analysis

**Component ablation**, n=500, Qwen2.5-7B, bootstrap 95% CIs.
Artifacts: `results/verified_runs/ablation_*.json`.

| Configuration | HotpotQA F1 [95% CI] | 2Wiki F1 [95% CI] |
|---|---|---|
| Baseline (single-shot) | 0.435 [0.396, 0.479] | 0.271 [0.234, 0.308] |
| IterRAG trained + **RRF** | **0.543** [0.505, 0.583] | **0.389** [0.350, 0.428] |
| IterRAG trained + dense-only | 0.517 [0.478, 0.557] | 0.386 [0.345, 0.428] |
| IterRAG trained + learned fusion | 0.506 [0.464, 0.547] | 0.378 [0.340, 0.419] |
| IterRAG untrained + learned fusion | 0.506 [0.467, 0.547] | 0.378 [0.337, 0.422] |

**Two honest readings, both worth stating:**

1. **The learned fusion MLP does not beat reciprocal-rank fusion.** RRF is the best
   configuration on both datasets (0.543 vs 0.506 on HotpotQA). The simple heuristic wins,
   which is why RRF is the shipped default. Reporting a negative result on one's own added
   component is more useful than quietly defaulting to it.
2. **Trained and untrained planner rows are numerically identical** — 0.5061427849927852
   on HotpotQA and 0.3784070485070486 on 2Wiki, to sixteen decimal places. Identical F1 at
   that precision means the plans produced were identical, i.e. the trained checkpoint
   changed nothing in this configuration. That is unexplained and is a genuine open
   question, not a result. It sits alongside
   [#1](https://github.com/ritikmahy5/IterRAG/issues/1) — fusion training computes a
   class-imbalance weight it never applies — as evidence that the training side deserves
   an audit the serving side already received.

**Error analysis** (`results/verified_runs/erroranalysis_*.json`, n=200): per-example
win/loss breakdown by question type (comparison vs bridge) and hop count, so the aggregate
F1 gain can be attributed rather than just reported.

**IRCoT reproduction** (`results/verified_runs/opendomain_ircot_*.json`): a comparison
system was re-run in the same harness rather than quoting its published number against a
differently-measured own number.

---

## 4. The headline engineering result: diagnosing a GIL bottleneck

**This is the strongest single item in the project.** It is a documented retraction of a
published claim, replaced by a measured mechanism.

### What was believed

The repository's own documentation stated that serving throughput collapsed under
concurrency because of **intra-op core saturation** — torch fanning one inference across
all cores, so concurrent requests find no idle cores.

### What the measurement showed

CPU utilisation never exceeded ~37% of the machine at any worker count. A core-contention
story requires busy cores.

| worker cap | CPU (of 1200% available) | throughput |
|---|---|---|
| 4 | 347% | 1.64 req/s |
| 8 | 444% | 1.01 req/s |
| 16 | 421% | 0.75 req/s |

Throughput *fell* as workers rose, while CPU stayed flat.

### The decisive experiment

Hold total worker threads constant at 8, pin OpenMP threads so every arm is matched on
that axis, and vary only how those threads are distributed across **processes** — threads
share a GIL, processes do not. Cold cache in every arm.
Artifact: `results/serving/gil_probe.json`.

| processes × workers | req/s | within-cell spread | CPU% | req/s per CPU% |
|---|---|---|---|---|
| 1 × 8 | 0.96 | 32.1% | 315 | 0.00306 |
| 2 × 4 | 2.92 | 0.7% | 658 | 0.00444 |
| **4 × 2** | **3.43** | 15.2% | 672 | **0.00511** |
| 8 × 1 | 2.60 | 3.5% | 540 | 0.00482 |

Two results:

1. **Throughput rises 3.6×** (0.96 → 3.43 req/s) purely from redistributing the same
   threads across processes. Cores were never the constraint.
2. **The same unit of CPU buys 1.67× more throughput.** This is the load-bearing part.
   Plain serialization behind a lock predicts *constant* cycles-per-request — utilisation
   rises, efficiency does not. Rising efficiency means cycles were being **wasted**:
   context switches and cache thrash on every GIL handoff.

**Precision caveat, stated because the spread column demands it.** The
single-process cell varies 0.81–1.12 req/s across repeats (32%), and every ratio
above is divided by it. An earlier run of this same sweep gave 1.07 req/s there
and a 1.89× efficiency figure; this run gives 0.96 and 1.67×. The *direction*
reproduces unambiguously — processes scale, threads do not, and efficiency rises
rather than staying flat — but the multiplier should be read as "roughly 1.7×",
not to three significant figures. The earlier artifact was overwritten by a later
invocation of the same `make` target; this table is what
`results/serving/gil_probe.json` actually holds.


Supporting evidence (`results/serving/concurrency_sweep.json`): Little's law holds to
1.4% (L = throughput × service time = 4.01 / 7.98 / 15.77 against W = 4 / 8 / 16),
service time scales as **W^1.57** and throughput as **W^-0.59**. Plain serialization would
give W^1.0 with flat throughput; the excess exponent is convoy overhead.

### Scope — state this, do not overclaim

Measured under a mock generator, which isolates serving overhead. In that configuration
the GIL-held work is the T5 planner loop, the MiniLM encode, and Python-level
RRF/dedup/rerank. With a 7B generator on GPU, synthesis dominates wall time and the
GIL-held fraction could drop substantially. The correct claim is *"under the mock
generator, the constraint is GIL contention rather than core saturation"* — not "it's the
GIL" unqualified.

### What followed from it

The deployment scales by **processes and replicas**, not by worker threads. The
autoscaler runs on **queue depth, not CPU** — at ~35% utilisation under full saturation,
a CPU-target HPA would watch a saturated pod report a modest number and decline to scale.

---

## 5. Serving layer — engineering detail

### Lifecycle and correctness

- **Non-blocking startup.** The service builds on a background thread, so probes answer
  during a multi-minute model load. An orchestrator can distinguish "still starting" from
  "wedged" instead of watching connections time out.
- **Probe split.** `/livez` (process alive) vs `/readyz` (built, warm, not draining), with
  `/healthz` retained as an alias. A liveness probe that failed during model load would
  restart-loop the pod before it ever finished starting.
- **Error taxonomy.** 422 validation, 503 overload/not-ready/draining with `Retry-After`,
  504 upstream timeout, 500 unexpected — every body carrying a request ID, none leaking
  internals. Previously any pipeline exception became a bare 500 with a stack trace.
- **Graceful shutdown, corrected.** The original premise — that
  `executor.shutdown(wait=False)` abandoned in-flight requests — was **false**, verified
  against the pre-change code in a throwaway worktree: SIGTERM 1.5s into a 5s request
  returned 200 after the full 5s either way. Uvicorn holds in-flight requests open before
  running lifespan shutdown. What actually bounds the drain is uvicorn's
  `--timeout-graceful-shutdown`. A drain wait-loop was written, found to be theatre
  (`drained: 0, abandoned: 0` every time), and deleted.
- **`CancelledError` → 503.** When the grace deadline expires, uvicorn cancels outstanding
  tasks. `asyncio.CancelledError` derives from `BaseException`, so a catch-all
  `except Exception` never sees it and the client receives a bare **500** — a 5xx on every
  rolling restart that overruns its grace period. Now split by cause: client disconnect
  re-raises and is counted separately so user behaviour cannot trip an error-rate alert;
  a shutdown deadline answers a best-effort 503.
- **Queue-backed request log.** Replaced a per-request `open()/write()/close()` on a
  shared path from every worker thread — three syscalls per request with no lock — with a
  single writer thread, bounded queue, non-blocking `put`, and a dropped-record counter.
  Observability can never apply backpressure to serving.

### Observability

- Prometheus exposition at `/metrics`, JSON snapshot moved to `/stats`.
- Metrics: `requests_total{route,status}`, `request_duration_seconds`,
  `stage_duration_seconds{stage}`, `cache_hits_total{tier}`, `cancelled_total{reason}`,
  `queue_depth`, `inflight_requests`, `orphaned_workers`, `service_ready`, `shed_total`.
- **Three silent-failure guards, each with a test.** Gauges declare
  `multiprocess_mode='livesum'` (at the default `'all'`, an HPA would scale on one
  arbitrary worker's queue while the dashboard looked plausible). Histogram buckets reach
  60s (the client-library default tops out at 10s, burying every saturated request in
  `+Inf`). `render()` genuinely uses the multiprocess collector rather than leaking one
  process's registry.
- Grafana dashboard committed as JSON and auto-provisioned; screenshot under load at
  `results/serving/figures/grafana_dashboard_under_load.png`.

### Caching

Two-tier: in-process L1 in front of a shared Redis L2, behind the same `get/put/stats`
interface as the plain cache so call sites are unchanged.
Artifact: `results/serving/cache_sharing.json`.

| backend | second-process hit rate | p50 |
|---|---|---|
| memory | 0.0 | 1178 ms |
| redis | **1.0** | **1.5 ms** |

**785× on p50 for a second process.** This matters *because* of the GIL finding: the
service scales by processes, so N processes on one host means N independently cold
caches — every process added for throughput would otherwise start cold.

**A subtlety worth mentioning in interview:** `l2_hit_rate` reads 0.00 for a *single*
process even with Redis healthy, because one process's L1 already covers its own working
set. The shared tier's entire value is cross-process — a single-process benchmark would
have concluded Redis was useless.

Correctness choices: keys are `iterrag:v1:{namespace}:{sha256}` so a prompt change orphans
entries that it made *wrong* rather than merely stale; values are JSON, never pickle,
because a cache reachable over the network must not be a deserialisation gadget.

### Resilience

`results/serving/chaos_redis.json`, `results/serving/chaos.json`.

- **Redis killed mid-load:** 3308 requests, 3308 OK, zero 5xx, zero connection errors,
  94% of baseline throughput, circuit breaker opened during the outage and closed on
  recovery. Without the breaker every request pays a connection timeout during an
  outage — turning a cache miss into *added* latency, strictly worse than no cache.
- **Hung generator** (30s injected latency, 5s deadline): deadline fires at 5.01s,
  clients get 503 + `Retry-After`, `/livez` stays 200, service still accepts work.
- **Burst at 10× concurrency:** zero faults, recovery to baseline in ~2.7s.

### The orphan cascade — found, measured, bounded

A timed-out request releases the semaphore but its worker thread keeps running the
uncancellable pipeline call, so **admission is granted against capacity that no longer
exists**. Observed directly: with two hung requests, a third acquired a semaphore slot and
then waited a full deadline for a worker that never came.

Fix: `answer_one` takes an optional `deadline` and abandons at the next pipeline stage
boundary (planning → retrieval → reasoning → synthesis). Defaults to `None`, so the
offline path is bit-identical and the parity test is untouched.

| burst window (C=20) | before | after (2 runs) |
|---|---|---|
| throughput | 1.46 req/s | **1.94 – 2.02** (+33–38%) |
| p99 | 32,204 ms | **11,221 – 11,379** (−65%) |
| p50 | 10,321 ms | 10,074 – 10,504 (unchanged) |
| recovery | 2.7 s | 2.6 – 2.8 s (unchanged) |

**The interpretation is the interesting part.** The catastrophic tail was a bug and was
cheap to fix. The remaining p50 ≈ 10.3s is *not* pathology — it is Little's law: 20
concurrent requests against ~2 req/s of capacity **is** a ten-second wait, and no
leak-fixing changes it. That distinction is what turned "the service degrades
catastrophically" into the accurate, smaller claim.

Known limitation: the deadline fires only *at* a boundary, so the leak is bounded by the
longest single stage rather than eliminated — visible in the hung-generator case, where a
single 30s call has no internal boundary.

---

## 6. Deployment

`Dockerfile`, `deploy/k8s/`, `deploy/README.md`, `results/serving/image_size.json`,
`results/serving/container_memory.json`, `results/serving/rolling_restart.json`.

- **Image: 3143 MB → 562 MB (−82%)** by excluding a CUDA stack a CPU-only image cannot
  use — `nvidia-cublas` 543 MB, `nvidia-cudnn` 445 MB, `nvidia-cusparselt` 221 MB,
  `nvidia-cufft` 214 MB, `cuda-toolkit`. The trap: **macOS torch has no CUDA variant**, so
  a `constraints.txt` generated on a Mac gives no hint the same pin means something five
  times larger on linux. Resolved by installing CPU torch first from
  `download.pytorch.org/whl/cpu`, then regenerating the linux closure inside the builder.
- Also measured: **1744 MB on linux/amd64** vs 562 MB on arm64 — the amd64 CPU wheel
  bundles MKL and x86 kernels. A single image-size budget does not transfer across
  architectures; CI's budget is per-architecture.
- **Memory: PSS 930 MB** from `/proc/1/smaps_rollup` in-container at ready state, with
  only ~1.5 MB shared. Settled a sizing question that `ps rss` could not answer, because
  it counts shared pages once per process and double-counts when summed.
- **Starts with no network at all** (`docker run --network none`): ready in ~16s and
  serves a query, so `HF_HUB_OFFLINE=1` is a real readiness contract rather than an
  unbounded download hidden inside the startup probe budget.
- Multi-stage build, non-root (uid 10001), no build toolchain in the runtime layer,
  `HEALTHCHECK` on `/livez`, exec-form entrypoint so uvicorn is PID 1 and receives SIGTERM
  directly.

### Kubernetes

- **Rolling restart under load: 400/400 OK, zero 5xx, zero connection errors** across a
  70s rollout on kind, with `no_cache` so every request runs the full pipeline.
- **`preStop` is the load-bearing mechanism, not the readiness flip.** Measured: uvicorn
  closes its listening socket ~11 ms after SIGTERM, so a readiness probe cannot win that
  race; k8s removes the endpoint and sends SIGTERM concurrently with no ordering
  guarantee. A 10s preStop sleep is what lets kube-proxy propagate first.
  `terminationGracePeriodSeconds` must exceed preStop + drain timeout.
- **Reported honestly:** the rolling-restart p99 is 70s. Exactly 6 requests — the fleet's
  in-flight capacity — were in flight when the rollout began and were held for its full
  duration rather than dropped. That is the drain working, and an operational cost worth
  naming.
- **Memory sizing has a constraint most people miss:**
  `(replicas + maxSurge) × request ≤ allocatable`. At a 2Gi request the surge pod could not
  schedule and the rollout stalled while the deployment showed 3/3 healthy and was
  *structurally unable to update*. Sized from the measured PSS instead.
- **No CPU limit, deliberately** — throttling a GIL-bound process that cannot saturate its
  allocation adds tail latency and protects nothing. Consequence handled: with no limit,
  cgroup `cpu.max` reads `max` and `os.cpu_count()` would report the **node's** cores, so
  a pod requesting 2 on a 16-core node would size its pools for 16. The Downward API
  supplies the request; resolution order is `SERVE_CPU_ALLOCATION` → cgroup v2/v1 quota →
  `os.cpu_count()`, with the resolved value *and its source* logged.

---

## 7. Engineering practice

- **196+ tests, 92% coverage** on `src/serving/`; ruff and mypy clean.
- **CI: 4 parallel jobs** — lint (ruff over `src/ tests/ scripts/`, mypy), test (coverage
  gated at 85%), docker (build, per-architecture size budget, `--network none` start),
  integration (endpoints, error-taxonomy assertions, two-tier cache assertion, perf gate).
- **Reproducible experiments.** Every measurement has a `make` target and writes a
  committed JSON artifact with a `run_meta` block recording git SHA, dirty flag, all
  `SERVE_*` env vars, host CPU and library versions — so no number can be quoted without
  its configuration.
- **Experimental discipline:** interleaved repeats rather than sequential blocks (thermal
  drift would otherwise be confounded with the arm), paired comparisons, medians with
  ranges rather than means, and pre-registered predictions graded honestly.

---

## 8. Things that went wrong, and what they taught

These are worth having ready — interviewers ask, and each has a concrete mechanism.

| What broke | Why it mattered |
|---|---|
| Published claim of "core-bound, not GIL-bound" | Wrong mechanism in the README and docs. Retracted with an issue, corrected in place rather than quietly rewritten. |
| Warm-cache throughput figures | The benchmark completed n=200 in ~80 ms and read 2551/910/269 req/s across *identical* code — a 9× spread that was scheduling noise in a sub-100ms sample. Figures withdrawn as unmeasurable. |
| `server p99 = 60000 ms` | Not a measurement — it was `SERVE_TIMEOUT_S × 1000`, a sentinel the degraded path writes into the latency field, which the load test then averaged. Real max in the request log was 29.2s. Generalises: once timeouts or shedding exist, every percentile is a censored distribution. |
| `orphaned_workers` always read 0 | The gauge was updated from a callback on the asyncio future, which `wait_for` cancels on timeout — so callbacks fired immediately while the thread ran on. Reported an empty pool at the exact moment it was full. |
| Request IDs never reached worker threads | `loop.run_in_executor` does not copy the context, so every request-log record was unjoinable to its access-log line — while the docstring claimed the opposite. |
| A 2.7× "run-to-run variance" | Not variance at all: an unrecorded `SERVE_MAX_CONCURRENCY` differing between runs. Led to `run_meta` on every artifact. |
| Repeat aggregation used `pctl(x, 0.5)` | On two samples that returns the **max**, not the median. It had inverted a verdict. |
| CI failed on a Docker Hub timeout | Infrastructure flake — but the `# syntax=` directive that caused it bought nothing, so the dependency was removed rather than retried past. |

Recurring lesson worth articulating: **the tests that mattered most asserted on internal
state, not just status codes.** Asserting "did it return 503?" would have passed while the
observability was silently broken.

---

## 9. Deliberately not built

Stating these as decisions with reasons is stronger than leaving them unmentioned.

- **Admission control / load shedding.** Designed, not built. Two findings narrowed it:
  the GIL result meant "out of capacity" has a cheaper answer than shedding (add a
  process), and the stage-deadline result showed the catastrophic part of the overload
  profile was a bug, not queueing. What remains is the honest case: under 10× overload the
  median client waits ~10s for an answer it would rather have been refused in 10 ms. The
  metric name is already reserved so the series stays stable when it lands.
- **Open-loop load generation.** The current generator is closed-loop, so it throttles
  itself and cannot produce sustained overload — a prerequisite before any shedding claim.
- **Byte-bounded cache.** `TTLCache` is bounded by entry count, not bytes: 2048 entries of
  retrieved document text against ~1.1 GB of container headroom is an OOM path on a
  long-running pod.
- **HPA activation.** Manifest written and excluded from the kustomization until
  prometheus-adapter exists, so `kubectl apply -k` cannot leave an HPA stuck on "unable to
  fetch metrics" looking broken rather than pending.

---

## 10. Quick reference

```
make observe          # app + prometheus + grafana, dashboard provisioned
make serve            # FastAPI on :8000, mock generator, no GPU
make loadtest         # throughput + p50/p95/p99, cold vs warm
make gil-probe        # throughput vs (processes × workers) — the GIL evidence
make tune             # worker cap × threads-per-worker sweep
make cache-sharing    # second-process hit rate, local vs shared
make chaos            # hung generator + burst recovery
make chaos-redis      # kill redis mid-load
make kind-up kind-deploy rolling-restart   # k8s + zero-5xx acceptance
make test lint typecheck workflow-lint     # the gates CI runs
```

**Key documents:** `results/SERVING.md` (serving analysis and retraction),
`deploy/README.md` (deployment rationale), `results/RESULTS.md` (research results),
`ARCHITECTURE.md`.

**Open issues** are deliberate records of what the project got wrong:
[#1](https://github.com/ritikmahy5/IterRAG/issues/1) fusion training silently unweighted,
[#3](https://github.com/ritikmahy5/IterRAG/issues/3) warm-path figures unmeasurable,
[#4](https://github.com/ritikmahy5/IterRAG/issues/4) core-saturation mechanism retracted.
