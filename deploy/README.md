# Deploying IterRAG serving

Every sizing choice here comes from a committed measurement under
`results/serving/`, not from convention. The short version:

- **Scale by replicas, not by `uvicorn --workers`.** The bottleneck is the GIL.
- **One process, two worker threads, per pod.**
- **Pin OpenMP threads in the environment**, before Python imports torch.
- **`preStop` is what prevents 5xx on a rolling restart** — not the readiness flip.

---

## Quickstart

```bash
docker build -t iterrag-serve:dev .
docker run --rm -p 8000:8000 iterrag-serve:dev

curl localhost:8000/livez                     # {"status":"alive"}
curl localhost:8000/readyz                    # 503 until the model is loaded
curl -X POST localhost:8000/query \
     -H 'content-type: application/json' \
     -d '{"question":"who wrote 1984?"}'
```

The image is self-contained: a 60-example corpus fixture lives at
`deploy/fixtures/`, and the `t5-small` planner plus the MiniLM embedding model
are baked into the image's Hugging Face cache with `HF_HUB_OFFLINE=1`. A cold pod
needs no network to become ready, which is what keeps the `startupProbe` budget
bounded.

## Local Kubernetes (kind)

```bash
kind create cluster --name iterrag
kind load docker-image iterrag-serve:dev --name iterrag   # no registry needed
kubectl apply -k deploy/k8s
kubectl rollout status deploy/iterrag-serve --timeout=10m

kubectl port-forward svc/iterrag-serve 8000:80
```

minikube is equivalent; substitute `minikube image load iterrag-serve:dev`.

The HPA is deliberately **not** in `kustomization.yaml`. It depends on
prometheus-adapter exposing `iterrag_queue_depth`, and applying it early leaves
an HPA stuck on "unable to fetch metrics" — which reads as broken rather than
pending.

**This is sequenced, not abandoned.** prometheus-adapter arrives with Prometheus
in the observability work, so enabling the HPA is the *last step of that phase*,
not a loose end from this one:

```bash
# after prometheus-adapter is installed and exposing iterrag_queue_depth
kubectl apply -f deploy/k8s/hpa.yaml
kubectl get hpa iterrag-serve -w        # TARGETS should leave <unknown>
```

---

## Why one process per pod

The measured bottleneck is the **GIL, not cores**
(`results/serving/gil_probe.json`). Holding total worker threads at 8 and varying
only how they are distributed across processes, with OpenMP pinned:

| processes × workers | rps | CPU% (of 1200) | rps per CPU% |
|---|---|---|---|
| 1 × 8 | 0.96 | 315 | 0.00306 |
| 2 × 4 | 2.92 | 658 | 0.00444 |
| 4 × 2 | 3.43 | 672 | 0.00511 |
| 8 × 1 | 2.60 | 540 | 0.00482 |

Two things follow. Throughput rises 3.6× purely from redistributing the same
threads across processes — cores were never the constraint, and peak CPU never
exceeded ~37% of the machine. And the *same unit of CPU* buys ~1.7× more
throughput, which plain serialization behind a lock cannot produce (that predicts
constant cycles-per-request); the surplus is convoy overhead — context switches
and cache thrash on GIL handoff.

Because N pods × 1 process costs no more memory than 1 pod × N processes, pods
win on failure isolation, HPA-native scaling and rolling updates. Hence one
process per pod and `replicas` as the scaling dial.

**Scope:** measured under `SERVE_GENERATOR=mock`, which isolates serving overhead.
With a real generator on GPU, synthesis dominates wall time and the GIL-held
fraction may fall substantially. Re-run `make gil-probe` against your generator
before trusting these ratios for a GPU deployment.

## Why there is no CPU limit — and what that costs

Requests reserve 2 cores; **no CPU limit is set**. Throttling a GIL-bound process
that already cannot saturate its allocation (~35% CPU at full saturation) adds
tail latency and protects nothing.

Two consequences, both deliberate:

- **These pods are Burstable QoS, not Guaranteed.** Requests without limits means
  that under node memory pressure the kubelet evicts these before Guaranteed
  pods. Acceptable for a demo or a dedicated node pool; on a shared production
  cluster, set `limits.memory == requests.memory` to reach Guaranteed and accept
  the eviction ordering rather than the throttling.
- **`os.cpu_count()` becomes actively wrong.** With no limit, cgroup `cpu.max`
  reads `max`, so core detection would fall through to the node's core count — on
  a 16-core node, a pod requesting 2 cores would size its thread pools for 16.
  That is precisely the oversubscription the thread pinning exists to prevent,
  reintroduced by the environment. The Deployment therefore passes the *request*
  through the Downward API as `SERVE_CPU_ALLOCATION`, and
  `src/serving/threads.py` prefers it:

      SERVE_CPU_ALLOCATION  ->  cgroup cpu.max  ->  os.cpu_count()

  The resolved value and its source are logged at startup and recorded in
  `run_meta`, so a silent fallback to the unscoped count is visible rather than
  inferred.

## Why the HPA is not on CPU

Under full saturation — queue growing, client latency past 60s — the process
draws about **35% of available CPU**. A CPU-target HPA would watch a completely
saturated pod report a modest number and decline to scale. The failure mode is
silent under-provisioning exactly when load is highest.

Queue depth is the signal that actually grows with overload, and by Little's law
it maps directly to wait time: `estimated_wait = queue_depth / completion_rate`.

## Why `preStop` and not the readiness flip

The app flips `/readyz` to 503 on SIGTERM, but **that is not what keeps traffic
off a terminating pod.** Measured: uvicorn closes its listening socket ~11ms
after SIGTERM, so new connections get connection-refused long before any probe
could react. Kubernetes removes the endpoint and sends SIGTERM *concurrently*,
with no ordering guarantee.

The `preStop: sleep 10` is the only thing that lets kube-proxy/iptables
propagate the endpoint removal before the process starts shutting down. The
readiness flip is retained for external load balancers that poll readiness
independently.

The timing constraint that must hold:

```
terminationGracePeriodSeconds (45)  >  preStop (10)  +  SERVE_DRAIN_TIMEOUT_S (30)
```

Violate it and the kubelet SIGKILLs mid-drain, turning in-flight requests into
client-visible 5xx.

`SERVE_DRAIN_TIMEOUT_S` is passed to uvicorn's `--timeout-graceful-shutdown`,
which is what actually bounds the drain — uvicorn holds in-flight requests open
*before* running lifespan shutdown, so a wait loop in application code cannot do
it. Requests still running when that deadline expires are cancelled, and the app
converts the cancellation into a **503 with `Retry-After`** rather than letting
`asyncio.CancelledError` surface as a bare 500.

## Why OpenMP threads are set in the environment

`OMP_NUM_THREADS` is read by OpenMP when the library loads — before Python
imports torch — so it cannot be set from application code afterwards. It lives in
the ConfigMap and the Dockerfile `ENV`.

`src/serving/threads.py` additionally sizes the torch and FAISS pools (FAISS runs
its own OpenMP pool, separate from torch's). That module reaches both through
`sys.modules` and **never imports them**: importing either from the thread-config
path aborts the process at boot with `OMP: Error #15: Initializing libomp.dylib,
but found libomp.dylib already initialized`. The documented workaround
`KMP_DUPLICATE_LIB_OK=TRUE` is explicitly unsafe and has no place here.

Pinning is worth doing: 6 of 6 paired comparisons favour pinned over library
default (sign test, p=0.016). Direction is established; the magnitude is not
estimable from that design.

## Environment reference

| Variable | Default here | Notes |
|---|---|---|
| `SERVE_MAX_CONCURRENCY` | `2` | Executor threads per process |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | `2` | Must be set before Python starts |
| `SERVE_THREADS_PER_WORKER` | `2` | Sizes torch + FAISS pools in-process |
| `SERVE_GENERATOR` | `mock` | Isolates serving overhead; no GPU needed |
| `SERVE_PLANNER` | `t5-small` | Baked into the image cache |
| `SERVE_DRAIN_TIMEOUT_S` | `30` | Also uvicorn `--timeout-graceful-shutdown` |
| `SERVE_TIMEOUT_S` | `60` | Per-request execution deadline |
| `SERVE_MAX_QUESTION_CHARS` | `2000` | Over-length → 422 |
| `SERVE_LOG_LEVEL` | `INFO` | Structured JSON access log |

## Image size: the CUDA trap

`results/serving/image_size.json`, linux/arm64 on `python:3.12-slim`:

| torch source | image size |
|---|---|
| default PyPI | **3143 MB** |
| `download.pytorch.org/whl/cpu` | **562 MB** |

**−2581 MB, −82%**, from excluding a CUDA stack a CPU-only image can never use:
`nvidia-cudnn` (445 MB), `nvidia-cublas` (543 MB), `nvidia-cusparselt` (221 MB),
`nvidia-cufft` (214 MB), `cuda-toolkit` and friends.

The trap is that **macOS torch has no CUDA variant**, so a `constraints.txt`
generated on a Mac gives no hint this happens — the platform caveat is not just
"a pin might not resolve", it is "the same pin means something much bigger over
there". Hence `constraints-linux-cpu.txt`, resolved inside the builder rather
than hand-forked: because CPU torch is installed first, the `nvidia-*` packages
never enter the resolution and no `+cpu` version identifiers are needed.

Phase 6's size gate uses `budget_mb: 750` — roughly 30% headroom, so ordinary
dependency drift passes but a CUDA regression (≈5×) fails the build.

## Memory: measured, not estimated

`/proc/1/smaps_rollup` inside the container at ready state
(`results/serving/container_memory.json`):

| metric | MB |
|---|---|
| RSS | 931 |
| **PSS** | **930** |
| USS | 930 |
| shared | 1 |

PSS ≈ USS ≈ RSS with only ~1.5 MB shared. **On linux in a container the process
is almost entirely private**, so per-process marginal footprint really is
~930 MB, and the shared-page double-counting that made `ps` unusable on macOS is
not a material concern here. This settles a memory question that was open for
two phases — and it settles it in the environment where the answer counts.

`requests.memory: 2Gi` leaves ~1.1 GB of headroom over the ready-state footprint
for cache growth and request state.

## Rolling restart under load: zero failures, with a caveat worth reading

`make rolling-restart` against kind, 3 replicas, 8 concurrent clients,
`no_cache=true` so every request runs the full pipeline
(`results/serving/rolling_restart.json`):

| | |
|---|---|
| total requests | 400 |
| **200 OK** | **400** |
| 5xx faults | **0** |
| connection errors | **0** |
| 503 retryable | 0 |
| rollout duration | 70.0 s |
| latency p50 / p95 | 448 ms / 1270 ms |
| latency **p99** | **70,270 ms** |

The acceptance passes: **no client-visible failure of any kind.** But that p99 is
not noise and should not be buried under the PASS.

**What happened.** Exactly **6 requests** exceeded 5 s, and 6 is precisely the
fleet's in-flight capacity (3 pods × 2 worker threads). All six were issued at
t≈+14.7 s, about 0.3 s *before* the restart was triggered at t=+15.0 s, and each
took ≈70 s — the full duration of the rollout. They all returned 200.

So requests that were in flight at the instant the rollout began were **held open
for its duration rather than dropped**. That is the drain doing its job — the
alternative is a 5xx — but the operational consequence is real: **a request
unlucky enough to be in flight when a rolling update starts pays the entire
rollout in latency.** With `maxUnavailable: 0` the rollout is serialised pod by
pod, so that cost scales with replica count.

**Not fully determined:** whether the hold is uvicorn keeping the connection
open, kube-proxy conntrack, or client-side connection reuse. The instrumentation
narrows it to "in flight at t0, released at rollout completion" and no further.
If this mattered in production the mitigation is client-side request timeouts
plus retry, not a longer grace period.

**Why the earlier cache-hit run was a weaker test.** The first pass used warm
cache hits at ~6 ms each, so the window in which a request is in flight when its
pod receives SIGTERM is ~6 ms wide — a pass then reflects luck more than
draining. `--no-cache` widens that window ~40× and is what the acceptance should
use. Both artifacts are kept (`rolling_restart_cached.json` for contrast).

## Verified

- **Starts with no network at all** (`docker run --network none`): ready in ~16s
  and serves a query. This is what makes `HF_HUB_OFFLINE=1` a real readiness
  contract rather than a hidden download inside the `startupProbe` budget.
- **CPU allocation resolves correctly in all three paths**, confirmed in running
  containers:

  | invocation | resolved | source |
  |---|---|---|
  | `-e SERVE_CPU_ALLOCATION=2` | 2.0 | `SERVE_CPU_ALLOCATION` |
  | `--cpus=2` | 2.0 | `cgroup_v2_cpu_max` |
  | neither | 12.0 | `os.cpu_count (NOT cgroup-aware)` |

  The third row is the trap, live: with no quota, detection falls back to the
  **node's** core count. In Kubernetes the Downward API supplies row one.

## Known gaps

- **The sub-query cache is bounded by entry count, not bytes.** 2048 entries of
  retrieved document text against ~1.1 GB of headroom is an OOM path on a
  long-running pod. Tracked for the caching work.
- **`constraints.txt` is a darwin-arm64 freeze**, used only for local dev.
  Container builds resolve against `constraints-linux-cpu.txt`.
- **These numbers are linux/arm64.** amd64 should behave the same on the CUDA
  question but has not been measured.
