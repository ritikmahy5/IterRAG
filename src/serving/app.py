"""FastAPI app for IterRAG serving.

Routes
------
- ``POST /query`` {question} -> {answer, sources, latency_ms:{planning,retrieval,
  reasoning,synthesis,total}, cache_hit, degraded}
- ``GET /livez``   — process liveness. 200 as soon as the ASGI app is up.
- ``GET /readyz``  — 200 only once the singletons are built, warmup has run, and
  the process is not draining. 503 otherwise.
- ``GET /healthz`` — alias of /readyz, kept for backwards compatibility.
- ``GET /metrics`` — cumulative counts, cache-hit rate, per-stage p50/p95/p99.

Execution model
---------------
The pipeline is sync and CPU/GPU-bound, so it runs in a bounded
ThreadPoolExecutor (never blocks the event loop) and a semaphore caps in-flight
work. The semaphore limit *is* the in-flight count under load — measured, see
``results/serving/concurrency_sweep.json``, where Little's law holds to 1.4%.

Startup is deliberately non-blocking: building the Service loads models and can
take minutes, so it runs on a background thread while the app answers probes
with ``ready=false``. An orchestrator can therefore distinguish "still starting"
from "wedged" instead of watching connections time out.

Shutdown drains. On SIGTERM readiness flips to 503 immediately (so a load
balancer stops sending new work) while in-flight requests are given up to
``SERVE_DRAIN_TIMEOUT_S`` to finish.
"""
import asyncio
import concurrent.futures
import contextvars
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from src.serving import prom
from src.serving.errors import ServiceNotReady, install_exception_handlers
from src.serving.metrics import ServingMetrics
from src.serving.obs import (
    RequestContextMiddleware,
    cache_hit_var,
    configure_logging,
)
from src.serving.threads import configure_threads

logger = logging.getLogger(__name__)

MAX_CONCURRENCY = int(os.environ.get("SERVE_MAX_CONCURRENCY", "8"))
TIMEOUT_S = float(os.environ.get("SERVE_TIMEOUT_S", "60"))
DRAIN_TIMEOUT_S = float(os.environ.get("SERVE_DRAIN_TIMEOUT_S", "30"))
MAX_QUESTION_CHARS = int(os.environ.get("SERVE_MAX_QUESTION_CHARS", "2000"))
LOG_LEVEL = os.environ.get("SERVE_LOG_LEVEL", "INFO")


class QueryRequest(BaseModel):
    question: str
    no_cache: bool = False

    @field_validator("question")
    @classmethod
    def _check_question(cls, v: str) -> str:
        # Whitespace-only is empty for our purposes: it costs a full pipeline run
        # and cannot produce an answer.
        if not v.strip():
            raise ValueError("question must not be empty")
        if len(v) > MAX_QUESTION_CHARS:
            raise ValueError(
                f"question exceeds SERVE_MAX_QUESTION_CHARS ({MAX_QUESTION_CHARS})"
            )
        return v


class LifecycleState:
    """Readiness and drain state, owned by the app rather than the Service.

    Kept separate from `Service` because the app must answer probes during the
    window where no Service exists yet — which is exactly the window that
    mattered and was previously unobservable.
    """

    def __init__(self) -> None:
        self.service: Any = None
        self.init_error: BaseException | None = None
        self.draining = False
        self.inflight = 0
        # Requests waiting on the semaphore. asyncio.Semaphore does not expose a
        # waiter count portably, and reading `_waiters` is reaching into private
        # state, so this is counted explicitly: incremented before `async with`,
        # decremented on acquire. It is the metric the HPA scales on, so it has
        # to be real rather than derived.
        self.queued = 0
        # Worker threads still running after their request timed out. They hold
        # a pool slot the semaphore has already released, so effective capacity
        # is (max_concurrency - orphaned) until they finish.
        self.orphaned = 0
        self.started_at = time.monotonic()
        # Counted at the point each outcome actually happens, so the shutdown
        # log reports what really became of in-flight work.
        self.drained = 0
        self.abandoned = 0

    @property
    def ready(self) -> bool:
        return (
            self.service is not None
            and getattr(self.service, "ready", False)
            and not self.draining
        )

    def status(self) -> str:
        if self.draining:
            return "draining"
        if self.init_error is not None:
            return "failed"
        if self.service is None or not getattr(self.service, "ready", False):
            return "starting"
        return "ready"


def _build_service_in_background(app: FastAPI, state: LifecycleState) -> threading.Thread:
    factory: Callable[[], Any] = getattr(app.state, "service_factory", None) or _default_factory

    def build() -> None:
        t0 = time.monotonic()
        try:
            state.service = factory()
            app.state.service = state.service
            # After the build, not before: configure_threads() reaches torch and
            # faiss through sys.modules and must not be the thing that imports
            # them (see src/serving/threads.py — doing so aborts the process on
            # a duplicate OpenMP runtime). The build is what pulls them in.
            # Warmup has already run by here, so the very first request is the
            # first one measured under the final thread config.
            app.state.thread_config = configure_threads()
            logger.info("service ready",
                        extra={"init_seconds": round(time.monotonic() - t0, 2)})
        except BaseException as exc:            # noqa: BLE001 - recorded, then surfaced via /readyz
            state.init_error = exc
            logger.exception("service init failed")

    t = threading.Thread(target=build, name="service-init", daemon=True)
    t.start()
    return t


def _default_factory() -> Any:
    from src.serving.service import Service
    return Service()


def _log_drain_outcome(state: LifecycleState) -> None:
    """Report what became of in-flight work.

    Note there is no wait loop here, deliberately. Uvicorn's graceful shutdown
    already holds in-flight HTTP requests open *before* it runs lifespan
    shutdown, so by the time this executes `inflight` is always 0 and a loop
    here would be theatre. Measured: with an 8s request and SIGTERM at 1.5s, the
    request completes at 8s and lifespan shutdown starts afterwards.

    What actually bounds the drain is uvicorn's own
    ``--timeout-graceful-shutdown``, which `make serve` wires to
    SERVE_DRAIN_TIMEOUT_S. Requests still running when that expires are
    cancelled, and `query()` converts the cancellation into a 503 rather than
    letting it surface as a bare 500.
    """
    logger.info(
        "shutdown: in-flight work resolved",
        extra={"drained": state.drained, "abandoned": state.abandoned,
               "drain_timeout_s": DRAIN_TIMEOUT_S},
    )
    if state.abandoned:
        logger.warning("shutdown abandoned in-flight requests",
                       extra={"abandoned": state.abandoned})


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(LOG_LEVEL)
    state = LifecycleState()
    app.state.lifecycle = state
    app.state.metrics = ServingMetrics()
    app.state.semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    app.state.executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=MAX_CONCURRENCY, thread_name_prefix="pipeline"
    )

    # A test (or tests/_drain_app) may inject a ready-made Service; only build
    # one when nothing was supplied.
    injected = getattr(app.state, "service", None)
    if injected is not None:
        state.service = injected
    else:
        _build_service_in_background(app, state)

    # Flip readiness the moment SIGTERM lands, before uvicorn begins its own
    # shutdown, so the endpoint is deregistered while requests still drain.
    # Chained rather than replacing: uvicorn's handler is what actually stops
    # the server.
    previous = None

    def _on_sigterm(signum, frame):        # pragma: no cover - signal path
        state.draining = True
        logger.info("SIGTERM received; readiness now failing, draining")
        if callable(previous):
            previous(signum, frame)

    try:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        # Not on the main thread (TestClient); uvicorn owns signals anyway.
        pass

    try:
        yield
    finally:
        state.draining = True          # also covers SIGINT / programmatic stop
        _log_drain_outcome(state)
        app.state.executor.shutdown(wait=False)
        svc = state.service
        if svc is not None and hasattr(svc, "close"):
            try:
                svc.close()
            except Exception:
                logger.debug("service close failed", exc_info=True)


app = FastAPI(title="IterRAG serving", lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)
install_exception_handlers(app)


def _state() -> LifecycleState:
    return app.state.lifecycle


@app.get("/livez")
async def livez():
    """Process liveness only. Deliberately independent of the Service: a
    liveness probe that fails during model load would get the pod killed in a
    restart loop before it ever finished starting."""
    return {"status": "alive"}


@app.get("/readyz")
async def readyz():
    st = _state()
    body = {"status": st.status(), "ready": st.ready,
            "uptime_s": round(time.monotonic() - st.started_at, 1)}
    if st.ready:
        return body
    return JSONResponse(status_code=503, content=body,
                        headers={"Retry-After": "5"})


@app.get("/healthz")
async def healthz():
    """Alias of /readyz, kept so the existing load test and tooling keep working."""
    return await readyz()


@app.get("/metrics")
async def metrics():
    """Prometheus exposition.

    NOTE: this route previously served the JSON snapshot, which now lives at
    /stats. `/metrics` is what every scraper, the compose prometheus.yml and a
    k8s ServiceMonitor default to, so Prometheus gets the conventional path and
    the JSON keeps a stable home of its own.
    """
    st = _state()
    prom.service_ready.set(1 if st.ready else 0)
    prom.queue_depth.set(st.queued)
    prom.inflight_requests.set(st.inflight)
    prom.orphaned_workers.set(st.orphaned)
    return Response(content=prom.render(), media_type=prom.CONTENT_TYPE)


@app.get("/stats")
async def stats():
    snap = app.state.metrics.snapshot()
    # Cache fill is a memory story, not just a hit-rate story: the sub-query
    # cache holds retrieved document text and is bounded by entry count
    # (SERVE_CACHE_SIZE), not by bytes. Exposing size lets a capacity probe tell
    # model footprint apart from accumulated cache, which RSS alone cannot.
    svc = _state().service
    caches = {}
    for name in ("query_cache", "subquery_cache"):
        c = getattr(svc, name, None)
        if c is not None and hasattr(c, "stats"):
            caches[name] = c.stats()
    if caches:
        snap["caches"] = caches
    snap["request_log"] = (svc.request_log.stats()
                           if svc is not None and hasattr(svc, "request_log") else None)
    return snap


@app.get("/questions")
async def questions():
    """Corpus questions the service can answer — the load test draws from these."""
    svc = _state().service
    return {"questions": getattr(svc, "sample_questions", [])}


@app.post("/query")
async def query(req: QueryRequest):
    st = _state()
    if not st.ready:
        # 503 rather than 500: this is a lifecycle condition and retrying later
        # is the correct client behaviour.
        raise ServiceNotReady(
            "service is draining" if st.draining else f"service is {st.status()}"
        )

    # Counted here, before the acquire, because this is the queue: the window
    # between arriving and getting an execution slot. Under saturation it is
    # where nearly all client-visible latency lives (measured: ~53s of a 61s gap
    # at C=64), and it is what the HPA scales on.
    st.queued += 1
    try:
        await app.state.semaphore.acquire()
    finally:
        st.queued -= 1
    try:                                 # backpressure: cap in-flight requests
        st.inflight += 1
        try:
            # Submitted to the executor directly rather than via
            # loop.run_in_executor, for two reasons that both turned out to be
            # real bugs when measured:
            #
            # 1. run_in_executor does NOT copy the context, so `request_id_var`
            #    read as "-" inside the worker and every request-log record was
            #    unjoinable to its access log line. ctx.run fixes that.
            # 2. wait_for cancels the *asyncio wrapper* on timeout, which fires
            #    its done-callbacks immediately even though the thread runs on.
            #    Tracking orphans off that future reported zero while the pool
            #    was in fact fully occupied. The concurrent.futures.Future below
            #    completes only when the thread actually finishes.
            ctx = contextvars.copy_context()
            # The same deadline the async side enforces, handed to the worker so
            # it stops at a pipeline stage boundary instead of running to
            # completion after the client has already been answered. wait_for
            # bounds what the CLIENT waits; this bounds what the POOL spends.
            # Without it a timed-out request keeps a thread the semaphore has
            # already released — admission granted against capacity that no
            # longer exists (measured: chaos.json, hung-generator scenario).
            deadline = time.monotonic() + TIMEOUT_S
            cfut = app.state.executor.submit(
                ctx.run, st.service.answer, req.question, not req.no_cache,
                deadline,
            )
            fut = asyncio.wrap_future(cfut)
            try:
                resp = await asyncio.wait_for(fut, timeout=TIMEOUT_S)
            except asyncio.CancelledError:
                # Two different events raise this, and they need opposite
                # handling:
                #
                # 1. Client disconnect (not draining). Nobody is waiting for a
                #    response, so re-raise and honour asyncio's cancellation
                #    contract. Counted as cancelled{client_disconnect}, NOT as an
                #    error — a user hitting stop is not a server fault, and
                #    folding it into the error rate would poison CI's gate.
                #
                # 2. Shutdown deadline (draining). Uvicorn cancels outstanding
                #    tasks when --timeout-graceful-shutdown expires.
                #    CancelledError derives from BaseException, so the catch-all
                #    Exception handler never sees it and the client would get a
                #    bare 500 — a 5xx on every rolling restart that overruns its
                #    grace period. Answer 503 instead.
                #
                # Swallowing the cancellation in case 2 is a deliberate contract
                # violation, bounded by the fact that uvicorn is already tearing
                # down and force-exits on its own deadline. Verified by
                # test_request_abandoned_by_grace_period_gets_503_not_500, which
                # asserts the process actually exits.
                if not st.draining:
                    app.state.metrics.record_cancelled("client_disconnect")
                    prom.cancelled_total.labels(reason="client_disconnect").inc()
                    raise
                st.abandoned += 1
                app.state.metrics.record_cancelled("shutdown_deadline")
                prom.cancelled_total.labels(reason="shutdown_deadline").inc()
                # Best-effort: the socket may already be gone, in which case
                # writing this response is a no-op.
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "1"},
                    content={
                        "answer": "", "sources": [],
                        "latency_ms": {"planning": 0, "retrieval": 0,
                                       "reasoning": 0, "synthesis": 0,
                                       "total": 0},
                        "cache_hit": False, "degraded": True,
                    },
                )
            except asyncio.TimeoutError:
                # FIXME(phase-2): 503 + Retry-After is only honest when the
                # deadline blew because we are saturated. At low load an expiry
                # means one slow request, and telling the client "retry shortly"
                # is then false — 504 is the truthful code. Once admission
                # control tracks queue-wait separately from execution time,
                # split on whichever dominated: mostly queued -> 503, mostly
                # executing -> 504. Cannot be done yet; queue-wait is not
                # measured until Phase 2.
                # The worker thread cannot be cancelled — a sync call in a
                # threadpool runs to completion regardless — so it keeps going in
                # the background and still holds its slot. That limitation is
                # real and unfixed; what changed is that the client now gets a
                # 503 it can act on instead of a 200 that claims success.
                app.state.metrics.record_error()
                # The abandoned worker keeps a pool slot the semaphore is about
                # to release, so capacity is silently reduced until it finishes.
                # Track it: a rising orphan count under load is the mechanism
                # that cascades (fewer usable threads -> slower service -> more
                # timeouts), and it is invisible otherwise.
                st.orphaned += 1

                def _orphan_finished(_fut: Any, _st: LifecycleState = st) -> None:
                    _st.orphaned -= 1

                # On the concurrent future, not the asyncio wrapper: the wrapper
                # is already cancelled, so its callbacks would fire now and the
                # gauge would read zero while the thread still holds a slot.
                cfut.add_done_callback(_orphan_finished)
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "1"},
                    content={
                        "answer": "", "sources": [],
                        "latency_ms": {"planning": 0, "retrieval": 0,
                                       "reasoning": 0, "synthesis": 0,
                                       "total": TIMEOUT_S * 1000},
                        "cache_hit": False, "degraded": True,
                    },
                )
        finally:
            st.inflight -= 1
    finally:
        app.state.semaphore.release()

    if st.draining:
        st.drained += 1        # completed after shutdown began, not dropped
    app.state.metrics.record(resp["latency_ms"], resp["cache_hit"])
    prom.observe_stages(resp["latency_ms"])
    # 'query' is the exact-match response cache. The sub-query retrieval cache
    # is a separate tier and is reported from its own stats, not from here.
    prom.observe_cache("query", bool(resp["cache_hit"]))
    cache_hit_var.set(bool(resp["cache_hit"]))
    resp["degraded"] = False
    return resp
