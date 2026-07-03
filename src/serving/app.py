"""FastAPI app for IterRAG serving.

- POST /query {question} -> {answer, sources, latency_ms:{planning,retrieval,
  reasoning,synthesis,total}, cache_hit}
- GET /healthz, GET /metrics (cumulative counts, cache-hit rate, per-stage
  running p50/p95/p99).

The pipeline is sync + CPU/GPU-bound, so it runs in a bounded ThreadPoolExecutor
(never blocks the event loop) and a semaphore caps in-flight work (backpressure).
A per-request timeout returns a degraded response instead of hanging — note the
underlying worker thread can't be force-killed, so it finishes in the background
(honest limitation, mirrors the repo's graceful-degradation pattern).
"""
import asyncio
import concurrent.futures
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from src.serving.metrics import ServingMetrics

logger = logging.getLogger(__name__)

MAX_CONCURRENCY = int(os.environ.get("SERVE_MAX_CONCURRENCY", "8"))
TIMEOUT_S = float(os.environ.get("SERVE_TIMEOUT_S", "60"))


class QueryRequest(BaseModel):
    question: str
    no_cache: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the warm-singleton Service once, unless a (test) service was injected.
    if getattr(app.state, "service", None) is None:
        from src.serving.service import Service
        app.state.service = Service()
    app.state.metrics = ServingMetrics()
    app.state.semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    app.state.executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENCY)
    yield
    app.state.executor.shutdown(wait=False)


app = FastAPI(title="IterRAG serving", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    svc = getattr(app.state, "service", None)
    ready = bool(svc) and getattr(svc, "ready", False)
    return {"status": "ok" if ready else "starting", "ready": ready}


@app.get("/metrics")
async def metrics():
    return app.state.metrics.snapshot()


@app.get("/questions")
async def questions():
    """Corpus questions the service can answer — the load test draws from these."""
    return {"questions": getattr(app.state.service, "sample_questions", [])}


@app.post("/query")
async def query(req: QueryRequest):
    loop = asyncio.get_running_loop()
    async with app.state.semaphore:  # backpressure: cap in-flight requests
        fut = loop.run_in_executor(
            app.state.executor, app.state.service.answer, req.question, not req.no_cache
        )
        try:
            resp = await asyncio.wait_for(fut, timeout=TIMEOUT_S)
        except asyncio.TimeoutError:
            # Graceful degradation: the worker thread keeps running in the
            # background (sync calls can't be cancelled), but the client gets a
            # bounded-latency degraded response instead of hanging.
            app.state.metrics.record_error()
            return {
                "answer": "", "sources": [],
                "latency_ms": {"planning": 0, "retrieval": 0, "reasoning": 0,
                               "synthesis": 0, "total": TIMEOUT_S * 1000},
                "cache_hit": False, "degraded": True,
            }
    app.state.metrics.record(resp["latency_ms"], resp["cache_hit"])
    resp["degraded"] = False
    return resp
