"""Service: warm-singleton IterRAG with a single-query `answer()` path.

Builds the corpus index + planner + generator ONCE at init (via the shared
factory, default fusion="rrf"), fires a warmup query so the first real request
isn't a cold-start outlier, and answers single queries with an exact-match query
cache + sub-query retrieval cache. Everything is configurable via env so it runs
locally with a small ungated generator (no cluster).
"""
import logging
import os
import time
from typing import Any

from src.evaluation.metrics import normalize_text
from src.serving.cache import CachingRetriever
from src.serving.obs import request_id_var
from src.serving.rediscache import build_cache
from src.serving.reqlog import RequestLogWriter

logger = logging.getLogger(__name__)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class MockGenerator:
    """Echo generator with a fixed tiny latency — isolates serving overhead
    (queue + cache + retrieval) from real model inference in the load test."""

    def __init__(self, latency_s: float = 0.01):
        self.latency_s = latency_s
        self._calls = 0

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self._calls += 1
        if self.latency_s:
            time.sleep(self.latency_s)
        return "mock-answer"

    def telemetry(self) -> dict[str, int]:
        return {"calls": self._calls}


class ServiceConfig:
    def __init__(self):
        self.generator = _env("SERVE_GENERATOR", "google/flan-t5-base")
        self.planner = _env("SERVE_PLANNER", "checkpoints/planner/final")
        self.dataset = _env("SERVE_DATASET", "hotpotqa")
        self.dev_path = _env("SERVE_DEV_PATH", "data/hotpotqa/hotpot_dev_distractor_v1.json")
        self.corpus_queries = int(_env("SERVE_CORPUS_QUERIES", "50"))
        self.top_k = int(_env("SERVE_TOP_K", "5"))
        self.max_context_chars = int(_env("SERVE_MAX_CONTEXT_CHARS", "4000"))
        self.max_tokens = int(_env("SERVE_MAX_TOKENS", "64"))
        self.fusion = _env("SERVE_FUSION", "rrf")
        self.cache_ttl_s = float(_env("SERVE_CACHE_TTL", "300"))
        # memory|redis. Default memory so nothing new is needed locally or in CI.
        self.cache_backend = _env("SERVE_CACHE_BACKEND", "memory")
        self.redis_url = _env("SERVE_REDIS_URL", "redis://localhost:6379/0")
        self.cache_size = int(_env("SERVE_CACHE_SIZE", "2048"))
        self.warmup = _env("SERVE_WARMUP", "1") == "1"
        # Injectable generator latency. Exists so a chaos test can simulate a
        # hung backend without a separate app module — set it far above
        # SERVE_TIMEOUT_S to exercise the execution-deadline path.
        self.mock_latency_s = float(_env("SERVE_MOCK_LATENCY_S", "0.01"))
        # Micro-batching of the synthesis call (batched-vs-bounded comparison).
        self.batch = _env("SERVE_BATCH", "0") == "1"
        self.batch_max = int(_env("SERVE_BATCH_MAX", "8"))
        self.batch_window_s = float(_env("SERVE_BATCH_WINDOW_MS", "15")) / 1000.0
        self.request_log = _env("SERVE_REQUEST_LOG", "results/serving/requests.jsonl")
        # Open-domain FAISS backend is a documented TODO — flag only, not wired.
        self.opendomain_index = _env("SERVE_OPENDOMAIN_INDEX", "")

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in vars(self)}


class Service:
    def __init__(self, config: ServiceConfig | None = None):
        from src.pipeline.factory import build_iterrag_components
        from src.pipeline.iterrag_pipeline import IterRAGPipeline
        from src.pipeline.orchestrator import DATASET_LOADERS

        self.config = config or ServiceConfig()
        c = self.config
        if c.opendomain_index:
            raise NotImplementedError(
                "Open-domain FAISS serving backend is a documented TODO; unset "
                "SERVE_OPENDOMAIN_INDEX to use the local pooled-corpus backend."
            )

        logger.info("Service init: building warm singletons (%s)...", c.as_dict())
        dataset_cls = DATASET_LOADERS[c.dataset]
        dataset = dataset_cls(data_path=c.dev_path, max_queries=c.corpus_queries)
        # Questions available to the load test / warmup, decoupled from serving.
        self.sample_questions = [dataset[i]["question"] for i in range(len(dataset))]

        gen_override = MockGenerator(c.mock_latency_s) if c.generator == "mock" else None
        components = build_iterrag_components(
            dataset,
            generator_model=c.generator, planner_path=c.planner,
            top_k=c.top_k, max_tokens=c.max_tokens, fusion=c.fusion,
            generator=gen_override,
        )
        # Sub-query retrieval cache wraps the retriever transparently.
        # build_cache returns a plain TTLCache by default and a two-tier
        # L1+Redis cache when SERVE_CACHE_BACKEND=redis — same get/put/stats
        # surface either way, so nothing downstream changes.
        self.subquery_cache = build_cache("subquery", c.cache_size, c.cache_ttl_s)
        retriever = CachingRetriever(components["retriever"], self.subquery_cache)

        # Optionally micro-batch the synthesis generate() across concurrent requests.
        generator = components["generator"]
        self.batcher = None
        if c.batch:
            from src.serving.batching import MicroBatcher
            self.batcher = MicroBatcher(
                generator.generate_batch, max_batch=c.batch_max,
                window_s=c.batch_window_s, telemetry_fn=generator.telemetry,
            )
            generator = self.batcher
            logger.info("Micro-batching ON (max=%d, window=%.3fs)", c.batch_max, c.batch_window_s)

        self.pipeline = IterRAGPipeline(
            planner=components["planner"], retriever=retriever,
            generator=generator,
            max_plan_steps=5, max_context_chars=c.max_context_chars,
        )
        self.query_cache = build_cache("query", c.cache_size, c.cache_ttl_s)
        # One writer thread owns the file handle; request threads only enqueue.
        # Previously every request opened, wrote and closed the same path from
        # whichever worker thread served it, with no lock.
        self.request_log = RequestLogWriter(c.request_log)
        self.ready = False

        if c.warmup and self.sample_questions:
            logger.info("Warmup query (avoids cold-start p99 outlier)...")
            self.pipeline.answer_one(self.sample_questions[0])
        self.ready = True
        logger.info("Service ready.")

    def answer(self, question: str, use_cache: bool = True,
               deadline: float | None = None) -> dict[str, Any]:
        """Single-query path with exact-match query cache. Returns
        {answer, sources, latency_ms, cache_hit}. `use_cache=False` forces compute
        (used by the load test's cold-cache measurement).

        `deadline` is a time.monotonic() timestamp passed down to the pipeline,
        which abandons at the next stage boundary once it passes. Without it a
        timed-out request runs to completion in its worker thread while the
        semaphore has already released its slot — admission granted against
        capacity that no longer exists."""
        t0 = time.perf_counter()
        key = normalize_text(question)
        cached = self.query_cache.get(key) if use_cache else None
        if cached is not None:
            resp = dict(cached)
            resp["cache_hit"] = True
            # A cache hit does no planning/retrieval/synthesis — report the true
            # (near-zero) lookup cost so warm-cache /metrics reflects the fast path.
            lookup_ms = round((time.perf_counter() - t0) * 1000, 3)
            resp["latency_ms"] = {"planning": 0.0, "retrieval": 0.0, "reasoning": 0.0,
                                  "synthesis": 0.0, "total": lookup_ms}
            self._log(question, resp)
            return resp

        out = self.pipeline.answer_one(question, deadline=deadline)
        resp = {
            "answer": out["answer"],
            "sources": out["sources"],
            "latency_ms": out["latency_ms"],
            "cache_hit": False,
        }
        # Cache a copy without the mutable cache_hit flag (skip when bypassing
        # cache, so cold-cache load tests stay cold).
        if use_cache:
            self.query_cache.put(key, {k: resp[k] for k in ("answer", "sources", "latency_ms")})
        self._log(question, resp)
        return resp

    def _log(self, question: str, resp: dict[str, Any]) -> None:
        # Non-blocking enqueue; drops rather than adding latency if the writer
        # falls behind. Carries the request id so the JSONL and the structured
        # logs can be joined.
        self.request_log.write({
            "ts": time.time(),
            "request_id": request_id_var.get(),
            "q": question[:200],
            "cache_hit": resp["cache_hit"],
            "latency_ms": resp["latency_ms"],
        })

    def close(self) -> None:
        """Flush the request log. Called from the app's drain path."""
        self.request_log.close()
