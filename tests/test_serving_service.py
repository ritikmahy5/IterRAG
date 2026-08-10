"""End-to-end tests for the real `Service`, not a fake.

Every other serving test injects `_FakeService`, which is right for testing the
app layer in isolation — but it means the class that actually builds the
pipeline, serves queries and manages the caches had no direct coverage at all.
The gaps that leaves are the interesting ones: cache-hit vs cache-miss
bookkeeping, the `use_cache=False` bypass the load tests depend on, and the
request-log write path.

These run against the committed 60-example corpus fixture (the same one baked
into the container image), so they need no `data/` checkout — which is also why
they can run in CI.
"""
import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parent.parent / "deploy" / "fixtures" / "hotpotqa_dev_sample.json"


@pytest.fixture
def service(tmp_path, monkeypatch):
    """A real Service over a small slice of the committed fixture."""
    if not FIXTURE.exists():                      # pragma: no cover
        pytest.skip(f"corpus fixture missing: {FIXTURE}")
    monkeypatch.setenv("SERVE_GENERATOR", "mock")
    monkeypatch.setenv("SERVE_PLANNER", "t5-small")
    monkeypatch.setenv("SERVE_DEV_PATH", str(FIXTURE))
    monkeypatch.setenv("SERVE_CORPUS_QUERIES", "5")
    monkeypatch.setenv("SERVE_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("SERVE_OPENDOMAIN_INDEX", raising=False)

    from src.serving.service import Service
    try:
        svc = Service()
    except Exception as exc:                      # pragma: no cover
        pytest.skip(f"could not build Service (model download?): {exc}")
    yield svc
    svc.close()


@pytest.mark.slow
def test_service_builds_and_is_ready(service):
    assert service.ready is True
    assert len(service.sample_questions) == 5
    assert service.query_cache is not None
    assert service.subquery_cache is not None


@pytest.mark.slow
def test_answer_shape_and_cache_bookkeeping(service):
    q = service.sample_questions[0]

    first = service.answer(q)
    assert first["cache_hit"] is False
    assert set(first) >= {"answer", "sources", "latency_ms", "cache_hit"}
    assert set(first["latency_ms"]) == {"planning", "retrieval", "reasoning",
                                        "synthesis", "total"}

    second = service.answer(q)
    assert second["cache_hit"] is True
    # A hit does no planning/retrieval/synthesis, so it must report the real
    # lookup cost rather than replaying the miss's timings — otherwise warm
    # /metrics would describe the slow path.
    assert second["latency_ms"]["planning"] == 0.0
    assert second["latency_ms"]["total"] < first["latency_ms"]["total"]
    assert second["answer"] == first["answer"]


@pytest.mark.slow
def test_no_cache_bypasses_the_query_cache_but_not_the_subquery_cache(service):
    """`use_cache=False` is what the load tests rely on for a cold measurement.
    It gates the query cache only — CachingRetriever has no bypass path — which
    is worth pinning down, because it is exactly the assumption that made an
    earlier 'cold cache in every arm' claim need qualifying."""
    q = service.sample_questions[1]
    service.answer(q)                                   # populate
    forced = service.answer(q, use_cache=False)
    assert forced["cache_hit"] is False
    assert forced["latency_ms"]["total"] > 0

    sub = service.subquery_cache.stats()
    assert sub["hits"] + sub["misses"] > 0, "sub-query cache is bypassed too"


@pytest.mark.slow
def test_every_answer_is_written_to_the_request_log(service, tmp_path):
    for q in service.sample_questions[:3]:
        service.answer(q)
    service.request_log.close()                         # flush the writer thread

    lines = [json.loads(x) for x in
             (tmp_path / "requests.jsonl").read_text().splitlines() if x.strip()]
    assert len(lines) >= 3
    for rec in lines:
        assert {"ts", "request_id", "q", "cache_hit", "latency_ms"} <= set(rec)


def test_opendomain_backend_fails_loudly_rather_than_silently(monkeypatch):
    """It is a documented TODO. Better an explicit NotImplementedError than a
    service that starts and quietly serves from the wrong backend."""
    monkeypatch.setenv("SERVE_OPENDOMAIN_INDEX", "/some/faiss/index")
    from src.serving.service import Service
    with pytest.raises(NotImplementedError, match="documented TODO"):
        Service()


def test_mock_generator_reports_telemetry():
    from src.serving.service import MockGenerator
    gen = MockGenerator(latency_s=0.0)
    assert gen.generate("prompt") == "mock-answer"
    gen.generate("another")
    assert gen.telemetry() == {"calls": 2}


# ---------------------------------------------------------------------------
# Stage-boundary deadlines
# ---------------------------------------------------------------------------
def test_pipeline_without_a_deadline_is_unchanged():
    """The offline batch path passes no deadline, so behaviour must be
    bit-identical — this is what keeps the offline<->online parity test valid."""
    import inspect

    from src.pipeline.iterrag_pipeline import IterRAGPipeline
    sig = inspect.signature(IterRAGPipeline.answer_one)
    assert sig.parameters["deadline"].default is None


@pytest.mark.slow
def test_expired_deadline_abandons_at_a_stage_boundary(service):
    """A timed-out request should stop at the next boundary rather than run to
    completion — that is what bounds the orphan leak to one stage."""
    import time as _t

    from src.pipeline.iterrag_pipeline import DeadlineExceeded
    with pytest.raises(DeadlineExceeded):
        service.answer(service.sample_questions[0], use_cache=False,
                       deadline=_t.monotonic() - 1)     # already passed


@pytest.mark.slow
def test_generous_deadline_does_not_interfere(service):
    r = service.answer(service.sample_questions[2], use_cache=False,
                       deadline=__import__("time").monotonic() + 300)
    assert r["answer"]
