"""Serving-layer tests. Commit 1: strict single-query parity vs the batch path.

More tests (cache hit/miss, /query schema, concurrency safety) are added with the
serving package.
"""
import json
import os
import tempfile

import pytest

from src.models.planner import PlanStep


@pytest.fixture
def dataset():
    from src.data.hotpotqa import HotpotQADataset
    data = [{
        "_id": "p1",
        "question": "Who wrote 1984 and where was the author born?",
        "answer": "George Orwell, Motihari",
        "supporting_facts": [["1984 (novel)", 0], ["George Orwell", 2]],
        "context": [
            ["1984 (novel)", ["1984 is a novel.", "Written by George Orwell."]],
            ["George Orwell", ["Born in Motihari, India.", "Author and journalist."]],
        ],
    }]
    path = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(data, path)
    path.close()
    yield HotpotQADataset(data_path=path.name, setting="distractor")
    os.unlink(path.name)


def _pipeline():
    """IterRAGPipeline with mocks whose generator output DEPENDS on the prompt, so
    answer_one and batch run() only agree if they build byte-identical prompts."""
    from src.pipeline.iterrag_pipeline import IterRAGPipeline

    planner = type("P", (), {})()
    planner.generate_plan = lambda _q: "plan"
    planner.parse_plan = lambda _p: [
        PlanStep("What is 1984?", "dense", 0.7),
        PlanStep("Who wrote it?", "sparse", 0.3),
    ]

    class Retriever:
        def search(self, query):
            return [
                {"title": "1984 (novel)", "text": "1984 is a novel by George Orwell.", "chunk_id": "A__0", "score": 0.9},
                {"title": "George Orwell", "text": "George Orwell was born in India.", "chunk_id": "B__0", "score": 0.8},
            ]

    gen = type("G", (), {})()
    # Deterministic function of the exact prompt → sensitive to any prompt drift.
    gen.generate = lambda prompt, system_prompt=None: f"ANS::{len(prompt)}::{prompt.strip()[-32:]}"
    gen.telemetry = lambda: {}
    return IterRAGPipeline(planner=planner, retriever=Retriever(), generator=gen, max_plan_steps=5)


def test_answer_one_parity_with_batch_run(dataset, tmp_path):
    from src.evaluation.reporter import Reporter
    pipeline = _pipeline()

    batch = pipeline.run(
        dataset=dataset, reporter=Reporter(output_dir=str(tmp_path)),
        experiment_name="parity", dataset_name="hotpotqa",
    )
    single = pipeline.answer_one(dataset[0]["question"])

    # Strict, deterministic: the extracted single-query path must produce the exact
    # same answer as the batch loop (identical prompt construction).
    assert single["answer"] == batch["predictions"][0]


def test_answer_one_return_shape(dataset):
    pipeline = _pipeline()
    out = pipeline.answer_one(dataset[0]["question"])

    assert set(out) == {"answer", "retrieved_ids", "sources", "latency_ms"}
    assert set(out["latency_ms"]) == {"planning", "retrieval", "reasoning", "synthesis", "total"}
    # aggregate path: reasoning stage is unused
    assert out["latency_ms"]["reasoning"] == 0.0
    assert out["latency_ms"]["total"] >= out["latency_ms"]["synthesis"]
    assert out["retrieved_ids"] == ["A__0", "B__0"]
    assert out["sources"] and set(out["sources"][0]) == {"title", "chunk_id", "text", "score"}


# ---------------------------------------------------------------------------
# Cache mechanics
# ---------------------------------------------------------------------------
def test_ttlcache_hit_miss_ttl_and_evict():
    import time as _t
    from src.serving.cache import TTLCache

    c = TTLCache(max_size=2, ttl_s=0.2)
    assert c.get("a") is None                    # miss
    c.put("a", 1)
    assert c.get("a") == 1                        # hit
    c.put("b", 2); c.put("c", 3)                  # evict LRU ("a")
    assert c.get("a") is None
    _t.sleep(0.25)
    assert c.get("b") is None                     # expired by TTL
    s = c.stats()
    assert s["hits"] >= 1 and s["misses"] >= 1


# ---------------------------------------------------------------------------
# Thread-safe metrics reconciliation (review #6 / concurrency safety)
# ---------------------------------------------------------------------------
def test_serving_metrics_concurrent_records_reconcile():
    import threading
    from src.serving.metrics import ServingMetrics

    m = ServingMetrics()
    lm = {"planning": 1.0, "retrieval": 2.0, "reasoning": 0.0, "synthesis": 3.0, "total": 6.0}

    def worker():
        for _ in range(500):
            m.record(lm, cache_hit=True)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = m.snapshot()
    assert snap["requests"] == 8 * 500          # no lost updates under the lock
    assert snap["cache_hits"] == 8 * 500
    assert snap["latency_ms"]["synthesis"]["p50"] == 3.0


# ---------------------------------------------------------------------------
# App layer: /query schema, cache_hit, /healthz — with an injected fake Service
# (no models loaded).
# ---------------------------------------------------------------------------
class _FakeService:
    ready = True

    def __init__(self):
        self._seen = set()

    def answer(self, question, use_cache=True):
        hit = use_cache and question in self._seen
        self._seen.add(question)
        return {
            "answer": f"a:{question}",
            "sources": [{"title": "T", "chunk_id": "c0", "text": "x", "score": 0.5}],
            "latency_ms": {"planning": 1.0, "retrieval": 2.0, "reasoning": 0.0,
                           "synthesis": 3.0, "total": 6.0},
            "cache_hit": hit,
        }


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.serving import app as app_module

    app_module.app.state.service = _FakeService()   # skip real model build in lifespan
    with TestClient(app_module.app) as c:
        yield c


def test_query_endpoint_schema(client):
    r = client.post("/query", json={"question": "who wrote 1984?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"answer", "sources", "latency_ms", "cache_hit", "degraded"}
    assert set(body["latency_ms"]) == {"planning", "retrieval", "reasoning", "synthesis", "total"}
    assert body["sources"][0]["title"] == "T"


def test_query_cache_hit_flag_and_metrics(client):
    client.post("/query", json={"question": "same q"})
    r2 = client.post("/query", json={"question": "same q"})
    assert r2.json()["cache_hit"] is True

    m = client.get("/metrics").json()
    assert m["requests"] == 2
    assert m["cache_hits"] == 1
    assert m["cache_hit_rate"] == 0.5


def test_healthz(client):
    assert client.get("/healthz").json()["ready"] is True
