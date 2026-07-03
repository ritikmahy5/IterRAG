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
