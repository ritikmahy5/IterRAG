import json
import os
import tempfile
from unittest.mock import patch

import pytest

from src.models.planner import PlanStep


class TestIterRAGPipeline:
    @pytest.fixture
    def sample_data(self):
        return [{
            "_id": "p1",
            "question": "Who wrote 1984 and where was the author born?",
            "answer": "George Orwell, Motihari",
            "supporting_facts": [["1984 (novel)", 0], ["George Orwell", 2]],
            "context": [
                ["1984 (novel)", ["1984 is a novel.", "Written by George Orwell."]],
                ["George Orwell", ["Born in Motihari, India.", "Author and journalist."]],
            ],
        }]

    @pytest.fixture
    def mock_planner(self):
        planner = type("MockPlanner", (), {})()
        planner.generate_plan = lambda _: (
            "<SUBQ> What is 1984? <RET> dense <FUSION> 0.7 </S>"
            "<SUBQ> Who wrote it? <RET> sparse <FUSION> 0.3 </S>"
        )
        planner.parse_plan = lambda _: [
            PlanStep("What is 1984?", "dense", 0.7),
            PlanStep("Who wrote it?", "sparse", 0.3),
        ]
        return planner

    @pytest.fixture
    def mock_retriever(self):
        class MockRetriever:
            def search(self, query):
                return [
                    {"title": "1984 (novel)", "text": "1984 is a novel by George Orwell.", "chunk_id": "A__0", "score": 0.9},
                    {"title": "George Orwell", "text": "George Orwell was born in India.", "chunk_id": "B__0", "score": 0.8},
                ]
        return MockRetriever()

    @pytest.fixture
    def mock_generator(self):
        gen = type("MockGen", (), {})()
        gen.generate = lambda prompt, system_prompt=None: "George Orwell, Motihari"
        gen.telemetry = lambda: {}
        return gen

    @pytest.fixture
    def mock_reporter(self, tmp_path):
        from src.evaluation.reporter import Reporter
        return Reporter(output_dir=str(tmp_path))

    @pytest.fixture
    def dataset(self, sample_data):
        from src.data.hotpotqa import HotpotQADataset
        path = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump(sample_data, path)
        path.close()
        yield HotpotQADataset(data_path=path.name, setting="distractor")
        os.unlink(path.name)

    def test_iterrag_pipeline_runs(
        self, mock_planner, mock_retriever, mock_generator,
        mock_reporter, dataset,
    ):
        from src.pipeline.iterrag_pipeline import IterRAGPipeline

        pipeline = IterRAGPipeline(
            planner=mock_planner,
            retriever=mock_retriever,
            generator=mock_generator,
            max_plan_steps=5,
        )

        result = pipeline.run(
            dataset=dataset,
            reporter=mock_reporter,
            experiment_name="test_iterrag",
            dataset_name="hotpotqa",
        )

        assert result["metrics"]["count"] == 1
        assert result["predictions"][0] == "George Orwell, Motihari"
        assert "planning" in result["latency"]

    def test_iterrag_em_perfect_on_mocked_output(
        self, mock_planner, mock_retriever, mock_generator,
        mock_reporter, dataset,
    ):
        from src.pipeline.iterrag_pipeline import IterRAGPipeline

        pipeline = IterRAGPipeline(
            planner=mock_planner,
            retriever=mock_retriever,
            generator=mock_generator,
        )

        result = pipeline.run(
            dataset=dataset,
            reporter=mock_reporter,
            experiment_name="test_em",
            dataset_name="hotpotqa",
        )

        assert result["metrics"]["em"] == 1.0
        assert result["metrics"]["f1"] == 1.0
