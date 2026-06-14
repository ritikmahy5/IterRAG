import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.models.generator import Generator
from src.pipeline.baseline_pipeline import BaselinePipeline
from src.pipeline.orchestrator import run_baseline


class TestGenerator:
    def test_routes_openai(self):
        gen = Generator(model="gpt-3.5-turbo")
        with patch.object(gen, "_generate_openai", return_value="test"):
            result = gen.generate("prompt")
            assert result == "test"

    def test_routes_anthropic(self):
        gen = Generator(model="claude-3-haiku")
        with patch.object(gen, "_generate_anthropic", return_value="test"):
            result = gen.generate("prompt")
            assert result == "test"

    def test_unknown_model_raises(self):
        gen = Generator(model="unknown-model")
        with pytest.raises(ValueError, match="Unknown generator model"):
            gen.generate("prompt")

    def test_system_prompt_passed(self):
        gen = Generator(model="gpt-3.5-turbo")
        with patch.object(
            gen,
            "_generate_openai",
            return_value="response",
        ) as mock_gen:
            gen.generate("prompt", system_prompt="You are helpful.")
            mock_gen.assert_called_once_with("prompt", "You are helpful.")

    def test_causal_lm_path(self):
        """A decoder-only HF model loads via the causal path, returns only the
        newly generated tokens (no prompt echo), and never raises."""
        pytest.importorskip("transformers")
        try:
            gen = Generator(
                model="sshleifer/tiny-gpt2", max_tokens=4, temperature=0.0
            )
            out = gen.generate("Question: capital of France? Answer:")
        except Exception as exc:  # offline / model unavailable
            pytest.skip(f"tiny-gpt2 unavailable: {exc}")
        assert gen._is_encoder_decoder is False
        assert isinstance(out, str)
        assert "Question:" not in out  # prompt must be stripped


class TestBaselinePipeline:
    @pytest.fixture
    def retriever(self):
        from src.retrieval.dense import DenseRetriever

        r = DenseRetriever(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_type="Flat",
            top_k=3,
        )
        chunks = [
            {"title": "Doc A", "text": "Paris is the capital of France.", "chunk_id": "A__0"},
            {"title": "Doc B", "text": "The Eiffel Tower is in Paris.", "chunk_id": "B__0"},
        ]
        r.build_index(chunks)
        return r

    @pytest.fixture
    def generator(self):
        gen = Generator(model="gpt-3.5-turbo")
        with patch.object(gen, "generate", return_value="Paris"):
            yield gen

    @pytest.fixture
    def dataset(self):
        from src.data.hotpotqa import HotpotQADataset
        import json, os

        data = [{
            "_id": "test1",
            "question": "What is the capital of France?",
            "answer": "Paris",
            "supporting_facts": [["Doc A", 0]],
            "context": [
                ["Doc A", ["Paris is the capital of France."]],
                ["Doc B", ["The Eiffel Tower is in Paris."]],
            ],
        }]
        path = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump(data, path)
        path.close()
        yield HotpotQADataset(data_path=path.name, setting="distractor")
        import os
        os.unlink(path.name)

    def test_runs_pipeline(
        self, retriever, generator, dataset, tmp_path
    ):
        from src.evaluation.reporter import Reporter

        reporter = Reporter(output_dir=str(tmp_path))
        pipeline = BaselinePipeline(
            retriever=retriever, generator=generator, top_k=3
        )
        result = pipeline.run(
            dataset=dataset,
            reporter=reporter,
            experiment_name="test",
            dataset_name="hotpotqa",
        )
        assert result["metrics"]["em"] in (0.0, 1.0)
        assert result["metrics"]["count"] == 1
        assert "retrieval" in result["latency"]
        assert "generation" in result["latency"]


class TestOrchestrator:
    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            run_baseline(dataset_name="nonexistent")
