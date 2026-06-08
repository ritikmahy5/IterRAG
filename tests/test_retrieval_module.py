import numpy as np
import pytest
import torch

from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseRetriever


CHUNKS = [
    {"title": "Doc A", "text": "Paris is the capital of France.", "chunk_id": "A__0"},
    {"title": "Doc B", "text": "The Louvre is in Paris.", "chunk_id": "B__0"},
    {"title": "Doc C", "text": "Tokyo is the capital of Japan.", "chunk_id": "C__0"},
    {"title": "Doc D", "text": "Mount Fuji is near Tokyo.", "chunk_id": "D__0"},
    {"title": "Doc E", "text": "The Seine river flows through Paris.", "chunk_id": "E__0"},
]


class TestDenseRetriever:
    def test_build_and_search(self):
        retriever = DenseRetriever(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_type="Flat",
            top_k=3,
        )
        retriever.build_index(CHUNKS)
        scores, indices, results = retriever.search("capital of France")
        assert len(results) <= 3
        assert len(results) > 0
        assert all(isinstance(r["chunk_id"], str) for r in results)

    def test_search_results_preserve_text(self):
        retriever = DenseRetriever(index_type="Flat", top_k=3)
        retriever.build_index(CHUNKS)
        _, _, results = retriever.search("capital of France")
        assert all(r.get("text") for r in results), (
            "DenseRetriever results must carry non-empty text content"
        )

    def test_search_before_build_raises(self):
        retriever = DenseRetriever()
        with pytest.raises(RuntimeError, match="not built"):
            retriever.search("test")

    def test_top_k_respected(self):
        retriever = DenseRetriever(index_type="Flat", top_k=2)
        retriever.build_index(CHUNKS)
        _, _, results = retriever.search("test")
        assert len(results) == 2


class TestSparseRetriever:
    def test_build_and_search(self):
        retriever = SparseRetriever(top_k=3)
        retriever.build_index(CHUNKS)
        scores, indices, results = retriever.search("capital France")
        assert len(results) <= 3

    def test_search_results_preserve_text(self):
        retriever = SparseRetriever(top_k=3)
        retriever.build_index(CHUNKS)
        _, _, results = retriever.search("capital France")
        assert all(r.get("text") for r in results), (
            "SparseRetriever results must carry non-empty text content"
        )

    def test_top_k_respected(self):
        retriever = SparseRetriever(top_k=2)
        retriever.build_index(CHUNKS)
        _, _, results = retriever.search("Paris")
        assert len(results) == 2


class TestHybridRetriever:
    @pytest.fixture
    def dense(self):
        retriever = DenseRetriever(index_type="Flat", top_k=10)
        retriever.build_index(CHUNKS)
        return retriever

    @pytest.fixture
    def sparse(self):
        retriever = SparseRetriever(top_k=10)
        retriever.build_index(CHUNKS)
        return retriever

    def test_rrf_fusion(self, dense, sparse):
        hybrid = HybridRetriever(
            dense=dense,
            sparse=sparse,
            fusion_type="rrf",
            final_top_k=5,
        )
        results = hybrid.search("capital France")
        assert len(results) <= 5
        assert len(results) > 0
        assert all("score" in r for r in results)
        assert all("chunk_id" in r for r in results)

    def test_linear_fusion(self, dense, sparse):
        hybrid = HybridRetriever(
            dense=dense,
            sparse=sparse,
            fusion_type="linear",
            final_top_k=3,
        )
        results = hybrid.search("Paris capital")
        assert len(results) <= 3

    def test_learned_fusion(self, dense, sparse):
        from src.models.fusion import FusionMLP

        fusion_model = FusionMLP(hidden_dim=16)
        hybrid = HybridRetriever(
            dense=dense,
            sparse=sparse,
            fusion_type="learned",
            fusion_model=fusion_model,
            final_top_k=3,
        )
        results = hybrid.search("Paris")
        assert len(results) <= 3
        assert all("score" in r for r in results)

    def test_learned_fusion_requires_model(self, dense, sparse):
        hybrid = HybridRetriever(
            dense=dense, sparse=sparse, fusion_type="learned"
        )
        with pytest.raises(RuntimeError, match="fusion_model"):
            hybrid.search("test")

    def test_rrf_deduplicates(self, dense, sparse):
        hybrid = HybridRetriever(
            dense=dense,
            sparse=sparse,
            fusion_type="rrf",
            final_top_k=10,
        )
        results = hybrid.search("Paris")
        chunk_ids = [r["chunk_id"] for r in results]
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_empty_corpus_search(self):
        dense = DenseRetriever(index_type="Flat")
        dense.build_index([])
        sparse = SparseRetriever()
        sparse.build_index([])
        hybrid = HybridRetriever(
            dense=dense, sparse=sparse, fusion_type="rrf"
        )
        results = hybrid.search("test")
        assert len(results) == 0


class TestIndexing:
    def test_dataset_registry(self):
        from src.retrieval.indexing import DATASET_REGISTRY

        assert "hotpotqa" in DATASET_REGISTRY
        assert "2wikimultihop" in DATASET_REGISTRY

    def test_build_indexes_unknown_dataset(self):
        from src.retrieval.indexing import build_indexes

        with pytest.raises(ValueError, match="Unknown dataset"):
            build_indexes(dataset_name="unknown", data_path="fake.json")
