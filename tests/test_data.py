import json
import os
import tempfile

import pytest

from src.data.dataset import RagDataset
from src.data.hotpotqa import HotpotQADataset
from src.data.preprocessing import TextChunker
from src.data.wiki_multihop import WikiMultihopDataset


@pytest.fixture
def hotpotqa_sample():
    return {
        "_id": "abc123",
        "question": "Who wrote the book 1984?",
        "answer": "George Orwell",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": [["1984 (novel)", 0], ["George Orwell", 1]],
        "context": [
            ["1984 (novel)", ["1984 is a dystopian novel.", "It was published in 1949."]],
            ["George Orwell", ["George Orwell wrote 1984.", "He also wrote Animal Farm."]],
            ["Distractor Doc", ["This is irrelevant.", "Another sentence."]],
        ],
    }


@pytest.fixture
def hotpotqa_file(hotpotqa_sample):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([hotpotqa_sample], f)
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def wiki_multihop_sample():
    return {
        "_id": "xyz789",
        "question": "What is the capital of France?",
        "answer": "Paris",
        "type": "inference",
        "supporting_facts": [["France", 2]],
        "context": [
            ["France", ["France is a country in Europe.", "It borders Germany.", "Its capital is Paris."]],
        ],
    }


@pytest.fixture
def wiki_multihop_file(wiki_multihop_sample):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([wiki_multihop_sample], f)
        path = f.name
    yield path
    os.unlink(path)


class TestHotpotQADataset:
    def test_load_examples(self, hotpotqa_file):
        ds = HotpotQADataset(data_path=hotpotqa_file, setting="distractor")
        assert len(ds) == 1

    def test_getitem(self, hotpotqa_file):
        ds = HotpotQADataset(data_path=hotpotqa_file, setting="distractor")
        item = ds[0]
        assert item["id"] == "abc123"
        assert item["question"] == "Who wrote the book 1984?"
        assert item["answer"] == "George Orwell"
        assert item["type"] == "bridge"
        assert len(item["supporting_facts"]) == 2

    def test_get_context(self, hotpotqa_file):
        ds = HotpotQADataset(data_path=hotpotqa_file, setting="distractor")
        ctx = ds.get_context(0)
        assert len(ctx) == 3
        assert ctx[0]["title"] == "1984 (novel)"
        assert ctx[0]["is_gold"] is True
        assert ctx[2]["title"] == "Distractor Doc"
        assert ctx[2]["is_gold"] is False

    def test_build_corpus_distractor(self, hotpotqa_file):
        ds = HotpotQADataset(data_path=hotpotqa_file, setting="distractor")
        corpus = ds._build_corpus()
        assert "1984 (novel)" in corpus
        assert "Distractor Doc" in corpus
        assert len(corpus["1984 (novel)"]) == 2

    def test_max_queries(self, hotpotqa_file):
        ds = HotpotQADataset(
            data_path=hotpotqa_file, setting="distractor", max_queries=0
        )
        assert len(ds) == 0


class TestWikiMultihopDataset:
    def test_load_examples(self, wiki_multihop_file):
        ds = WikiMultihopDataset(data_path=wiki_multihop_file)
        assert len(ds) == 1

    def test_getitem(self, wiki_multihop_file):
        ds = WikiMultihopDataset(data_path=wiki_multihop_file)
        item = ds[0]
        assert item["question"] == "What is the capital of France?"
        assert item["answer"] == "Paris"
        assert item["type"] == "inference"

    def test_get_context(self, wiki_multihop_file):
        ds = WikiMultihopDataset(data_path=wiki_multihop_file)
        ctx = ds.get_context(0)
        assert len(ctx) == 1
        assert ctx[0]["title"] == "France"
        assert ctx[0]["is_gold"] is True

    def test_build_corpus(self, wiki_multihop_file):
        ds = WikiMultihopDataset(data_path=wiki_multihop_file)
        corpus = ds._build_corpus()
        assert "France" in corpus
        assert len(corpus["France"]) == 3


class TestTextChunker:
    def test_chunk_below_threshold(self):
        chunker = TextChunker(chunk_size=256, chunk_overlap=64)
        corpus = {"Test": ["short sentence"]}
        chunks = chunker.chunk_corpus(corpus)
        assert len(chunks) == 1
        assert chunks[0]["title"] == "Test"
        assert chunks[0]["chunk_id"] == "Test__0"

    def test_chunk_long_text(self):
        chunker = TextChunker(chunk_size=32, chunk_overlap=8)
        long_sentence = "word " * 100
        corpus = {"Doc": [long_sentence]}
        chunks = chunker.chunk_corpus(corpus)
        assert len(chunks) > 1
        assert all(c["title"] == "Doc" for c in chunks)
        assert len(set(c["chunk_id"] for c in chunks)) == len(chunks)

    def test_chunk_empty_corpus(self):
        chunker = TextChunker()
        corpus = {}
        chunks = chunker.chunk_corpus(corpus)
        assert len(chunks) == 0


class TestRagDatasetBase:
    def test_not_implemented(self):
        with pytest.raises(NotImplementedError):
            RagDataset(data_path="nonexistent.json")
