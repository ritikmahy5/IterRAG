import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class SparseRetriever:
    def __init__(
        self,
        bm25_k1: float = 0.9,
        bm25_b: float = 0.4,
        top_k: int = 50,
    ):
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.top_k = top_k
        self.searcher = None
        self.doc_metadata: List[Dict[str, str]] = []

    def build_index(
        self,
        chunks: List[Dict[str, str]],
        index_dir: Optional[str] = None,
    ):
        self.doc_metadata = [
            {"title": c["title"], "chunk_id": c["chunk_id"]}
            for c in chunks
        ]

        tmpdir = tempfile.mkdtemp() if index_dir is None else index_dir
        index_path = Path(tmpdir)
        index_path.mkdir(parents=True, exist_ok=True)

        jsonl_path = index_path / "corpus.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(chunks):
                doc = {"id": str(i), "contents": chunk["text"]}
                f.write(json.dumps(doc) + "\n")

        try:
            from pyserini.search.lucene import LuceneSearcher
            self.searcher = LuceneSearcher(str(index_path))
            self.searcher.set_bm25(self.bm25_k1, self.bm25_b)
        except ImportError:
            raise ImportError(
                "Pyserini is required for sparse retrieval. "
                "Install with: pip install pyserini"
            )

        if index_dir is None:
            self._tmpdir = tmpdir

    def search(
        self, query: str
    ) -> Tuple[List[float], List[int], List[Dict[str, str]]]:
        if self.searcher is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        hits = self.searcher.search(query, k=self.top_k)
        scores = [hit.score for hit in hits]
        indices = [int(hit.docid) for hit in hits]
        results = [
            self.doc_metadata[idx]
            for idx in indices
            if idx < len(self.doc_metadata)
        ]
        return scores, indices, results

    def load_index(self, index_dir: str, metadata: List[Dict[str, str]]):
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(str(index_dir))
        self.searcher.set_bm25(self.bm25_k1, self.bm25_b)
        self.doc_metadata = metadata
