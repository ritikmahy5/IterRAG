import json
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from pyserini.search.lucene import LuceneSearcher
    LUCENE_AVAILABLE = True
except (ImportError, SystemError):
    LUCENE_AVAILABLE = False
    logger.warning(
        "Pyserini/Lucene not available (JVM required). "
        "Falling back to sklearn TF-IDF."
    )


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
        self.vectorizer = None
        self.tfidf_matrix = None
        self._is_built = False
        self.doc_metadata: List[Dict[str, str]] = []
        self._use_lucene = LUCENE_AVAILABLE

    def build_index(
        self,
        chunks: List[Dict[str, str]],
        index_dir: Optional[str] = None,
    ):
        self.doc_metadata = [
            {"title": c["title"], "chunk_id": c["chunk_id"], "text": c["text"]}
            for c in chunks
        ]

        if not chunks:
            self._is_built = True
            return

        self._texts = [chunk["text"] for chunk in chunks]

        if self._use_lucene:
            self._build_lucene_index(index_dir)
        else:
            self._build_tfidf_index()

        self._is_built = True

    def _build_lucene_index(self, index_dir: Optional[str] = None):
        tmpdir = tempfile.mkdtemp() if index_dir is None else index_dir
        index_path = Path(tmpdir)
        index_path.mkdir(parents=True, exist_ok=True)

        jsonl_path = index_path / "corpus.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(self._texts):
                doc = {"id": str(i), "contents": chunk}
                f.write(json.dumps(doc) + "\n")

        self.searcher = LuceneSearcher(str(index_path))
        self.searcher.set_bm25(self.bm25_k1, self.bm25_b)

        if index_dir is None:
            self._tmpdir = tmpdir

    def _build_tfidf_index(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            max_features=10000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self._texts)

    def search(
        self, query: str
    ) -> Tuple[List[float], List[int], List[Dict[str, str]]]:
        if not self._is_built:
            raise RuntimeError("Index not built. Call build_index() first.")
        if self.searcher is None and self.vectorizer is None:
            return [], [], []

        if self._use_lucene:
            return self._search_lucene(query)
        return self._search_tfidf(query)

    def _search_lucene(
        self, query: str
    ) -> Tuple[List[float], List[int], List[Dict[str, str]]]:
        hits = self.searcher.search(query, k=self.top_k)
        scores = [hit.score for hit in hits]
        indices = [int(hit.docid) for hit in hits]
        results = [
            self.doc_metadata[idx]
            for idx in indices
            if idx < len(self.doc_metadata)
        ]
        return scores, indices, results

    def _search_tfidf(
        self, query: str
    ) -> Tuple[List[float], List[int], List[Dict[str, str]]]:
        query_vec = self.vectorizer.transform([query])
        scores = np.asarray(
            (query_vec @ self.tfidf_matrix.T).todense()
        ).flatten()

        top_indices = np.argsort(scores)[::-1][: self.top_k]
        results = [
            self.doc_metadata[i]
            for i in top_indices
            if i < len(self.doc_metadata)
        ]
        return (
            scores[top_indices].tolist(),
            top_indices.tolist(),
            results,
        )

    def load_index(self, index_dir: str, metadata: List[Dict[str, str]]):
        self.doc_metadata = metadata
        self._is_built = True
        if self._use_lucene:
            self.searcher = LuceneSearcher(str(index_dir))
            self.searcher.set_bm25(self.bm25_k1, self.bm25_b)
