from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_type: str = "IVF",
        nlist: int = 1024,
        nprobe: int = 32,
        top_k: int = 50,
    ):
        self.embedding_model_name = embedding_model
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.top_k = top_k
        self.model = SentenceTransformer(embedding_model)
        self.index: Optional[faiss.Index] = None
        self._is_built = False
        self.doc_metadata: List[Dict[str, str]] = []

    def build_index(
        self,
        chunks: List[Dict[str, str]],
        save_dir: Optional[str] = None,
    ):
        texts = [chunk["text"] for chunk in chunks]
        self.doc_metadata = [
            {"title": c["title"], "chunk_id": c["chunk_id"], "text": c["text"]}
            for c in chunks
        ]

        if not chunks:
            self._is_built = True
            return

        embeddings = self.model.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        )
        dim = embeddings.shape[1]

        if self.index_type == "IVF":
            quantizer = faiss.IndexFlatIP(dim)
            self.index = faiss.IndexIVFFlat(
                quantizer, dim, min(self.nlist, len(embeddings))
            )
            self.index.train(embeddings)
        elif self.index_type == "Flat":
            self.index = faiss.IndexFlatIP(dim)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        self.index.add(embeddings)
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe

        if save_dir:
            save_path = Path(save_dir) / "faiss.index"
            faiss.write_index(self.index, str(save_path))

        self._is_built = True

    def search(
        self, query: str
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, str]]]:
        if not self._is_built:
            raise RuntimeError("Index not built. Call build_index() first.")
        if self.index is None or self.index.ntotal == 0:
            return np.array([]), np.array([], dtype=np.int64), []

        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        )
        k = min(self.top_k, self.index.ntotal)
        scores, indices = self.index.search(query_embedding, k)
        valid = indices[0] >= 0
        results = [
            self.doc_metadata[idx] for idx in indices[0][valid]
        ]
        return scores[0][valid], indices[0][valid], results

    def load_index(self, index_path: str, metadata: List[Dict[str, str]]):
        self.index = faiss.read_index(str(index_path))
        self.doc_metadata = metadata
        self._is_built = True
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe
