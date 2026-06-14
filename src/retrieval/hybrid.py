import logging
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch

from src.models.fusion import FusionMLP
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        fusion_type: Literal["learned", "rrf", "linear", "dense"] = "rrf",
        fusion_model: Optional[FusionMLP] = None,
        rrf_k: int = 60,
        final_top_k: int = 10,
    ):
        self.dense = dense
        self.sparse = sparse
        self.fusion_type = fusion_type
        self.fusion_model = fusion_model
        self.rrf_k = rrf_k
        self.final_top_k = final_top_k

    def search(
        self, query: str
    ) -> List[Dict[str, object]]:
        dense_scores, _, dense_results = self.dense.search(query)
        sparse_scores, _, sparse_results = self.sparse.search(query)

        if self.fusion_type == "rrf":
            return self._fuse_rrf(
                dense_scores, dense_results,
                sparse_scores, sparse_results,
            )
        elif self.fusion_type == "learned":
            return self._fuse_learned(
                dense_scores, dense_results,
                sparse_scores, sparse_results,
            )
        elif self.fusion_type == "linear":
            return self._fuse_linear(
                dense_scores, dense_results,
                sparse_scores, sparse_results,
            )
        elif self.fusion_type == "dense":
            # Dense-only ablation: ignore the sparse arm entirely.
            return [
                {**r, "score": float(s)}
                for s, r in zip(dense_scores, dense_results)
            ][: self.final_top_k]
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

    def _fuse_rrf(
        self,
        dense_scores: np.ndarray,
        dense_results: List[Dict],
        sparse_scores: list,
        sparse_results: List[Dict],
    ) -> List[Dict[str, object]]:
        chunk_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict] = {}

        for rank, (score, result) in enumerate(
            zip(dense_scores, dense_results)
        ):
            cid = result["chunk_id"]
            chunk_scores[cid] = chunk_scores.get(cid, 0) + 1.0 / (
                self.rrf_k + rank + 1
            )
            chunk_data[cid] = result

        for rank, (score, result) in enumerate(
            zip(sparse_scores, sparse_results)
        ):
            cid = result["chunk_id"]
            chunk_scores[cid] = chunk_scores.get(cid, 0) + 1.0 / (
                self.rrf_k + rank + 1
            )
            chunk_data[cid] = result

        sorted_chunks = sorted(
            chunk_scores.items(), key=lambda x: x[1], reverse=True
        )
        return [
            {**chunk_data[cid], "score": score}
            for cid, score in sorted_chunks[: self.final_top_k]
        ]

    def _fuse_learned(
        self,
        dense_scores: np.ndarray,
        dense_results: List[Dict],
        sparse_scores: list,
        sparse_results: List[Dict],
    ) -> List[Dict[str, object]]:
        if self.fusion_model is None:
            raise RuntimeError(
                "fusion_model required for learned fusion"
            )

        all_dense = dict(zip(
            (r["chunk_id"] for r in dense_results),
            dense_scores,
        ))
        all_sparse = dict(zip(
            (r["chunk_id"] for r in sparse_results),
            sparse_scores,
        ))
        all_data = {
            r["chunk_id"]: r
            for r in dense_results + sparse_results
        }

        dense_max = max(all_dense.values()) if all_dense else 1.0
        sparse_max = max(all_sparse.values()) if all_sparse else 1.0

        all_ids = list(all_data.keys())
        scores_norm = []
        for cid in all_ids:
            d = all_dense.get(cid, 0.0) / (dense_max or 1.0)
            s = all_sparse.get(cid, 0.0) / (sparse_max or 1.0)
            scores_norm.append([d, s])

        device = next(self.fusion_model.parameters()).device
        with torch.no_grad():
            scores_tensor = torch.tensor(
                scores_norm, dtype=torch.float32, device=device
            )
            fused = self.fusion_model(scores_tensor).squeeze(-1).cpu().numpy()

        ranked = sorted(
            zip(all_ids, fused), key=lambda x: x[1], reverse=True
        )
        return [
            {**all_data[cid], "score": float(score)}
            for cid, score in ranked[: self.final_top_k]
        ]

    def _fuse_linear(
        self,
        dense_scores: np.ndarray,
        dense_results: List[Dict],
        sparse_scores: list,
        sparse_results: List[Dict],
    ) -> List[Dict[str, object]]:
        dense_max = max(dense_scores) if len(dense_scores) > 0 else 1.0
        sparse_max = max(sparse_scores) if len(sparse_scores) > 0 else 1.0

        chunk_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict] = {}

        for score, result in zip(dense_scores, dense_results):
            cid = result["chunk_id"]
            chunk_scores[cid] = score / (dense_max or 1.0)
            chunk_data[cid] = result

        for score, result in zip(sparse_scores, sparse_results):
            cid = result["chunk_id"]
            chunk_scores[cid] = chunk_scores.get(cid, 0) + score / (
                sparse_max or 1.0
            )
            chunk_data[cid] = result

        sorted_chunks = sorted(
            chunk_scores.items(), key=lambda x: x[1], reverse=True
        )
        return [
            {**chunk_data[cid], "score": score}
            for cid, score in sorted_chunks[: self.final_top_k]
        ]
