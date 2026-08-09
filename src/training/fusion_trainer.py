import json
import logging
import numpy as np
import torch
from pathlib import Path
from typing import List

from src.models.fusion import FusionMLP
from src.data.hotpotqa import HotpotQADataset
from src.data.preprocessing import TextChunker
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)


def build_fusion_training_data(
    data_path: str,
    output_path: str,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 50,
    max_queries: int = 1000,
) -> str:
    dataset = HotpotQADataset(data_path=data_path, max_queries=max_queries)
    logger.info("Building corpus from %d examples...", len(dataset))
    corpus = dataset._build_corpus()

    chunker = TextChunker(tokenizer_name=embedding_model)
    chunks = chunker.chunk_corpus(corpus)
    logger.info("%d chunks", len(chunks))

    dense = DenseRetriever(embedding_model=embedding_model, index_type="Flat", top_k=top_k)
    dense.build_index(chunks)
    sparse = SparseRetriever(top_k=top_k)
    sparse.build_index(chunks)

    examples: List[dict] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        question = item["question"]
        gold_titles = {title for title, _ in item.get("supporting_facts", [])}

        d_scores, _, d_results = dense.search(question)
        s_scores, _, s_results = sparse.search(question)

        dense_score_map = {r["chunk_id"]: float(s) for r, s in zip(d_results, d_scores)}
        sparse_score_map = {r["chunk_id"]: float(s) for r, s in zip(s_results, s_scores)}

        # Match inference-time normalization (hybrid.py:_fuse_learned): per-query
        # max-scaling on each side. Previously this trainer used global max
        # across the whole training set, producing a train/inference distribution
        # skew that silently degraded the learned fusion's actual ranking quality.
        d_query_max = max(dense_score_map.values()) if dense_score_map else 1.0
        s_query_max = max(sparse_score_map.values()) if sparse_score_map else 1.0
        d_query_max = d_query_max or 1.0
        s_query_max = s_query_max or 1.0

        all_ids = set(dense_score_map.keys()) | set(sparse_score_map.keys())
        for cid in all_ids:
            title = "__".join(cid.split("__")[:-1]) if "__" in cid else cid
            label = 1.0 if title in gold_titles else 0.0
            d = dense_score_map.get(cid, 0.0) / d_query_max
            s = sparse_score_map.get(cid, 0.0) / s_query_max
            examples.append({"dense": d, "sparse": s, "label": label})

        if (idx + 1) % 100 == 0:
            positives = sum(1 for e in examples if e["label"] == 1.0)
            logger.info("Processed %d queries | %d pairs (%d positive)", idx + 1, len(examples), positives)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(examples, f)

    pos = sum(1 for e in examples if e["label"] == 1.0)
    logger.info("Saved %d training pairs (%d positive, %.1f%%) to %s",
                 len(examples), pos, 100 * pos / len(examples), output_path)
    return output_path


def train_fusion_mlp(
    data_path: str,
    output_path: str = "checkpoints/fusion/fusion_mlp.pt",
    hidden_dim: int = 64,
    batch_size: int = 256,
    epochs: int = 20,
    lr: float = 1e-3,
    val_split: float = 0.1,
) -> dict:
    with open(data_path) as f:
        data = json.load(f)

    pos = sum(1 for e in data if e["label"] == 1.0)
    neg = len(data) - pos
    logger.info("Loaded %d pairs (%d positive, %.1f%%). Class imbalance: %.1f:1",
                 len(data), pos, 100 * pos / len(data), neg / max(pos, 1))

    # NOTE: examples are already per-query max-normalized in
    # build_fusion_training_data so they match inference-time normalization in
    # hybrid.py:_fuse_learned. Do not re-normalize globally here.
    X = np.array([[e["dense"], e["sparse"]] for e in data], dtype=np.float32)
    y = np.array([e["label"] for e in data], dtype=np.float32)

    split = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = FusionMLP(hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # BUG (pre-existing, deliberately not fixed here): pos_weight is computed to
    # correct class imbalance but never reaches the loss — and BCELoss does not
    # accept it at all (that is BCEWithLogitsLoss, which also expects logits
    # rather than the sigmoid output FusionMLP produces). So fusion training has
    # been running unweighted. Fixing it would change trained-model behaviour and
    # invalidate published fusion numbers; flagged for a separate decision.
    pos_weight = torch.tensor([neg / max(pos, 1)])  # noqa: F841
    criterion = torch.nn.BCELoss()

    best_val_loss = float("inf")
    metrics = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            xb = torch.tensor(X_train[idx])
            yb = torch.tensor(y_train[idx]).unsqueeze(1)

            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / n_batches
        metrics["train_loss"].append(avg_train)

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val)
            yv = torch.tensor(y_val).unsqueeze(1)
            val_pred = model(xv)
            val_loss = criterion(val_pred, yv).item()
            val_acc = ((val_pred > 0.5).float() == yv).float().mean().item()
        metrics["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), output_path)

        if (epoch + 1) % 5 == 0:
            logger.info("Epoch %d: train_loss=%.4f val_loss=%.4f val_acc=%.2f%%",
                         epoch + 1, avg_train, val_loss, 100 * val_acc)

    logger.info("Best model saved to %s (val_loss=%.4f)", output_path, best_val_loss)
    return metrics
