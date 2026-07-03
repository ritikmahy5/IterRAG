"""Shared construction of IterRAG components (corpus → indexes → warm models).

Single source of truth for building the retriever + planner + generator so the
offline orchestrator (`run_iterrag`) and the online serving layer (`Service`)
cannot drift. Extracted verbatim from the previous inline build in
`orchestrator.run_iterrag`; behavior is unchanged (guarded by the eval tests).
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.data.preprocessing import TextChunker
from src.models.fusion import FusionMLP
from src.models.generator import Generator
from src.models.planner import Planner
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)

FUSION_CHECKPOINT = Path("checkpoints/fusion/fusion_mlp.pt")


def resolve_fusion(fusion: str, device: str):
    """Resolve fusion strategy → (fusion_type, fusion_model).

    RRF is the default: the N=500 ablation showed it beats the learned FusionMLP
    on both downstream F1 and Recall@5, so the learned path is opt-in. "auto" =
    learned if a checkpoint exists else RRF; "learned"/"rrf"/"dense" force a choice.
    """
    if fusion == "auto":
        fusion_type = "learned" if FUSION_CHECKPOINT.exists() else "rrf"
    elif fusion in ("learned", "rrf", "dense"):
        fusion_type = fusion
    else:
        raise ValueError(f"Unknown fusion '{fusion}'. Use auto|learned|rrf|dense.")

    fusion_model = None
    if fusion_type == "learned":
        if not FUSION_CHECKPOINT.exists():
            raise FileNotFoundError(
                f"fusion='learned' but no checkpoint at {FUSION_CHECKPOINT}"
            )
        logger.info("Loading trained fusion model: %s -> %s", FUSION_CHECKPOINT, device)
        fusion_model = FusionMLP(hidden_dim=64)
        fusion_model.load_state_dict(
            torch.load(FUSION_CHECKPOINT, map_location=device, weights_only=True)
        )
        fusion_model.to(device)
        fusion_model.eval()
    return fusion_type, fusion_model


def build_iterrag_components(
    dataset,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    generator_model: str = "gpt-3.5-turbo",
    planner_path: str = "t5-small",
    top_k: int = 10,
    max_tokens: int = 256,
    temperature: float = 0.0,
    max_plan_steps: int = 5,
    fusion: str = "rrf",
    device: Optional[str] = None,
    generator: Optional[Generator] = None,
) -> Dict[str, Any]:
    """Build the warm component set for IterRAG from an already-loaded dataset.

    Returns dict with dense/sparse/retriever/planner/generator (+ chunk count).
    Both `orchestrator.run_iterrag` and `serving.Service` call this so index
    construction has exactly one implementation.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Building corpus...")
    corpus = dataset._build_corpus()
    logger.info("Corpus: %d documents", len(corpus))

    chunker = TextChunker(tokenizer_name=embedding_model)
    chunks = chunker.chunk_corpus(corpus)
    logger.info("Chunked into %d chunks", len(chunks))

    logger.info("Building dense retriever...")
    dense = DenseRetriever(embedding_model=embedding_model, index_type="Flat", top_k=top_k)
    dense.build_index(chunks)

    logger.info("Building sparse retriever...")
    sparse = SparseRetriever(top_k=top_k)
    sparse.build_index(chunks)

    logger.info("Creating hybrid retriever (fusion=%s)...", fusion)
    fusion_type, fusion_model = resolve_fusion(fusion, device)
    retriever = HybridRetriever(
        dense=dense, sparse=sparse,
        fusion_type=fusion_type, fusion_model=fusion_model, final_top_k=top_k,
    )

    logger.info("Loading planner: %s", planner_path)
    planner = Planner(backbone=planner_path, max_plan_steps=max_plan_steps)
    planner.model.to(device)
    logger.info("Planner on %s", device)

    # `generator` override lets the serving layer inject a mock (isolate serving
    # overhead) without constructing a real backend.
    if generator is None:
        generator = Generator(model=generator_model, max_tokens=max_tokens, temperature=temperature)

    return {
        "dense": dense, "sparse": sparse, "retriever": retriever,
        "planner": planner, "generator": generator, "n_chunks": len(chunks),
    }
