import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.data.hotpotqa import HotpotQADataset
from src.data.preprocessing import TextChunker
from src.data.wiki_multihop import WikiMultihopDataset
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever

logger = logging.getLogger(__name__)

DATASET_REGISTRY = {
    "hotpotqa": HotpotQADataset,
    "2wikimultihop": WikiMultihopDataset,
}


def build_indexes(
    dataset_name: str = "hotpotqa",
    data_path: str = "data/hotpotqa/hotpot_train_v1.1.json",
    output_dir: str = "indexes",
    chunk_size: int = 256,
    chunk_overlap: int = 64,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    nlist: int = 1024,
    nprobe: int = 32,
    top_k: int = 50,
    bm25_k1: float = 0.9,
    bm25_b: float = 0.4,
) -> Dict[str, str]:
    dataset_cls = DATASET_REGISTRY.get(dataset_name)
    if dataset_cls is None:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {list(DATASET_REGISTRY)}"
        )

    logger.info("Loading dataset: %s from %s", dataset_name, data_path)
    dataset = dataset_cls(data_path=data_path)

    logger.info("Building corpus from %d examples...", len(dataset))
    corpus = dataset._build_corpus()
    logger.info("Corpus: %d documents", len(corpus))

    logger.info("Chunking corpus (size=%d, overlap=%d)...", chunk_size, chunk_overlap)
    chunker = TextChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer_name=embedding_model,
    )
    chunks = chunker.chunk_corpus(corpus)
    logger.info("Produced %d chunks", len(chunks))

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    logger.info("Building FAISS dense index...")
    dense = DenseRetriever(
        embedding_model=embedding_model,
        nlist=nlist,
        nprobe=nprobe,
        top_k=top_k,
    )
    dense.build_index(chunks, save_dir=str(output / dataset_name))
    logger.info("FAISS index saved to %s", output / dataset_name)

    metadata_path = output / dataset_name / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(dense.doc_metadata, f)

    logger.info("Building BM25 sparse index...")
    sparse = SparseRetriever(
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        top_k=top_k,
    )
    sparse_index_dir = str(output / dataset_name / "bm25")
    sparse.build_index(chunks, index_dir=sparse_index_dir)
    logger.info("BM25 index saved to %s", sparse_index_dir)

    logger.info("Index build complete. Output: %s", output)
    return {
        "dense_index": str(output / dataset_name / "faiss.index"),
        "sparse_index": sparse_index_dir,
        "metadata": str(metadata_path),
        "num_chunks": len(chunks),
        "num_docs": len(corpus),
    }
