import logging
from typing import Any, Dict

from src.data.hotpotqa import HotpotQADataset
from src.data.wiki_multihop import WikiMultihopDataset
from src.evaluation.reporter import Reporter
from src.models.generator import Generator
from src.pipeline.baseline_pipeline import BaselinePipeline
from src.retrieval.dense import DenseRetriever

logger = logging.getLogger(__name__)

DATASET_LOADERS = {
    "hotpotqa": HotpotQADataset,
    "2wikimultihop": WikiMultihopDataset,
}


def run_baseline(
    dataset_name: str = "hotpotqa",
    dev_path: str = "data/hotpotqa/hotpot_dev_distractor_v1.json",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    generator_model: str = "gpt-3.5-turbo",
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 10,
    max_queries: int = 100,
    output_dir: str = "outputs",
) -> Dict[str, Any]:
    logger.info("Baseline: %s (max %d queries)", dataset_name, max_queries)

    dataset_cls = DATASET_LOADERS.get(dataset_name)
    if dataset_cls is None:
        available = list(DATASET_LOADERS)
        raise ValueError(
            f"Unknown dataset {dataset_name}. Available: {available}"
        )

    logger.info("Loading dataset from %s...", dev_path)
    dataset = dataset_cls(
        data_path=dev_path,
        max_queries=max_queries,
    )
    logger.info("Loaded %d examples", len(dataset))

    logger.info("Building corpus from dataset...")
    corpus = dataset._build_corpus()
    logger.info("Corpus: %d documents", len(corpus))

    from src.data.preprocessing import TextChunker
    chunker = TextChunker(tokenizer_name=embedding_model)
    chunks = chunker.chunk_corpus(corpus)
    logger.info("Chunked into %d chunks", len(chunks))

    logger.info("Building dense retriever index...")
    retriever = DenseRetriever(
        embedding_model=embedding_model,
        index_type="Flat",
        top_k=top_k,
    )
    retriever.build_index(chunks)

    generator = Generator(
        model=generator_model,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    reporter = Reporter(output_dir=output_dir)

    pipeline = BaselinePipeline(
        retriever=retriever,
        generator=generator,
        top_k=top_k,
    )

    return pipeline.run(
        dataset=dataset,
        reporter=reporter,
        experiment_name="baseline",
        dataset_name=dataset_name,
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    ds = sys.argv[1] if len(sys.argv) > 1 else "hotpotqa"
    run_baseline(dataset_name=ds)
