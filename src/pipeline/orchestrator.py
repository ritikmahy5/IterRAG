import logging
from typing import Any, Dict

from src.data.hotpotqa import HotpotQADataset
from src.data.wiki_multihop import WikiMultihopDataset
from src.evaluation.reporter import Reporter
from src.models.generator import Generator
from src.pipeline.baseline_pipeline import BaselinePipeline
from src.pipeline.iterrag_pipeline import IterRAGPipeline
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
    max_context_chars: int = 1200,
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
        max_context_chars=max_context_chars,
    )

    return pipeline.run(
        dataset=dataset,
        reporter=reporter,
        experiment_name="baseline",
        dataset_name=dataset_name,
    )


def run_iterrag(
    dataset_name: str = "hotpotqa",
    dev_path: str = "data/hotpotqa/hotpot_dev_distractor_v1.json",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    generator_model: str = "gpt-3.5-turbo",
    planner_path: str = "t5-small",
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 10,
    max_plan_steps: int = 5,
    max_context_steps: int = 4,
    max_queries: int = 100,
    output_dir: str = "outputs",
    aggregate: bool = True,
    max_context_chars: int = 1200,
    fusion: str = "rrf",
) -> Dict[str, Any]:
    logger.info("IterRAG: %s (max %d queries)", dataset_name, max_queries)

    dataset_cls = DATASET_LOADERS.get(dataset_name)
    if dataset_cls is None:
        available = list(DATASET_LOADERS)
        raise ValueError(
            f"Unknown dataset {dataset_name}. Available: {available}"
        )

    logger.info("Loading dataset from %s...", dev_path)
    dataset = dataset_cls(data_path=dev_path, max_queries=max_queries)
    logger.info("Loaded %d examples", len(dataset))

    from src.pipeline.factory import build_iterrag_components
    components = build_iterrag_components(
        dataset,
        embedding_model=embedding_model,
        generator_model=generator_model,
        planner_path=planner_path,
        top_k=top_k,
        max_tokens=max_tokens,
        temperature=temperature,
        max_plan_steps=max_plan_steps,
        fusion=fusion,
    )

    reporter = Reporter(output_dir=output_dir)

    pipeline = IterRAGPipeline(
        planner=components["planner"],
        retriever=components["retriever"],
        generator=components["generator"],
        max_plan_steps=max_plan_steps,
        max_context_steps=max_context_steps,
        aggregate=aggregate,
        max_context_chars=max_context_chars,
    )

    return pipeline.run(
        dataset=dataset,
        reporter=reporter,
        experiment_name="iterrag",
        dataset_name=dataset_name,
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    ds = sys.argv[1] if len(sys.argv) > 1 else "hotpotqa"
    mode = sys.argv[2] if len(sys.argv) > 2 else "baseline"
    if mode == "iterrag":
        run_iterrag(dataset_name=ds)
    else:
        run_baseline(dataset_name=ds)
