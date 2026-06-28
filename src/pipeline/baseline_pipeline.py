import logging
from typing import Any, Dict, List

from src.evaluation.metrics import LatencyTracker, evaluate_answers
from src.evaluation.reporter import Reporter
from src.models.generator import Generator
from src.retrieval.dense import DenseRetriever

logger = logging.getLogger(__name__)

RAG_PROMPT = """Answer the question based only on the following context.
Give your answer in 1-5 words. Do not explain your reasoning.
For yes/no questions, answer "yes" or "no".
If the context does not contain enough information, answer "cannot answer".

Examples:
Context: [Marie Curie] Marie Curie won the Nobel Prize in Physics in 1903.
Question: What prize did Marie Curie win in 1903?
Answer: Nobel Prize in Physics

Context: [Ed Wood] Ed Wood was an American filmmaker.
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Answer: yes

Context:
{context}

Question: {question}

Answer (1-5 words):"""


class BaselinePipeline:
    def __init__(
        self,
        retriever: DenseRetriever,
        generator: Generator,
        top_k: int = 10,
        max_context_chars: int = 1200,
    ):
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    def run(
        self,
        dataset,
        reporter: Reporter,
        experiment_name: str,
        dataset_name: str,
    ) -> Dict[str, Any]:
        tracker = LatencyTracker()
        predictions: List[str] = []
        ground_truths: List[str] = []
        retrieved_doc_ids: List[List[str]] = []
        gold_doc_ids: List[List[str]] = []

        for idx in range(len(dataset)):
            item = dataset[idx]
            question = item["question"]
            answer = item["answer"]
            gold_titles = {
                title
                for title, _ in item.get("supporting_facts", [])
            }
            gold_ids = list(gold_titles)

            with LatencyTracker.timer() as t:
                _, _, results = self.retriever.search(question)
            tracker.record("retrieval", t.elapsed)

            top_results = results[:self.top_k]
            retrieved = [r["chunk_id"] for r in top_results]

            from src.pipeline.iterrag_pipeline import _fit_context
            context_parts = [
                f"[{r['title']}] {r.get('text', '')}" for r in top_results
            ]
            context_text = _fit_context(context_parts, self.max_context_chars)

            prompt = RAG_PROMPT.format(
                context=context_text, question=question
            )

            with LatencyTracker.timer() as t:
                prediction = self.generator.generate(prompt)
            tracker.record("generation", t.elapsed)

            predictions.append(prediction)
            ground_truths.append(answer)
            retrieved_doc_ids.append(retrieved)
            gold_doc_ids.append(gold_ids)

            if (idx + 1) % 10 == 0:
                logger.info(
                    "Processed %d/%d queries", idx + 1, len(dataset)
                )

        logger.info("Evaluating %d answers...", len(predictions))
        metrics = evaluate_answers(predictions, ground_truths)

        from src.evaluation.metrics import recall_at_k
        recalls = [recall_at_k(r, g, 5) for r, g in zip(retrieved_doc_ids, gold_doc_ids)]
        metrics["recall@5"] = sum(recalls) / len(recalls) if recalls else 0.0

        recalls10 = [recall_at_k(r, g, 10) for r, g in zip(retrieved_doc_ids, gold_doc_ids)]
        metrics["recall@10"] = sum(recalls10) / len(recalls10) if recalls10 else 0.0

        for k, v in self.generator.telemetry().items():
            metrics[f"gen_{k}"] = v

        latency = tracker.summary()

        reporter.report(
            experiment_name=experiment_name,
            dataset_name=dataset_name,
            metrics=metrics,
            latency=latency,
        )

        return {
            "metrics": metrics,
            "latency": latency,
            "predictions": predictions,
            "ground_truths": ground_truths,
        }
