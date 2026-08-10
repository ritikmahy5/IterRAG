import logging
import time
from typing import Any, Dict, List

from src.evaluation.metrics import LatencyTracker, evaluate_answers, recall_at_k
from src.evaluation.reporter import Reporter
from src.models.generator import Generator
from src.models.planner import PlanStep, Planner
from src.retrieval.hybrid import HybridRetriever


class DeadlineExceeded(Exception):
    """Raised at a pipeline stage boundary when the caller's deadline has passed.

    Exists because a request that has already timed out client-side still runs to
    completion in its worker thread: the semaphore is released but the thread is
    not, so capacity silently drops until it finishes. Measured: with two hung
    requests, a third acquired a semaphore slot and then waited a full deadline
    for a worker that never came.

    A synchronous call cannot be pre-empted, but it *can* be asked to stop at the
    next boundary. That bounds the leak to the longest single stage rather than
    the whole request.
    """


logger = logging.getLogger(__name__)

FUSION_PROMPT = """Answer the question using ONLY the information in the provided documents.
Give your answer in 1-5 words. Do not explain your reasoning.
For yes/no questions, answer "yes" or "no".

Examples:
Documents: [Marie Curie] Marie Curie won the Nobel Prize in Physics in 1903.
Question: What prize did Marie Curie win in 1903?
Answer: Nobel Prize in Physics

Documents: [Ed Wood] Ed Wood was an American filmmaker.
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Answer: yes

Documents:
{all_context}

Question: {question}

Answer (1-5 words):"""


REASONING_PROMPT = """You are performing step-by-step research. Given the current question,
prior investigation results, and newly retrieved information, produce a concise
reasoning step that connects the new evidence to the question.

Original question: {original_question}
Current sub-query: {sub_query}
Prior reasoning: {prior_reasoning}
Retrieved information:
{retrieved_context}

Reasoning for this step (one paragraph):"""


def _fit_context(parts: List[str], max_chars: int) -> str:
    """Concatenate context parts in order until the char budget is hit.

    Keeps complete parts; drops parts from the tail if budget is exceeded.
    Joining with the same delimiter as before so prompts remain stable.
    """
    if max_chars <= 0:
        return "\n\n".join(parts)
    sep = "\n\n"
    kept: List[str] = []
    total = 0
    for p in parts:
        added = len(p) + (len(sep) if kept else 0)
        if total + added > max_chars:
            break
        kept.append(p)
        total += added
    return sep.join(kept)


SYNTHESIS_PROMPT = """Based on the following multi-step investigation, answer the question.
Cite the source documents that support your answer.

Original question: {question}

Investigation plan:
{plan_summary}

Investigation findings:
{reasoning_summary}

Supporting documents:
{all_context}

Question: {question}

Answer the question concisely.:"""


class IterRAGPipeline:
    def __init__(
        self,
        planner: Planner,
        retriever: HybridRetriever,
        generator: Generator,
        max_plan_steps: int = 5,
        max_context_steps: int = 4,
        aggregate: bool = True,
        max_context_chars: int = 1200,
        rerank_against_query: bool = True,
    ):
        self.planner = planner
        self.retriever = retriever
        self.generator = generator
        self.max_plan_steps = max_plan_steps
        self.max_context_steps = max_context_steps
        self.aggregate = aggregate
        self.max_context_chars = max_context_chars
        self.rerank_against_query = rerank_against_query

    def _rerank_against_question(
        self, question: str, chunks: List[Dict]
    ) -> List[Dict]:
        """Reorder deduped chunks by cosine similarity to the original question.

        Uses the dense retriever's encoder (which is normalize_embeddings=True,
        so dot product = cosine). Mitigates lost-in-the-middle by pushing the
        most relevant evidence to the prompt head.
        """
        if not chunks:
            return chunks
        dense = getattr(self.retriever, "dense", None)
        encoder = getattr(dense, "model", None) if dense is not None else None
        if encoder is None:
            return chunks
        texts = [c.get("text", "") or c.get("title", "") for c in chunks]
        if not any(texts):
            return chunks
        embeddings = encoder.encode(
            [question] + texts, normalize_embeddings=True, show_progress_bar=False
        )
        q_vec = embeddings[0]
        scores = embeddings[1:] @ q_vec
        order = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))
        return [chunks[i] for i in order]

    @staticmethod
    def _latency_ms(tracker: LatencyTracker) -> Dict[str, float]:
        """Per-stage ms for a single query (stage total; retrieval sums its steps)."""
        s = tracker.summary()
        stages = {
            ph: round(s.get(ph, {}).get("total", 0.0), 2)
            for ph in ("planning", "retrieval", "reasoning", "synthesis")
        }
        stages["total"] = round(sum(stages.values()), 2)
        return stages

    def answer_one(
        self, question: str, tracker: LatencyTracker | None = None,
        deadline: float | None = None,
    ) -> Dict[str, Any]:
        """Single-query path extracted from the batch loop — plan → retrieve×steps
        → dedup → rerank → synthesize. Records stage timings into `tracker` (fresh
        if not given) with the SAME granularity as the batch loop, so served latency
        is measured identically. Returns {answer, retrieved_ids, sources, latency_ms}.
        """
        tracker = tracker if tracker is not None else LatencyTracker()

        def _check(stage: str) -> None:
            """Abandon at a stage boundary if the caller's deadline has passed.

            `deadline` is a time.monotonic() timestamp and defaults to None, so
            the offline batch path is bit-identical and the offline<->online
            parity test is unaffected.
            """
            if deadline is not None and time.monotonic() > deadline:
                raise DeadlineExceeded(f"deadline passed after {stage}")

        with LatencyTracker.timer() as t:
            plan_text = self.planner.generate_plan(question)
            try:
                plan_steps = self.planner.parse_plan(plan_text)
            except ValueError as exc:
                logger.warning(
                    "parse_plan failed (%s); falling back to single-step plan", exc
                )
                plan_steps = [PlanStep(
                    sub_query=question, retriever_type="hybrid", fusion_weight=0.5,
                )]
        tracker.record("planning", t.elapsed)
        _check("planning")

        all_retrieved: List[Dict] = []
        reasoning_chain: List[str] = []
        for step in plan_steps:
            with LatencyTracker.timer() as t:
                step_results = self.retriever.search(step.sub_query)
            tracker.record("retrieval", t.elapsed)
            all_retrieved.extend(step_results)
            _check("retrieval")

            if not self.aggregate and step_results:
                prior = "\n".join(reasoning_chain[-self.max_context_steps:]) if reasoning_chain else "(none)"
                context_text = "\n".join(
                    f"[{r['title']}] {r.get('text', '')[:200]}"
                    for r in step_results[:3]
                )
                reasoning_prompt = REASONING_PROMPT.format(
                    original_question=question,
                    sub_query=step.sub_query,
                    prior_reasoning=prior,
                    retrieved_context=context_text,
                )
                with LatencyTracker.timer() as t:
                    reasoning = self.generator.generate(reasoning_prompt)
                tracker.record("reasoning", t.elapsed)
                reasoning_chain.append(reasoning)
                _check("reasoning")

        _check("retrieve-reason loop")

        retrieved: List[str] = []
        seen_chunk_ids: set[str] = set()
        deduped: List[Dict] = []
        for r in all_retrieved:
            cid = r.get("chunk_id", "")
            if not cid or cid in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cid)
            retrieved.append(cid)
            deduped.append(r)

        if self.rerank_against_query and self.aggregate:
            deduped = self._rerank_against_question(question, deduped)

        if self.aggregate:
            used = deduped[:self.max_context_steps * 3]
            context_parts = [
                f"[{r.get('title', 'unknown')}] {r.get('text', '')}" for r in used
            ]
            context_text = _fit_context(context_parts, self.max_context_chars)
            prompt = FUSION_PROMPT.format(all_context=context_text, question=question)
            with LatencyTracker.timer() as t:
                prediction = self.generator.generate(prompt)
            tracker.record("synthesis", t.elapsed)
        else:
            used = all_retrieved[:self.max_context_steps * 3]
            plan_summary = "\n".join(
                f"Step {i + 1}: [{s.retriever_type}] {s.sub_query}"
                for i, s in enumerate(plan_steps)
            )
            reasoning_summary = "\n\n".join(
                f"Step {i + 1}: {r}" for i, r in enumerate(reasoning_chain)
            ) if reasoning_chain else "(no reasoning)"
            context_parts = [
                f"[{r.get('title', 'unknown')}] {r.get('text', '')}" for r in used
            ]
            context_text = _fit_context(context_parts, self.max_context_chars)
            synthesis_prompt = SYNTHESIS_PROMPT.format(
                question=question,
                plan_summary=plan_summary,
                reasoning_summary=reasoning_summary,
                all_context=context_text,
            )
            with LatencyTracker.timer() as t:
                prediction = self.generator.generate(synthesis_prompt)
            tracker.record("synthesis", t.elapsed)

        return {
            "answer": prediction,
            "retrieved_ids": retrieved,
            "sources": [
                {"title": r.get("title", "unknown"), "chunk_id": r.get("chunk_id", ""),
                 "text": r.get("text", ""), "score": r.get("score")}
                for r in used
            ],
            "latency_ms": self._latency_ms(tracker),
        }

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
            gold_ids = list({
                title for title, _ in item.get("supporting_facts", [])
            })

            # Single source of truth: identical per-query logic + shared tracker
            # (same stage-record granularity) so the offline `latency` summary is
            # byte-identical to before the refactor.
            out = self.answer_one(item["question"], tracker=tracker)

            predictions.append(out["answer"])
            ground_truths.append(item["answer"])
            retrieved_doc_ids.append(out["retrieved_ids"])
            gold_doc_ids.append(gold_ids)

            if (idx + 1) % 10 == 0:
                logger.info(
                    "IterRAG processed %d/%d queries", idx + 1, len(dataset)
                )

        logger.info("Evaluating %d predictions...", len(predictions))
        metrics = evaluate_answers(predictions, ground_truths)

        recalls5 = [
            recall_at_k(r, g, 5)
            for r, g in zip(retrieved_doc_ids, gold_doc_ids)
        ]
        metrics["recall@5"] = sum(recalls5) / len(recalls5) if recalls5 else 0.0

        recalls10 = [
            recall_at_k(r, g, 10)
            for r, g in zip(retrieved_doc_ids, gold_doc_ids)
        ]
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
