"""IRCoT-style iterative retrieve-reason loop.

The open-domain bottleneck for multi-hop QA is *second-hop* recall: the bridge
document (e.g. the director named in the answer to hop 1) is not similar to the
original question, so one-shot / parallel-subquery retrieval misses it. IRCoT
(Trivedi et al., 2023) fixes this by interleaving: generate one reasoning step,
then retrieve using that generated sentence — which mentions the bridge entity —
so the next-hop document becomes reachable. Repeat until the reasoning yields an
answer or a step budget is hit.

This module is retriever-agnostic: callers pass a `retrieve_fn(query, k)` that
returns a list of dicts with at least `title` and `text` (open-domain FAISS,
per-question distractor index, etc.), and a `generate_fn(prompt)` reader.
"""
from typing import Callable, Dict, List, Tuple

from src.pipeline.iterrag_pipeline import _fit_context

IRCOT_STEP_PROMPT = """You are answering a multi-hop question step by step using the context.
Write ONE short reasoning sentence that makes progress toward the answer — typically by
naming an intermediate entity needed for the next step. If the context is now sufficient,
instead write "So the answer is: <answer>".

Context:
{context}

Question: {question}
Reasoning so far: {prior}
Next reasoning step:"""


def iterative_retrieve_reason(
    question: str,
    retrieve_fn: Callable[[str, int], List[Dict]],
    generate_fn: Callable[[str], str],
    *,
    max_iter: int = 3,
    top_k: int = 5,
    max_ctx_chars: int = 4000,
    key: str = "title",
) -> Tuple[List[Dict], List[str]]:
    """Interleave retrieval and one-sentence reasoning.

    Returns (collected_docs, reasoning_chain). The first retrieval uses the
    question; each subsequent retrieval uses the latest reasoning sentence so the
    bridge entity it names pulls in the next-hop document.
    """
    collected: Dict[str, Dict] = {}
    order: List[str] = []
    reasoning: List[str] = []
    query = question

    for step in range(max_iter):
        for d in retrieve_fn(query, top_k):
            k = d.get(key) or d.get("chunk_id") or d.get("title") or ""
            if k and k not in collected:
                collected[k] = d
                order.append(k)

        context = _fit_context(
            [f"[{collected[k].get('title', '?')}] {collected[k].get('text', '')}" for k in order],
            max_ctx_chars,
        )
        prior = " ".join(reasoning) if reasoning else "(none)"
        sentence = (generate_fn(
            IRCOT_STEP_PROMPT.format(context=context, question=question, prior=prior)
        ) or "").strip()
        reasoning.append(sentence)

        # Stop early once the model signals it can answer.
        if "answer is" in sentence.lower():
            break
        # Next hop retrieves with the new reasoning sentence (falls back to the
        # question if the model produced nothing useful).
        query = sentence or question

    return [collected[k] for k in order], reasoning
