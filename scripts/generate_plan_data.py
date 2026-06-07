import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

PLAN_GENERATION_PROMPT = """You are a retrieval planning agent. Given a complex question that requires
multiple retrieval steps to answer, break it down into sub-queries.

For each sub-query, assign a retriever type:
- "dense" — for semantic similarity (paraphrased meaning, conceptual queries)
- "sparse" — for exact keyword matching (named entities, specific terms)
- "hybrid" — when both semantic and lexical matching are needed

Also assign a fusion_weight (0.0 to 1.0):
- 0.0 = rely entirely on sparse retrieval
- 1.0 = rely entirely on dense retrieval
- 0.5 = equal balance

Output each step as a single line in this EXACT format:
<SUBQ> sub-query text here <RET> type_name <FUSION> 0.X </S>

The sub-queries should be ordered so that each builds on prior answers.
Generate 2-5 steps. Do not output anything else.

Question: {question}

Answer hierarchy (for context, do NOT include in output — these are the
documents that together answer the question):
{context_summary}

Now output only the plan steps:"""


def generate_plan_data(
    questions_path: str,
    output_path: str,
    model: str = "gpt-4",
    max_examples: int = 1000,
    limit: Optional[int] = None,
) -> str:
    from src.models.generator import Generator

    data = json.loads(Path(questions_path).read_text())
    if limit:
        data = data[:limit]

    generator = Generator(model=model, max_tokens=512, temperature=0.2)
    examples: List[Dict] = []
    failed = 0

    for i, item in enumerate(data):
        if i >= max_examples:
            break

        question = item.get("question", "")
        context_parts = []
        for title, sentences in item.get("context", []):
            context_parts.append(f"[{title}]: {' '.join(sentences[:3])}")

        prompt = PLAN_GENERATION_PROMPT.format(
            question=question,
            context_summary="\n".join(context_parts[:10]),
        )

        try:
            plan_text = generator.generate(prompt)
        except Exception as e:
            logger.warning("Generation failed for example %d: %s", i, e)
            failed += 1
            continue

        plan_text = plan_text.strip()
        if not plan_text.startswith("<SUBQ>"):
            logger.warning(
                "Skipping malformed plan for '%s': %s...",
                question[:60], plan_text[:80],
            )
            failed += 1
            continue

        examples.append({
            "id": item.get("_id", item.get("id", str(i))),
            "question": question,
            "plan": plan_text,
        })

        if (i + 1) % 25 == 0:
            logger.info(
                "Generated plans for %d/%d queries", i + 1, min(max_examples, len(data))
            )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(examples, f, indent=2)

    logger.info(
        "Saved %d plan examples to %s (%d failed)",
        len(examples), output_path, failed,
    )
    return output_path


def create_rule_based_plans(
    questions_path: str, output_path: str, limit: Optional[int] = None
) -> str:
    """Generate plans from dataset structure without an LLM.

    Uses supporting facts to create retrieval steps:
    - One step per unique supporting document title
    - Assigns retriever type based on question type
    - No API calls required
    """
    data = json.loads(Path(questions_path).read_text())
    if limit:
        data = data[:limit]

    examples: List[Dict] = []

    for item in data:
        question = item.get("question", "")
        supporting = item.get("supporting_facts", [])

        seen_titles = []
        for title, _ in supporting:
            if title not in seen_titles:
                seen_titles.append(title)

        plan_parts = []
        for j, title in enumerate(seen_titles):
            wt = 0.7 - (j * 0.15)
            wt = max(0.2, wt)
            qtype = "bridge" if j > 0 else "dense"
            if item.get("type") == "comparison":
                qtype = "dense"

            if j == 0:
                sub_q = question
            else:
                sub_q = f"What does {title} say about this?"

            plan_parts.append(
                f"<SUBQ> {sub_q} <RET> {qtype} <FUSION> {wt:.1f} </S>"
            )

        if not plan_parts:
            plan_parts.append(
                f"<SUBQ> {question} <RET> dense <FUSION> 0.5 </S>"
            )

        plan_text = "".join(plan_parts)
        examples.append({
            "id": item.get("_id", item.get("id", "")),
            "question": question,
            "plan": plan_text,
        })

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(examples, f, indent=2)

    logger.info("Saved %d rule-based plan examples to %s", len(examples), output_path)
    return output_path
