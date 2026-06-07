import re
import string
import time
from collections import Counter
from typing import Any, Dict, List, Tuple


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_text(prediction) == normalize_text(ground_truth)


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(
    retrieved_doc_ids: List[str], gold_doc_ids: List[str], k: int
) -> float:
    if not gold_doc_ids:
        return 0.0

    def _normalize(chunk_id: str) -> str:
        return re.sub(r"__\d+$", "", chunk_id)

    top_k = set(_normalize(cid) for cid in retrieved_doc_ids[:k])
    gold = set(_normalize(cid) for cid in gold_doc_ids)
    return len(top_k & gold) / len(gold)


def supporting_facts_em(
    predicted_facts: List[Tuple[str, int]],
    gold_facts: List[Tuple[str, int]],
) -> bool:
    return set(predicted_facts) == set(gold_facts)


class LatencyTracker:
    def __init__(self):
        self.timings: Dict[str, List[float]] = {}

    def record(self, phase: str, elapsed_ms: float):
        self.timings.setdefault(phase, []).append(elapsed_ms)

    def summary(self) -> Dict[str, Dict[str, float]]:
        result = {}
        for phase, times in self.timings.items():
            sorted_times = sorted(times)
            result[phase] = {
                "mean": sum(times) / len(times) if times else 0.0,
                "p50": sorted_times[len(sorted_times) // 2] if times else 0.0,
                "p95": sorted_times[int(len(sorted_times) * 0.95)] if times else 0.0,
                "total": sum(times),
            }
        return result

    @staticmethod
    def timer():
        class _Timer:
            def __enter__(self2):
                self2.start = time.perf_counter()
                return self2

            def __exit__(self2, *args):
                self2.elapsed = (time.perf_counter() - self2.start) * 1000

        return _Timer()


def evaluate_answers(
    predictions: List[str],
    ground_truths: List[str],
) -> Dict[str, float]:
    em_scores = []
    f1_scores = []
    for pred, gold in zip(predictions, ground_truths):
        em_scores.append(exact_match(pred, gold))
        f1_scores.append(f1_score(pred, gold))

    n = len(predictions)
    return {
        "em": sum(em_scores) / n if n else 0.0,
        "f1": sum(f1_scores) / n if n else 0.0,
        "count": n,
    }
