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


_CHUNK_SUFFIX_RE = re.compile(r"__\d+$")


def chunk_id_to_title(chunk_id: str) -> str:
    """Strip the trailing `__<n>` chunk-index suffix added by TextChunker.

    Idempotent: applying twice yields the same result. Titles without a
    suffix pass through unchanged.
    """
    return _CHUNK_SUFFIX_RE.sub("", chunk_id)


def recall_at_k(
    retrieved_doc_ids: List[str], gold_doc_ids: List[str], k: int
) -> float:
    if not gold_doc_ids:
        return 0.0

    top_k = {chunk_id_to_title(cid) for cid in retrieved_doc_ids[:k]}
    gold = {chunk_id_to_title(cid) for cid in gold_doc_ids}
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
            if not times:
                result[phase] = {"mean": 0.0, "p50": 0.0, "p95": 0.0, "total": 0.0}
                continue
            sorted_times = sorted(times)
            n = len(sorted_times)
            p50_idx = min(n // 2, n - 1)
            p95_idx = min(int(n * 0.95), n - 1)
            result[phase] = {
                "mean": sum(times) / n,
                "p50": sorted_times[p50_idx],
                "p95": sorted_times[p95_idx],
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
    empty_pred = 0
    for pred, gold in zip(predictions, ground_truths):
        if not (pred or "").strip():
            empty_pred += 1
        em_scores.append(exact_match(pred, gold))
        f1_scores.append(f1_score(pred, gold))

    n = len(predictions)
    return {
        "em": sum(em_scores) / n if n else 0.0,
        "f1": sum(f1_scores) / n if n else 0.0,
        "count": n,
        "empty_pred": empty_pred,
        "empty_pred_rate": empty_pred / n if n else 0.0,
    }
