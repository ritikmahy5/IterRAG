from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.metrics import (
    LatencyTracker,
    evaluate_answers,
    exact_match,
    f1_score,
    normalize_text,
    recall_at_k,
    supporting_facts_em,
)


class TestNormalizeText:
    def test_lowercase(self):
        assert normalize_text("Hello WORLD") == "hello world"

    def test_punctuation(self):
        assert normalize_text("Hello, world!") == "hello world"

    def test_whitespace(self):
        assert normalize_text("hello   world") == "hello world"

    def test_empty(self):
        assert normalize_text("") == ""


class TestExactMatch:
    def test_match(self):
        assert exact_match("Paris", "Paris") is True

    def test_case_insensitive(self):
        assert exact_match("paris", "Paris") is True

    def test_punctuation_insensitive(self):
        assert exact_match("Paris.", "Paris") is True

    def test_no_match(self):
        assert exact_match("Paris", "London") is False


class TestF1Score:
    def test_perfect_match(self):
        assert f1_score("Paris France", "Paris France") == 1.0

    def test_partial_match(self):
        score = f1_score("Paris is the capital", "Paris is capital")
        assert 0 < score < 1

    def test_no_overlap(self):
        assert f1_score("Paris", "London") == 0.0

    def test_both_empty(self):
        assert f1_score("", "") == 1.0

    def test_one_empty(self):
        assert f1_score("Paris", "") == 0.0


class TestRecallAtK:
    def test_perfect_recall(self):
        assert recall_at_k(["a", "b", "c"], ["a", "b"], k=5) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "b"], ["a", "c"], k=5) == 0.5

    def test_k_limits(self):
        assert recall_at_k(["a", "b"], ["a"], k=1) == 1.0
        assert recall_at_k(["b", "c", "a"], ["a"], k=2) == 0.0

    def test_empty_gold(self):
        assert recall_at_k(["a"], [], k=5) == 0.0

    def test_empty_both(self):
        assert recall_at_k([], [], k=5) == 0.0

    def test_strips_chunk_suffix(self):
        """Retrieved chunk_ids carry __N suffix; gold titles don't."""
        retrieved = ["TitleA__0", "TitleA__1", "TitleB__0"]
        gold = ["TitleA", "TitleC"]
        assert recall_at_k(retrieved, gold, k=3) == 0.5

    def test_multi_chunk_same_title_counts_once(self):
        """Three chunks of the same gold title still only contribute 1."""
        retrieved = ["TitleA__0", "TitleA__1", "TitleA__2"]
        gold = ["TitleA", "TitleB"]
        assert recall_at_k(retrieved, gold, k=3) == 0.5


class TestSupportingFactsEM:
    def test_exact_match(self):
        pred = [("A", 0), ("B", 1)]
        gold = [("A", 0), ("B", 1)]
        assert supporting_facts_em(pred, gold) is True

    def test_order_independent(self):
        pred = [("B", 1), ("A", 0)]
        gold = [("A", 0), ("B", 1)]
        assert supporting_facts_em(pred, gold) is True

    def test_mismatch(self):
        pred = [("A", 0)]
        gold = [("A", 0), ("B", 1)]
        assert supporting_facts_em(pred, gold) is False


class TestEvaluateAnswers:
    def test_all_correct(self):
        result = evaluate_answers(["Paris", "London"], ["Paris", "London"])
        assert result["em"] == 1.0
        assert result["f1"] == 1.0
        assert result["count"] == 2

    def test_all_wrong(self):
        result = evaluate_answers(["Paris", "London"], ["Tokyo", "Berlin"])
        assert result["em"] == 0.0
        assert result["f1"] == 0.0

    def test_empty(self):
        result = evaluate_answers([], [])
        assert result["em"] == 0.0
        assert result["count"] == 0


class TestLatencyTracker:
    def test_record_and_summary(self):
        tracker = LatencyTracker()
        tracker.record("retrieval", 100.0)
        tracker.record("retrieval", 200.0)
        tracker.record("generation", 500.0)
        summary = tracker.summary()
        assert summary["retrieval"]["mean"] == 150.0
        assert summary["generation"]["mean"] == 500.0

    def test_empty_summary(self):
        tracker = LatencyTracker()
        summary = tracker.summary()
        assert summary == {}

    def test_timer_context(self):
        with LatencyTracker.timer() as t:
            pass
        assert t.elapsed >= 0
