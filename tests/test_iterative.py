from src.pipeline.iterative import iterative_retrieve_reason


def test_iterative_uses_reasoning_as_next_query_and_accumulates():
    """The bridge doc is only reachable by the *reasoning* query, not the question.
    Verify the loop retrieves it on the second hop and collects both docs."""
    film_doc = [{"title": "Film X", "text": "Film X was directed by Jane Doe."}]
    bridge_doc = [{"title": "Jane Doe", "text": "Jane Doe was born in 1970."}]

    def retrieve_fn(query, k):
        # The bridge entity "Jane" only appears in the *reasoning* sentence, never
        # in the question — so hop 2 is reachable only via interleaved retrieval.
        return bridge_doc if "jane" in query.lower() else film_doc

    calls = {"n": 0}

    def generate_fn(prompt):
        calls["n"] += 1
        # Hop 1: name the bridge entity. Hop 2: answer.
        return "The film was directed by Jane Doe." if calls["n"] == 1 else "So the answer is: 1970."

    docs, reasoning = iterative_retrieve_reason(
        "When was the director of that 1971 movie born?", retrieve_fn, generate_fn,
        max_iter=3, top_k=5,
    )
    titles = {d["title"] for d in docs}
    assert "Film X" in titles and "Jane Doe" in titles   # both hops collected
    assert "answer is" in reasoning[-1].lower()           # stopped on answer signal
    assert calls["n"] == 2                                 # stopped early, not max_iter


def test_iterative_respects_step_budget():
    def retrieve_fn(query, k):
        return [{"title": "A", "text": "irrelevant"}]

    def generate_fn(prompt):
        return "still thinking, no conclusion yet"   # never signals an answer

    docs, reasoning = iterative_retrieve_reason(
        "q", retrieve_fn, generate_fn, max_iter=4, top_k=3,
    )
    assert len(reasoning) == 4   # ran the full budget
