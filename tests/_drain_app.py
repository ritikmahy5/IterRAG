"""Real serving app with a fake slow Service, for out-of-process lifecycle tests.

The drain test has to send a genuine SIGTERM to a genuine uvicorn process — an
in-process TestClient cannot exercise signal handling or the shutdown sequence.
Running the real `src.serving.app` would mean a full corpus + model build per
test, so this module injects a fake Service with a controllable sleep instead.
Everything under test (lifespan, signal handler, drain loop, probes) is the real
implementation.

Run as: uvicorn tests._drain_app:app
"""
import os
import time
from typing import Any

from src.serving.app import app

SLEEP_S = float(os.environ.get("DRAIN_TEST_SLEEP_S", "3"))


class SlowFakeService:
    ready = True
    sample_questions = ["q0", "q1"]

    def answer(self, question: str, use_cache: bool = True,
               deadline: float | None = None) -> dict[str, Any]:
        time.sleep(SLEEP_S)
        return {
            "answer": f"done:{question}",
            "sources": [],
            "latency_ms": {"planning": 0.0, "retrieval": 0.0, "reasoning": 0.0,
                           "synthesis": 0.0, "total": SLEEP_S * 1000},
            "cache_hit": False,
        }


app.state.service = SlowFakeService()
