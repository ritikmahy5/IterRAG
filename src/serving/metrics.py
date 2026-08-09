"""Thread-safe cumulative serving metrics with per-stage running percentiles.

FastAPI's threadpool uses real OS threads, so the shared counters/buffers are
guarded by an explicit lock — read-modify-write on them is not safe to leave to
GIL luck (review #6). Percentiles are computed over a bounded window per stage.
"""
import threading
from collections import deque

_STAGES = ("planning", "retrieval", "reasoning", "synthesis", "total")


def _percentile(sorted_vals, q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(q * len(sorted_vals)), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 2)


class ServingMetrics:
    def __init__(self, window: int = 10000):
        self._lock = threading.Lock()
        self.requests = 0
        self.cache_hits = 0
        self.errors = 0
        # Cancellations are counted by reason and kept OUT of `errors`. A user
        # hitting stop raises the same asyncio.CancelledError as a shutdown
        # deadline, and folding client disconnects into the error rate would
        # poison the CI error-rate gate with things that are not server faults.
        self.cancelled: dict[str, int] = {}
        self._stage_samples: dict[str, deque[float]] = {
            s: deque(maxlen=window) for s in _STAGES
        }

    def record(self, latency_ms: dict[str, float], cache_hit: bool) -> None:
        with self._lock:
            self.requests += 1
            if cache_hit:
                self.cache_hits += 1
            for stage in _STAGES:
                v = latency_ms.get(stage)
                if v is not None:
                    self._stage_samples[stage].append(v)

    def record_error(self) -> None:
        with self._lock:
            self.requests += 1
            self.errors += 1

    def record_cancelled(self, reason: str) -> None:
        """Count a cancelled request. Not an error; see `cancelled` above."""
        with self._lock:
            self.requests += 1
            self.cancelled[reason] = self.cancelled.get(reason, 0) + 1

    def snapshot(self) -> dict:
        with self._lock:
            stages = {}
            for stage, samples in self._stage_samples.items():
                sv = sorted(samples)
                stages[stage] = {
                    "p50": _percentile(sv, 0.50),
                    "p95": _percentile(sv, 0.95),
                    "p99": _percentile(sv, 0.99),
                    "n": len(sv),
                }
            return {
                "requests": self.requests,
                "errors": self.errors,
                "cancelled": dict(self.cancelled),
                "cache_hits": self.cache_hits,
                "cache_hit_rate": (self.cache_hits / self.requests) if self.requests else 0.0,
                "latency_ms": stages,
            }
