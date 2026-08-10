"""Prometheus instrumentation for the serving layer.

Two things here are easy to get wrong in ways that produce a dashboard which
looks right and is not, so they are handled explicitly.

**Multiprocess.** Under `uvicorn --workers N` (or gunicorn), each worker holds its
own metric registry. A scrape is answered by whichever worker happened to receive
it, so the dashboard shows one arbitrary process's view of the fleet — nothing
errors, the numbers are simply a fraction of reality. The fix is
``PROMETHEUS_MULTIPROC_DIR`` plus the multiprocess collector. This deployment
runs one process per pod (see deploy/README.md), so the single-process path is
the normal one, but the multiprocess path is wired and tested because the failure
mode is silent.

**Gauge aggregation.** Under the multiprocess collector, `Gauge` defaults to
``multiprocess_mode='all'``, which exports one series per PID. For
``queue_depth``, ``inflight`` and ``orphaned_workers`` the fleet-level meaning is
the **sum**, so they declare ``multiprocess_mode='livesum'``. Left at the default
an HPA reading `iterrag_queue_depth` would scale on one worker's queue.

Histogram buckets are tuned to observed latency rather than the client-library
defaults, whose top bucket of 10s would put every saturated request in `+Inf`:

- warm cache hits land sub-millisecond to ~10 ms
- a cold request unloaded is ~250 ms to ~1 s
- a cold request under saturation is ~7.6 s (measured, gil_probe.json)
- the execution deadline is 60 s

so the buckets span 1 ms to 60 s with resolution where the distribution actually
sits.
"""
import os
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Chosen from measurement, not from the library defaults. See module docstring.
_DURATION_BUCKETS = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
    1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 30.0, 60.0,
)
_STAGE_BUCKETS = (
    0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
)

requests_total = Counter(
    "iterrag_requests_total", "HTTP requests by route and status",
    ["route", "status"],
)
request_duration = Histogram(
    "iterrag_request_duration_seconds", "End-to-end request duration",
    ["route"], buckets=_DURATION_BUCKETS,
)
stage_duration = Histogram(
    "iterrag_stage_duration_seconds", "Pipeline stage duration",
    ["stage"], buckets=_STAGE_BUCKETS,
)
cache_hits_total = Counter(
    "iterrag_cache_hits_total", "Cache lookups by tier and outcome",
    ["tier", "outcome"],
)
cancelled_total = Counter(
    # Deliberately NOT folded into an error counter: a client disconnect is not
    # a server fault, and counting it as one would make an error-rate alert fire
    # on user behaviour.
    "iterrag_cancelled_total", "Cancelled requests by cause", ["reason"],
)
shed_total = Counter(
    # Declared but always zero until admission control exists. Kept so the metric
    # name is stable across that change; the dashboard labels it as pending
    # rather than showing a permanently-flat "shed rate" panel that implies
    # shedding is happening and finding none.
    "iterrag_shed_total", "Requests shed by admission control, by reason",
    ["reason"],
)

queue_depth = Gauge(
    "iterrag_queue_depth", "Requests waiting to acquire an execution slot",
    multiprocess_mode="livesum",
)
inflight_requests = Gauge(
    "iterrag_inflight_requests", "Requests currently executing",
    multiprocess_mode="livesum",
)
orphaned_workers = Gauge(
    # A timed-out request releases the semaphore but its worker thread keeps
    # running the uncancellable pipeline call, so effective capacity drops until
    # it finishes. Rising orphan count during load is the failure most likely to
    # cascade, and it is invisible without this.
    "iterrag_orphaned_workers", "Worker threads still running after their "
                                "request timed out",
    multiprocess_mode="livesum",
)
service_ready = Gauge(
    "iterrag_service_ready", "1 when the service is built, warm and not draining",
    multiprocess_mode="livesum",
)


def multiproc_dir() -> str | None:
    return os.environ.get("PROMETHEUS_MULTIPROC_DIR") or None


def render() -> bytes:
    """Exposition output, using the multiprocess collector when configured."""
    d = multiproc_dir()
    if d:
        registry: Any = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=d)
        return generate_latest(registry)
    return generate_latest()


def observe_response(route: str, status: int, duration_s: float) -> None:
    requests_total.labels(route=route, status=str(status)).inc()
    request_duration.labels(route=route).observe(duration_s)


def observe_stages(latency_ms: dict[str, float]) -> None:
    """Record per-stage timings. `total` is skipped — it is the request
    histogram's job, and double-counting it would distort a stage breakdown."""
    for stage, ms in latency_ms.items():
        if stage == "total" or ms is None:
            continue
        stage_duration.labels(stage=stage).observe(float(ms) / 1000.0)


def observe_cache(tier: str, hit: bool) -> None:
    cache_hits_total.labels(tier=tier, outcome="hit" if hit else "miss").inc()


__all__ = [
    "CONTENT_TYPE", "cache_hits_total", "cancelled_total", "inflight_requests",
    "multiproc_dir", "observe_cache", "observe_response", "observe_stages",
    "orphaned_workers", "queue_depth", "render", "requests_total",
    "service_ready", "shed_total", "stage_duration",
]
