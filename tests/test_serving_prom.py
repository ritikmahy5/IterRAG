"""Tests for the Prometheus exposition and the /metrics -> /stats split.

The route move is a rename, so the existing JSON assertions were repointed at
/stats rather than deleted. What is new here is the exposition itself, plus the
two things that fail *silently* if they are wrong:

- gauges must declare `multiprocess_mode='livesum'`, or under multiple workers an
  HPA reading `iterrag_queue_depth` scales on one arbitrary process's queue while
  the dashboard looks entirely plausible;
- histogram buckets must reach past the execution deadline, or every saturated
  request lands in `+Inf` and p99 becomes unreadable exactly when it matters.
"""
import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving import prom


class _FakeService:
    ready = True
    sample_questions = ["q0"]

    def answer(self, question, use_cache=True, deadline=None):
        return {
            "answer": f"a:{question}", "sources": [],
            "latency_ms": {"planning": 1.0, "retrieval": 2.0, "reasoning": 0.0,
                           "synthesis": 3.0, "total": 6.0},
            "cache_hit": False,
        }


@pytest.fixture
def client():
    app_module.app.state.service = _FakeService()
    with TestClient(app_module.app) as c:
        yield c
    for attr in ("service", "service_factory"):
        if hasattr(app_module.app.state, attr):
            delattr(app_module.app.state, attr)


# ---------------------------------------------------------------------------
# The route split
# ---------------------------------------------------------------------------
def test_metrics_serves_prometheus_exposition(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "version=0.0.4" in r.headers["content-type"]
    body = r.text
    # Exposition format, not JSON.
    assert body.lstrip().startswith("#")
    assert "# HELP" in body and "# TYPE" in body


def test_stats_still_serves_the_json_snapshot(client):
    r = client.get("/stats")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert {"requests", "errors", "cache_hits", "latency_ms"} <= set(body)


@pytest.mark.parametrize("metric", [
    "iterrag_requests_total",
    "iterrag_request_duration_seconds",
    "iterrag_stage_duration_seconds",
    "iterrag_cache_hits_total",
    "iterrag_queue_depth",
    "iterrag_inflight_requests",
    "iterrag_orphaned_workers",
    "iterrag_service_ready",
])
def test_expected_metric_names_are_present(client, metric):
    client.post("/query", json={"question": "warm the counters"})
    assert metric in client.get("/metrics").text


# ---------------------------------------------------------------------------
# Silent-failure guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gauge", ["queue_depth", "inflight_requests",
                                   "orphaned_workers", "service_ready"])
def test_gauges_use_livesum_so_they_sum_across_workers(gauge):
    """Left at the default ('all'), the multiprocess collector exports one series
    per PID and an HPA would scale on one worker's view of the fleet."""
    g = getattr(prom, gauge)
    assert g._multiprocess_mode == "livesum", (
        f"{gauge} must be livesum; 'all' silently under-reports the fleet")


def test_duration_buckets_cover_the_execution_deadline():
    """The client default tops out at 10s. The execution deadline is 60s and a
    saturated request measures ~7.6s, so default buckets would put the entire
    interesting range in +Inf."""
    buckets = prom.request_duration._upper_bounds
    assert max(b for b in buckets if b != float("inf")) >= app_module.TIMEOUT_S
    # Resolution where the distribution actually sits: sub-ms warm hits through
    # ~7.6s saturated requests.
    assert any(b <= 0.001 for b in buckets), "no sub-ms bucket for warm hits"
    assert any(5.0 <= b <= 10.0 for b in buckets), "no bucket near saturated p50"


def test_stage_metric_excludes_total(client):
    """`total` belongs to the request histogram; recording it as a stage too
    would double-count it and distort any stage breakdown."""
    client.post("/query", json={"question": "x"})
    body = client.get("/metrics").text
    stage_lines = [ln for ln in body.splitlines()
                   if ln.startswith("iterrag_stage_duration_seconds_count")]
    assert stage_lines, "no stage observations recorded"
    assert not any('stage="total"' in ln for ln in stage_lines)


def test_request_counter_labels_route_and_status(client):
    client.post("/query", json={"question": "x"})
    client.post("/query", json={"question": ""})        # 422
    body = client.get("/metrics").text
    assert 'route="/query"' in body
    assert 'status="200"' in body
    assert 'status="422"' in body


def test_cancelled_is_not_counted_as_an_error_metric():
    """A client disconnect is user behaviour, not a server fault. It must have
    its own series so an error-rate alert cannot fire on it."""
    assert "iterrag_cancelled_total" in prom.render().decode()


def test_shed_metric_exists_but_is_zero_until_admission_control(client):
    """Declared so the name is stable across the change that starts using it.
    Zero here is correct: nothing sheds yet."""
    body = client.get("/metrics").text
    assert "iterrag_shed_total" in body
    shed = [ln for ln in body.splitlines()
            if ln.startswith("iterrag_shed_total") and not ln.startswith("#")]
    assert all(ln.rsplit(" ", 1)[-1] in ("0.0", "0") for ln in shed)


# ---------------------------------------------------------------------------
# Multiprocess collector
# ---------------------------------------------------------------------------
def test_render_uses_the_multiprocess_collector_when_configured(tmp_path, monkeypatch):
    """With PROMETHEUS_MULTIPROC_DIR set, exposition must come from the
    multiprocess collector reading every worker's files — not from this
    process's in-memory registry, which would report one worker's view of the
    fleet while looking completely normal."""
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    assert prom.multiproc_dir() == str(tmp_path)
    # Empty dir -> valid but empty exposition, and crucially NOT this process's
    # metrics leaking through.
    out = prom.render().decode()
    assert "iterrag_requests_total" not in out


def test_render_uses_the_default_registry_when_not_configured(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    assert prom.multiproc_dir() is None
    assert "iterrag_" in prom.render().decode()
