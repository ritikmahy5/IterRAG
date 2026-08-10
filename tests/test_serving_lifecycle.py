"""Regression tests for the Phase 1 serving lifecycle work.

One section per defect fixed:

1. non-blocking startup          5. error taxonomy
2. probe split (livez/readyz)    6. input validation
3. graceful drain on SIGTERM     7. request ids + queue-backed request log
4. timeout status code

The app object is a module-level singleton, so every test resets `app.state`
rather than trusting the previous test to have left it clean.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeService:
    ready = True
    sample_questions = ["q0"]

    def __init__(self, answer_delay_s: float = 0.0, raises: BaseException | None = None):
        self.answer_delay_s = answer_delay_s
        self.raises = raises
        self.calls = 0

    def answer(self, question, use_cache=True, deadline=None):
        self.calls += 1
        if self.answer_delay_s:
            time.sleep(self.answer_delay_s)
        if self.raises is not None:
            raise self.raises
        return {
            "answer": f"a:{question}", "sources": [],
            "latency_ms": {"planning": 1.0, "retrieval": 2.0, "reasoning": 0.0,
                           "synthesis": 3.0, "total": 6.0},
            "cache_hit": False,
        }


@pytest.fixture(autouse=True)
def _reset_app_state():
    """The FastAPI app is a singleton; clear injected state around each test."""
    for attr in ("service", "service_factory"):
        if hasattr(app_module.app.state, attr):
            delattr(app_module.app.state, attr)
    yield
    for attr in ("service", "service_factory"):
        if hasattr(app_module.app.state, attr):
            delattr(app_module.app.state, attr)


def _client(service=None, raise_server_exceptions=True):
    if service is not None:
        app_module.app.state.service = service
    return TestClient(app_module.app,
                      raise_server_exceptions=raise_server_exceptions)


# ---------------------------------------------------------------------------
# 1 + 2. Non-blocking startup, and the /livez vs /readyz split.
# ---------------------------------------------------------------------------
def test_readyz_503_during_slow_init_while_livez_stays_200():
    """The event loop must not be blocked by the model build: the app answers
    probes while the Service is still being constructed on a background thread."""
    release = threading.Event()
    built = _FakeService()

    def slow_factory():
        assert release.wait(timeout=20), "factory never released"
        return built

    app_module.app.state.service_factory = slow_factory

    with TestClient(app_module.app) as c:
        # Still building: alive but not ready.
        assert c.get("/livez").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503
        assert r.json()["ready"] is False
        assert r.headers.get("retry-after") is not None
        # Work is refused while not ready, and refused retryably.
        q = c.post("/query", json={"question": "hi"})
        assert q.status_code == 503

        release.set()
        for _ in range(200):
            if c.get("/readyz").status_code == 200:
                break
            time.sleep(0.05)
        assert c.get("/readyz").status_code == 200
        assert c.get("/readyz").json()["ready"] is True


def test_livez_does_not_depend_on_service():
    """/livez answers even with no service at all — it is a process check."""
    with TestClient(app_module.app) as c:
        assert c.get("/livez").status_code == 200
        assert c.get("/livez").json()["status"] == "alive"


def test_healthz_is_an_alias_of_readyz():
    """Kept for backwards compatibility with the existing load test."""
    with _client(_FakeService()) as c:
        h, r = c.get("/healthz"), c.get("/readyz")
        assert h.status_code == r.status_code == 200
        assert h.json()["ready"] is r.json()["ready"] is True


# ---------------------------------------------------------------------------
# 4. Timeout returns 503 + Retry-After, degraded body preserved.
# ---------------------------------------------------------------------------
def test_timeout_returns_503_with_retry_after_and_degraded_body(monkeypatch):
    monkeypatch.setattr(app_module, "TIMEOUT_S", 0.2)
    with _client(_FakeService(answer_delay_s=2.0)) as c:
        r = c.post("/query", json={"question": "slow one"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "1"
    body = r.json()
    assert body["degraded"] is True
    assert body["answer"] == ""
    assert set(body["latency_ms"]) == {"planning", "retrieval", "reasoning",
                                       "synthesis", "total"}


def test_successful_query_is_not_degraded():
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": "fast one"})
    assert r.status_code == 200
    assert r.json()["degraded"] is False


# ---------------------------------------------------------------------------
# 5. Error taxonomy.
# ---------------------------------------------------------------------------
def test_unexpected_exception_is_500_without_leaking_internals():
    svc = _FakeService(raises=RuntimeError("secret internal detail /srv/models/x"))
    with _client(svc, raise_server_exceptions=False) as c:
        r = c.post("/query", json={"question": "boom"})
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["request_id"]
    blob = json.dumps(body)
    assert "secret internal detail" not in blob
    assert "Traceback" not in blob


def test_overload_maps_to_503():
    from src.serving.errors import ServiceOverloaded
    with _client(_FakeService(raises=ServiceOverloaded("queue full")),
                 raise_server_exceptions=False) as c:
        r = c.post("/query", json={"question": "x"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "overloaded"
    assert r.headers.get("retry-after") is not None


def test_upstream_timeout_maps_to_504():
    from src.serving.errors import UpstreamTimeout
    with _client(_FakeService(raises=UpstreamTimeout("generator API stalled")),
                 raise_server_exceptions=False) as c:
        r = c.post("/query", json={"question": "x"})
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "upstream_timeout"


# ---------------------------------------------------------------------------
# 6. Input validation.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_empty_question_is_422(question):
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": question})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_failed"


def test_overlong_question_is_422():
    too_long = "a" * (app_module.MAX_QUESTION_CHARS + 1)
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": too_long})
    assert r.status_code == 422


def test_question_at_the_limit_is_accepted():
    at_limit = "a" * app_module.MAX_QUESTION_CHARS
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": at_limit})
    assert r.status_code == 200


def test_missing_question_field_is_422():
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"no_cache": True})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# 7. Request IDs and the queue-backed request log.
# ---------------------------------------------------------------------------
def test_request_id_is_generated_when_absent():
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": "x"})
    assert r.headers.get("x-request-id")


def test_request_id_is_propagated_when_supplied():
    with _client(_FakeService()) as c:
        r = c.post("/query", json={"question": "x"},
                   headers={"X-Request-ID": "caller-supplied-123"})
    assert r.headers["x-request-id"] == "caller-supplied-123"


def test_request_id_appears_in_error_body():
    with _client(_FakeService(raises=RuntimeError("x")),
                 raise_server_exceptions=False) as c:
        r = c.post("/query", json={"question": "x"},
                   headers={"X-Request-ID": "trace-me"})
    assert r.json()["error"]["request_id"] == "trace-me"


def test_reqlog_writer_is_single_threaded_and_lossless(tmp_path):
    """Every record from many concurrent producers lands, one JSON object per
    line — the property the old per-request open()/write()/close() did not have."""
    from src.serving.reqlog import RequestLogWriter

    path = tmp_path / "requests.jsonl"
    w = RequestLogWriter(path, flush_interval_s=0.05)
    n_threads, per_thread = 8, 200

    def produce(tid):
        for i in range(per_thread):
            w.write({"tid": tid, "i": i, "q": "x" * 50})

    threads = [threading.Thread(target=produce, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    w.close(timeout=10)

    lines = path.read_text().splitlines()
    assert len(lines) == n_threads * per_thread
    parsed = [json.loads(ln) for ln in lines]          # no torn/interleaved lines
    assert len({(p["tid"], p["i"]) for p in parsed}) == n_threads * per_thread
    assert w.stats()["dropped"] == 0


def test_reqlog_writer_drops_rather_than_blocks_when_full(tmp_path):
    """Observability must never apply backpressure to serving."""
    from src.serving.reqlog import RequestLogWriter

    w = RequestLogWriter(tmp_path / "r.jsonl", max_queue=4, flush_interval_s=5)
    w._thread.join(0)          # writer is alive; we simply overwhelm the queue
    for i in range(500):
        w.write({"i": i})
    assert w.stats()["dropped"] > 0
    w.close(timeout=5)


def test_reqlog_writer_survives_unwritable_path(tmp_path):
    """A bad log path degrades to no logging, it does not raise into serving."""
    from src.serving.reqlog import RequestLogWriter

    bad = tmp_path / "nope"
    bad.write_text("i am a file, not a directory")
    w = RequestLogWriter(bad / "sub" / "r.jsonl")
    w.write({"a": 1})          # must not raise
    w.close(timeout=5)


# ---------------------------------------------------------------------------
# 3. Graceful drain on SIGTERM. Out-of-process: an in-process TestClient cannot
#    exercise signal handling or uvicorn's shutdown sequence.
# ---------------------------------------------------------------------------
def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.slow
def test_sigterm_drains_inflight_request_instead_of_dropping_it(tmp_path):
    port = _free_port()
    log = tmp_path / "server.log"
    env = {**os.environ, "DRAIN_TEST_SLEEP_S": "4", "SERVE_DRAIN_TIMEOUT_S": "30",
           "PYTHONPATH": str(REPO_ROOT)}
    with log.open("w") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests._drain_app:app",
             "--port", str(port), "--log-level", "warning"],
            cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            if proc.poll() is not None:
                pytest.fail(f"server died at boot:\n{log.read_text()[-2000:]}")
            try:
                if httpx.get(f"{base}/readyz", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        else:
            pytest.fail("server never became ready")

        result = {}

        def do_request():
            try:
                r = httpx.post(f"{base}/query", json={"question": "drain me"},
                               timeout=60)
                result["status"] = r.status_code
                result["body"] = r.json()
            except Exception as exc:                     # pragma: no cover
                result["error"] = repr(exc)

        t = threading.Thread(target=do_request)
        t.start()
        time.sleep(1.5)                                  # ensure it is in flight

        proc.terminate()                                 # SIGTERM

        # Readiness must flip immediately, while the in-flight request continues.
        try:
            assert httpx.get(f"{base}/readyz", timeout=2).status_code == 503
        except httpx.HTTPError:
            pass   # server may already have closed the listener; acceptable

        t.join(timeout=60)
        proc.wait(timeout=60)

        assert "error" not in result, f"in-flight request failed: {result}"
        assert result["status"] == 200, f"expected drain, got {result}"
        assert result["body"]["answer"] == "done:drain me"
        assert "in-flight work resolved" in log.read_text()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _boot(port, log, sleep_s, extra_args=(), env_extra=None):
    env = {**os.environ, "DRAIN_TEST_SLEEP_S": str(sleep_s),
           "PYTHONPATH": str(REPO_ROOT), **(env_extra or {})}
    with log.open("w") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests._drain_app:app",
             "--port", str(port), "--log-level", "warning", *extra_args],
            cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if proc.poll() is not None:
            raise AssertionError(f"server died at boot:\n{log.read_text()[-2000:]}")
        try:
            if httpx.get(f"{base}/readyz", timeout=2).status_code == 200:
                return proc, base
        except Exception:
            pass
        time.sleep(0.25)
    raise AssertionError("server never became ready")


@pytest.mark.slow
def test_client_disconnect_is_not_counted_as_a_server_error(tmp_path):
    """A user hitting stop raises the same CancelledError as a shutdown
    deadline. If that lands in the error counter, CI's error-rate gate fires on
    user behaviour rather than on server faults."""
    proc, base = _boot(_free_port(), tmp_path / "s.log", sleep_s=3)
    try:
        with pytest.raises(httpx.HTTPError):          # client gives up early
            httpx.post(f"{base}/query", json={"question": "abandon me"},
                       timeout=0.6)
        time.sleep(4)                                  # let the worker finish

        m = httpx.get(f"{base}/stats", timeout=5).json()   # JSON moved off /metrics
        assert m["errors"] == 0, f"disconnect counted as an error: {m}"
        # Either uvicorn cancelled the task (counted by reason) or it ran to
        # completion; both are acceptable, an error is not.
        assert m["cancelled"].get("shutdown_deadline", 0) == 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


@pytest.mark.slow
def test_request_abandoned_by_grace_period_gets_503_not_500(tmp_path):
    """When the graceful-shutdown deadline expires, uvicorn cancels outstanding
    request tasks. CancelledError is a BaseException, so it bypasses the
    catch-all Exception handler and the client would receive a bare 500 — a 5xx
    on every rolling restart that overruns its grace period. It must be a 503."""
    port = _free_port()
    log = tmp_path / "server.log"
    env = {**os.environ, "DRAIN_TEST_SLEEP_S": "10", "PYTHONPATH": str(REPO_ROOT)}
    with log.open("w") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "tests._drain_app:app",
             "--port", str(port), "--log-level", "warning",
             "--timeout-graceful-shutdown", "2"],
            cwd=REPO_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            if proc.poll() is not None:
                pytest.fail(f"server died at boot:\n{log.read_text()[-2000:]}")
            try:
                if httpx.get(f"{base}/readyz", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        else:
            pytest.fail("server never became ready")

        result = {}

        def do_request():
            try:
                r = httpx.post(f"{base}/query", json={"question": "too slow"},
                               timeout=60)
                result["status"] = r.status_code
                result["retry_after"] = r.headers.get("retry-after")
            except Exception as exc:                     # pragma: no cover
                result["error"] = repr(exc)

        t = threading.Thread(target=do_request)
        t.start()
        time.sleep(1.5)
        killed_at = time.monotonic()
        proc.terminate()
        t.join(timeout=60)

        # Swallowing CancelledError to answer 503 is a deliberate breach of
        # asyncio's cancellation contract, and the risk it carries is a hung
        # shutdown. Assert the process really does exit, well before the 10s
        # request would have finished naturally.
        exit_code = proc.wait(timeout=30)
        exited_after = time.monotonic() - killed_at
        assert exited_after < 8, (
            f"process took {exited_after:.1f}s to exit after SIGTERM — "
            "the swallowed cancellation is hanging shutdown")
        assert exit_code is not None

        assert "error" not in result, f"request errored outright: {result}"
        assert result["status"] == 503, (
            f"abandoned request must be a retryable 503, got {result}")
        assert result["retry_after"] is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
