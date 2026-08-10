"""Tests for the shared L2 cache, the two-tier wiring and the circuit breaker.

The load-bearing property is the negative one: **a Redis outage must never fail a
request.** Every test that could regress that is here, and the ones needing a real
server skip cleanly when none is running so the default `make test` stays
dependency-free.
"""
import json
from typing import Any

import pytest

from src.serving.cache import TTLCache
from src.serving.rediscache import (
    CACHE_SCHEMA_VERSION,
    CircuitBreaker,
    RedisCache,
    TwoTierCache,
    build_cache,
    cache_key,
)

REDIS_URL = "redis://localhost:6379/15"     # db 15: scratch, never the default


def _redis_available() -> bool:
    try:
        import redis
        redis.Redis.from_url(REDIS_URL, socket_connect_timeout=0.5).ping()
        return True
    except Exception:
        return False


requires_redis = pytest.mark.skipif(
    not _redis_available(), reason="no redis at localhost:6379")


class _BrokenClient:
    """A client that fails every call, like a Redis that has gone away."""

    def __init__(self, exc: type[BaseException] = ConnectionError) -> None:
        self.exc = exc
        self.calls = 0

    def get(self, *_a: Any, **_k: Any) -> Any:
        self.calls += 1
        raise self.exc("redis is down")

    def setex(self, *_a: Any, **_k: Any) -> Any:
        self.calls += 1
        raise self.exc("redis is down")

    def ping(self) -> Any:
        self.calls += 1
        raise self.exc("redis is down")


# ---------------------------------------------------------------------------
# Key schema
# ---------------------------------------------------------------------------
def test_key_is_versioned_and_namespaced():
    k = cache_key("query", "who wrote 1984")
    assert k.startswith(f"iterrag:{CACHE_SCHEMA_VERSION}:query:")
    # sha256 hex, so keys are fixed-length and free of user-controlled bytes.
    assert len(k.rsplit(":", 1)[-1]) == 64


def test_namespaces_do_not_collide():
    assert cache_key("query", "x") != cache_key("subquery", "x")


def test_version_bump_orphans_old_entries():
    """A prompt or pipeline change makes cached values wrong, not merely stale,
    and a shared cache outlives the deploy that wrote it."""
    import src.serving.rediscache as rc
    before = cache_key("query", "x")
    original = rc.CACHE_SCHEMA_VERSION
    try:
        rc.CACHE_SCHEMA_VERSION = "v2"
        assert cache_key("query", "x") != before
    finally:
        rc.CACHE_SCHEMA_VERSION = original


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------
def test_breaker_opens_after_threshold_failures():
    b = CircuitBreaker(threshold=3)
    for _ in range(2):
        b.record_failure()
    assert not b.is_open
    b.record_failure()
    assert b.is_open
    assert b.stats()["trips"] == 1


def test_success_resets_the_breaker():
    b = CircuitBreaker(threshold=2)
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert not b.is_open, "failure count should have reset on success"


def test_backoff_grows_but_is_capped():
    b = CircuitBreaker(threshold=1, base_backoff_s=1.0, max_backoff_s=4.0)
    import time as _t
    for _ in range(10):
        b.record_failure()
    remaining = b._open_until - _t.monotonic()
    assert remaining <= 4.0 + 0.1, "backoff must stay capped"


# ---------------------------------------------------------------------------
# A dead Redis must degrade, never raise
# ---------------------------------------------------------------------------
def test_get_returns_none_instead_of_raising_when_redis_is_down():
    c = RedisCache(url="", namespace="query", client=_BrokenClient())
    assert c.get("k") is None
    assert c.stats()["errors"] == 1


def test_put_swallows_failures():
    c = RedisCache(url="", namespace="query", client=_BrokenClient())
    c.put("k", {"a": 1})              # must not raise
    assert c.stats()["errors"] == 1


def test_open_breaker_stops_calling_the_dead_server():
    """Without this, every request pays a connection timeout — turning a cache
    miss into added latency on the hot path, which is worse than no cache."""
    client = _BrokenClient()
    c = RedisCache(url="", namespace="query", client=client,
                   breaker=CircuitBreaker(threshold=2))
    for _ in range(10):
        c.get("k")
    assert client.calls == 2, f"kept calling a dead server ({client.calls} times)"
    assert c.stats()["skipped_circuit_open"] >= 1


def test_two_tier_still_serves_from_l1_while_l2_is_down():
    """The whole point: an outage degrades to local-cache behaviour, which is
    exactly the behaviour with no Redis configured at all."""
    l1 = TTLCache(max_size=16, ttl_s=60)
    l2 = RedisCache(url="", namespace="query", client=_BrokenClient())
    tier = TwoTierCache(l1, l2)

    tier.put("k", {"answer": "cached"})
    assert tier.get("k") == {"answer": "cached"}     # served from L1
    assert tier.stats()["l2"]["errors"] > 0          # and L2 really was failing


def test_undecodable_entry_is_a_miss_not_an_error():
    class Garbage:
        def get(self, *_a, **_k):
            return b"\xff\xfe not json"

        def setex(self, *_a, **_k):
            return True

    c = RedisCache(url="", namespace="query", client=Garbage())
    assert c.get("k") is None


def test_unserialisable_value_is_skipped_rather_than_raised():
    class Recorder:
        def __init__(self):
            self.sets = 0

        def setex(self, *_a, **_k):
            self.sets += 1
            return True

    r = Recorder()
    c = RedisCache(url="", namespace="query", client=r)
    c.put("k", {"fn": lambda: 1})      # not JSON-serialisable; default=str saves it
    # Either it serialised via default=str or it was skipped — but never raised.
    assert r.sets <= 1


# ---------------------------------------------------------------------------
# Two-tier semantics
# ---------------------------------------------------------------------------
def test_l2_hit_promotes_into_l1():
    l1 = TTLCache(max_size=16, ttl_s=60)

    class Warm:
        def get(self, *_a, **_k):
            return json.dumps({"answer": "from-l2"}).encode()

        def setex(self, *_a, **_k):
            return True

    tier = TwoTierCache(l1, RedisCache(url="", namespace="query", client=Warm()))
    assert tier.get("k") == {"answer": "from-l2"}
    assert l1.get("k") == {"answer": "from-l2"}, "L2 hit did not populate L1"


def test_stats_report_both_tiers_separately():
    """Merged rates would hide the difference between 'working set fits locally'
    and 'both tiers are working hard'."""
    tier = TwoTierCache(TTLCache(max_size=4, ttl_s=60),
                        RedisCache(url="", namespace="q", client=_BrokenClient()))
    s = tier.stats()
    assert "l1_hit_rate" in s and "l2_hit_rate" in s
    assert "l1" in s and "l2" in s


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
def test_default_backend_is_memory(monkeypatch):
    monkeypatch.delenv("SERVE_CACHE_BACKEND", raising=False)
    assert isinstance(build_cache("query", 128, 60), TTLCache)


def test_redis_backend_falls_back_to_memory_when_unreachable(monkeypatch):
    """A cache is an optimisation. Refusing to boot over one would turn a
    degraded dependency into an outage."""
    monkeypatch.setenv("SERVE_CACHE_BACKEND", "redis")
    monkeypatch.setenv("SERVE_REDIS_URL", "redis://127.0.0.1:6390/0")   # nothing there
    assert isinstance(build_cache("query", 128, 60), TTLCache)


# ---------------------------------------------------------------------------
# Against a real Redis
# ---------------------------------------------------------------------------
@requires_redis
def test_roundtrip_against_real_redis():
    c = RedisCache(url=REDIS_URL, namespace="test-roundtrip", ttl_s=30)
    c.put("hello", {"answer": "world", "sources": []})
    assert c.get("hello") == {"answer": "world", "sources": []}
    assert c.stats()["hits"] == 1


@requires_redis
def test_two_processes_share_the_cache():
    """The point of the shared tier: a second process (or replica) gets a warm
    cache it never populated. With N processes on one host — which is how this
    scales, because the bottleneck is the GIL — that is N cold caches avoided."""
    writer = TwoTierCache(TTLCache(max_size=8, ttl_s=60),
                          RedisCache(url=REDIS_URL, namespace="shared", ttl_s=30))
    reader = TwoTierCache(TTLCache(max_size=8, ttl_s=60),
                          RedisCache(url=REDIS_URL, namespace="shared", ttl_s=30))

    writer.put("q1", {"answer": "shared-answer"})
    # reader's L1 has never seen this key.
    assert reader.l1.get("q1") is None
    assert reader.get("q1") == {"answer": "shared-answer"}
    assert reader.stats()["l2_hit_rate"] > 0


@requires_redis
def test_ttl_is_applied_in_redis():
    import redis
    c = RedisCache(url=REDIS_URL, namespace="ttl-test", ttl_s=30)
    c.put("k", {"v": 1})
    raw = redis.Redis.from_url(REDIS_URL)
    assert 0 < raw.ttl(cache_key("ttl-test", "k")) <= 30
