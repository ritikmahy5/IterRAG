"""Shared L2 cache over Redis, behind the existing `TTLCache` interface.

**Why this matters more than it first looked.** The original argument was
multi-replica: N replicas means N cold caches. The capacity investigation made it
sharper — the deployment scales by *processes* because the bottleneck is the GIL,
so N cold caches happen on a **single host** too. Sharing the cache is therefore
worth something even before a second pod exists.

Three properties are load-bearing:

- **A Redis outage must never fail a request.** Every call is wrapped, and a
  circuit breaker stops hammering a dead server. On failure the request degrades
  to L1-only, which is exactly the behaviour without Redis configured at all — so
  the worst case is the current behaviour, not an error.
- **Keys are versioned.** `iterrag:v1:{namespace}:{sha256}`. A prompt or pipeline
  change makes cached answers wrong rather than merely stale, and a shared cache
  outlives the deploy that wrote it. Bumping `CACHE_SCHEMA_VERSION` orphans the
  old entries instead of serving them.
- **Values are JSON, not pickle.** A cache reachable over the network must not be
  a deserialisation gadget: `pickle.loads` on attacker-influenced bytes is remote
  code execution. Everything cached here (answers, sources, retrieval results) is
  already JSON-shaped.
"""
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# Bump on any prompt or pipeline change that alters what a cached value means.
# Stale entries then become unreachable rather than wrong.
CACHE_SCHEMA_VERSION = "v1"


def cache_key(namespace: str, raw: str) -> str:
    """`iterrag:v1:{namespace}:{sha256}`.

    Hashed rather than raw: questions are unbounded user input, and Redis keys
    are better kept short, fixed-length and free of newlines or binary. sha256
    over the already-normalised text, so the digest matches the in-process key.
    """
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"iterrag:{CACHE_SCHEMA_VERSION}:{namespace}:{digest}"


class CircuitBreaker:
    """Stop calling a failing dependency; retry on a backoff.

    Without this, a Redis outage costs every request a connection timeout —
    turning a cache miss (fast) into added latency on the hot path, which is
    strictly worse than having no cache at all.
    """

    def __init__(self, threshold: int = 5, base_backoff_s: float = 0.5,
                 max_backoff_s: float = 30.0) -> None:
        self.threshold = threshold
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._open_until = 0.0
        self.trips = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.threshold:
                # Exponential backoff past the threshold, capped. Counting from
                # the threshold rather than from zero keeps the first reopen
                # attempt quick.
                over = self._consecutive_failures - self.threshold
                backoff = min(self.base_backoff_s * (2 ** over), self.max_backoff_s)
                self._open_until = time.monotonic() + backoff
                self.trips += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "open": time.monotonic() < self._open_until,
                "consecutive_failures": self._consecutive_failures,
                "trips": self.trips,
            }


class RedisCache:
    """L2 cache with the same `get`/`put`/`stats` surface as `TTLCache`."""

    def __init__(self, url: str, namespace: str, ttl_s: float = 300.0,
                 socket_timeout_s: float = 0.25,
                 breaker: CircuitBreaker | None = None,
                 client: Any = None) -> None:
        self.namespace = namespace
        self.ttl_s = ttl_s
        self.breaker = breaker or CircuitBreaker()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.errors = 0
        self.skipped_open = 0

        if client is not None:
            self._client = client
        else:
            import redis
            # Short timeouts on purpose: this sits on the request path, and a
            # slow cache is worse than no cache. Failing fast feeds the breaker.
            self._client = redis.Redis.from_url(
                url, socket_timeout=socket_timeout_s,
                socket_connect_timeout=socket_timeout_s,
                retry_on_timeout=False, decode_responses=False,
            )

    def get(self, key: str) -> Any | None:
        if self.breaker.is_open:
            with self._lock:
                self.skipped_open += 1
                self.misses += 1
            return None
        try:
            raw = self._client.get(cache_key(self.namespace, key))
            self.breaker.record_success()
        except Exception:
            self.breaker.record_failure()
            with self._lock:
                self.errors += 1
                self.misses += 1
            logger.debug("redis get failed; degrading to local cache", exc_info=True)
            return None

        if raw is None:
            with self._lock:
                self.misses += 1
            return None
        try:
            value = json.loads(raw)
        except Exception:
            # A corrupt or schema-drifted entry is a miss, not an error the
            # caller should see.
            with self._lock:
                self.misses += 1
            logger.debug("undecodable cache entry; treating as miss", exc_info=True)
            return None
        with self._lock:
            self.hits += 1
        return value

    def put(self, key: str, value: Any) -> None:
        if self.breaker.is_open:
            with self._lock:
                self.skipped_open += 1
            return
        try:
            payload = json.dumps(value, default=str).encode("utf-8")
        except Exception:
            logger.debug("value is not JSON-serialisable; not caching", exc_info=True)
            return
        try:
            self._client.setex(cache_key(self.namespace, key),
                               max(1, int(self.ttl_s)), payload)
            self.breaker.record_success()
        except Exception:
            self.breaker.record_failure()
            with self._lock:
                self.errors += 1
            logger.debug("redis put failed; entry not shared", exc_info=True)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0,
                "errors": self.errors, "skipped_circuit_open": self.skipped_open,
                "breaker": self.breaker.stats(),
            }

    def ping(self) -> bool:
        try:
            self._client.ping()
            self.breaker.record_success()
            return True
        except Exception:
            self.breaker.record_failure()
            return False


class TwoTierCache:
    """In-process L1 in front of a shared L2, with the `TTLCache` surface.

    L1 hit -> return. L1 miss -> L2; on an L2 hit, populate L1 so the next
    lookup is local. A write goes to both.

    L1 exists because a process-local dict lookup is ~microseconds against a
    Redis round trip of ~hundreds of microseconds even when healthy — and
    because it is what the service falls back to when L2 is unreachable.
    """

    def __init__(self, l1: Any, l2: Any) -> None:
        self.l1 = l1
        self.l2 = l2

    def get(self, key: str) -> Any | None:
        value = self.l1.get(key)
        if value is not None:
            return value
        value = self.l2.get(key)
        if value is not None:
            self.l1.put(key, value)     # promote, so the next hit is local
        return value

    def put(self, key: str, value: Any) -> None:
        self.l1.put(key, value)
        self.l2.put(key, value)

    def stats(self) -> dict[str, Any]:
        l1, l2 = self.l1.stats(), self.l2.stats()
        # Reported per tier rather than merged: a high L1 rate with a low L2 rate
        # means the working set fits locally, which is a different situation from
        # both being high, and merging them would hide that.
        return {
            "l1": l1, "l2": l2,
            "l1_hit_rate": l1.get("hit_rate", 0.0),
            "l2_hit_rate": l2.get("hit_rate", 0.0),
            "hits": l1.get("hits", 0) + l2.get("hits", 0),
            "misses": l2.get("misses", 0),
            "size": l1.get("size", 0),
        }


def build_cache(namespace: str, max_size: int, ttl_s: float) -> Any:
    """Return a `TTLCache` or a `TwoTierCache`, per `SERVE_CACHE_BACKEND`.

    Defaults to `memory` so nothing new is required to run locally or in CI. If
    `redis` is selected but unreachable at startup, this logs and falls back to
    memory rather than refusing to boot: a cache is an optimisation, and failing
    to start over one would turn a degraded dependency into an outage.
    """
    from src.serving.cache import TTLCache

    backend = os.environ.get("SERVE_CACHE_BACKEND", "memory").strip().lower()
    l1 = TTLCache(max_size=max_size, ttl_s=ttl_s)
    if backend != "redis":
        return l1

    url = os.environ.get("SERVE_REDIS_URL", "redis://localhost:6379/0")
    l1_size = int(os.environ.get("SERVE_L1_CACHE_SIZE", str(max(64, max_size // 8))))
    l1_ttl = float(os.environ.get("SERVE_L1_CACHE_TTL", str(min(ttl_s, 60.0))))
    l1 = TTLCache(max_size=l1_size, ttl_s=l1_ttl)

    try:
        l2 = RedisCache(url=url, namespace=namespace, ttl_s=ttl_s)
        if not l2.ping():
            raise ConnectionError(f"redis not reachable at {url}")
    except Exception:
        logger.warning(
            "SERVE_CACHE_BACKEND=redis but %s is unreachable; using local cache "
            "only. The service is fully functional, just without a shared tier.",
            url, exc_info=True,
        )
        return TTLCache(max_size=max_size, ttl_s=ttl_s)

    logger.info("two-tier cache enabled",
                extra={"namespace": namespace, "l1_size": l1_size,
                       "l1_ttl_s": l1_ttl, "l2_ttl_s": ttl_s, "url": url})
    return TwoTierCache(l1, l2)
