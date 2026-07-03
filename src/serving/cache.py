"""Caches for the serving layer.

- TTLCache: thread-safe, bounded, TTL-expiring LRU used for (a) the exact-match
  query→response cache and (b) the sub-query→retrieval-results cache.
- CachingRetriever: transparent proxy around HybridRetriever that memoizes
  `search(sub_query)` results, so repeated bridge sub-queries across requests skip
  re-retrieval. Delegates every other attribute (e.g. `.dense`, used by the
  pipeline's reranker) to the wrapped retriever, so the pipeline is unaware of it.
"""
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from src.evaluation.metrics import normalize_text


class TTLCache:
    def __init__(self, max_size: int = 1024, ttl_s: float = 300.0):
        self.max_size = max_size
        self.ttl_s = ttl_s
        self._store: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            expiry, value = item
            if expiry < now:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)  # LRU touch
            self.hits += 1
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = (time.time() + self.ttl_s, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)  # evict LRU

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "hits": self.hits, "misses": self.misses, "size": len(self._store),
                "hit_rate": (self.hits / total) if total else 0.0,
            }


class CachingRetriever:
    """Wraps a retriever, memoizing search() by normalized sub-query."""

    def __init__(self, retriever, cache: TTLCache):
        self._retriever = retriever
        self._cache = cache

    def search(self, query: str):
        key = normalize_text(query)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        results = self._retriever.search(query)
        self._cache.put(key, results)
        return results

    def __getattr__(self, name):
        # Delegate everything else (e.g. `.dense` for the reranker) to the wrapped
        # retriever. Only invoked for attributes not found on self.
        return getattr(self._retriever, name)
