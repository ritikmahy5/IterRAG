"""Queue-backed JSONL request log.

Replaces the previous per-request `open()/write()/close()` in `service.py`, which
opened the same file from every worker thread on every request with no lock. That
is three syscalls per request on the hot path, and concurrent appends from
multiple threads are only atomic by accident of buffer size.

Here, request handlers do a non-blocking `put` onto a bounded queue and a single
daemon thread owns the file handle. Two consequences worth stating plainly:

- **Observability can never block serving.** If the queue fills (disk stall, slow
  volume), records are dropped and counted rather than backing up into request
  latency. `dropped` is exposed so the loss is visible instead of silent.
- **Records can be lost on hard kill.** The writer flushes on an interval and on
  `close()`, so a SIGKILL can lose up to one flush window. That is the right
  trade for a request log; it is not an audit log.
"""
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SENTINEL = object()


class RequestLogWriter:
    """Single-writer-thread JSONL appender. Safe to call `write()` from any thread."""

    def __init__(
        self,
        path: str | Path,
        max_queue: int = 10_000,
        flush_interval_s: float = 0.5,
    ) -> None:
        self.path = Path(path)
        self.flush_interval_s = flush_interval_s
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max_queue)
        self._counter_lock = threading.Lock()
        self.dropped = 0
        self.written = 0
        self._closed = False

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            # e.g. a path component is an existing file. The writer thread will
            # fail to open and disable itself; construction must not raise into
            # Service.__init__ and take the whole service down over a log path.
            logger.warning("request log directory unusable at %s; logging disabled",
                           self.path.parent, exc_info=True)
        self._thread = threading.Thread(
            target=self._run, name="reqlog-writer", daemon=True
        )
        self._thread.start()

    def write(self, record: dict[str, Any]) -> None:
        """Enqueue a record. Never blocks, never raises."""
        if self._closed:
            return
        try:
            self._q.put_nowait(record)
        except queue.Full:
            with self._counter_lock:
                self.dropped += 1

    def _run(self) -> None:
        try:
            fh = self.path.open("a")
        except OSError:
            # An unwritable request log must not take the service down.
            logger.warning("request log unopenable at %s; disabling", self.path,
                           exc_info=True)
            return
        with fh:
            pending = 0
            last_flush = time.monotonic()
            while True:
                try:
                    item = self._q.get(timeout=self.flush_interval_s)
                except queue.Empty:
                    item = None
                if item is _SENTINEL:
                    break
                if item is not None:
                    try:
                        fh.write(json.dumps(item, default=str) + "\n")
                        pending += 1
                        with self._counter_lock:
                            self.written += 1
                    except Exception:
                        logger.debug("request log serialisation failed", exc_info=True)
                now = time.monotonic()
                if pending and (now - last_flush >= self.flush_interval_s):
                    fh.flush()
                    pending = 0
                    last_flush = now
            # Drain whatever is still queued before the handle closes.
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is _SENTINEL:
                    continue
                try:
                    fh.write(json.dumps(item, default=str) + "\n")
                    with self._counter_lock:
                        self.written += 1
                except Exception:
                    logger.debug("request log serialisation failed", exc_info=True)
            fh.flush()

    def stats(self) -> dict[str, int]:
        with self._counter_lock:
            return {"written": self.written, "dropped": self.dropped,
                    "queued": self._q.qsize()}

    def close(self, timeout: float = 5.0) -> None:
        """Stop accepting writes, flush what is queued, join the writer thread."""
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put_nowait(_SENTINEL)
        except queue.Full:
            pass
        self._thread.join(timeout)
