"""Micro-batching for the generator's synthesis call.

Collects synthesis prompts arriving within a small time window across concurrent
requests and runs them as one `generate_batch` — real batching on GPU. It exposes
the same `.generate(prompt)` interface as `Generator`, so it drops into the pipeline
in place of the generator (the pipeline is unaware).

Honesty: if the underlying generator can't truly batch (API backend), its
`generate_batch` falls back to sequential calls, so this degrades to bounded
concurrency with no batching gain — the win is a GPU phenomenon (see results/SERVING.md).
"""
import logging
import queue
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)


class MicroBatcher:
    def __init__(
        self,
        generate_batch_fn: Callable[[list[str]], list[str]],
        max_batch: int = 8,
        window_s: float = 0.015,
        telemetry_fn: Callable[[], dict] | None = None,
    ):
        self._gen_batch = generate_batch_fn
        self.max_batch = max_batch
        self.window_s = window_s
        self._telemetry_fn = telemetry_fn
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.max_observed_batch = 0
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        ev = threading.Event()
        box: dict = {}
        self._q.put((prompt, ev, box))
        ev.wait()
        if "err" in box:
            raise box["err"]
        return box["out"]

    def _loop(self):
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.perf_counter() + self.window_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=remaining))
                except queue.Empty:
                    break
            self.max_observed_batch = max(self.max_observed_batch, len(batch))
            prompts = [b[0] for b in batch]
            try:
                outs = self._gen_batch(prompts)
                # strict=True: a short result list would otherwise silently skip
                # ev.set() for the tail of the batch, hanging those callers until
                # their request timeout. Raising here routes them through the
                # except-branch below, which fails the whole batch cleanly.
                for (_, ev, box), o in zip(batch, outs, strict=True):
                    box["out"] = o
                    ev.set()
            except Exception as exc:  # fail the whole batch cleanly
                logger.exception("micro-batch generation failed")
                for (_, ev, box) in batch:
                    box["err"] = exc
                    ev.set()

    def telemetry(self) -> dict:
        t = self._telemetry_fn() if self._telemetry_fn else {}
        t["max_observed_batch"] = self.max_observed_batch
        return t

    def shutdown(self):
        self._stop.set()
