"""Request identity and structured logging for the serving layer.

Three pieces:

- `request_id_var` / `cache_hit_var`: context variables carrying per-request
  facts. Context variables (not thread locals) because the request lifecycle is
  async — a coroutine can move between event-loop iterations, and `contextvars`
  is the only thing that follows it correctly. Note that they do NOT cross into
  a worker thread by themselves: `loop.run_in_executor` does not copy the
  context, so `app.py` submits to the executor through `contextvars.copy_context
  ().run` explicitly. Without that the request log recorded `request_id: "-"`
  and could not be joined to its access-log line — measured, not theorised.
- `JsonLogFormatter`: every log line becomes one JSON object, so logs are
  greppable by request id and ingestible without a regex parser.
- `RequestContextMiddleware`: assigns or propagates `X-Request-ID`, times the
  request, and emits the access record.

Written as pure ASGI rather than Starlette's `BaseHTTPMiddleware`, which spawns
an anyio task group per request and is a documented source of trouble with
background tasks and streaming responses. This layer does not need it.
"""
import json
import logging
import time
import uuid
from collections.abc import MutableMapping
from contextvars import ContextVar
from typing import Any

from src.serving import prom

REQUEST_ID_HEADER = "x-request-id"
SCOPE_REQUEST_ID = "iterrag_request_id"

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
cache_hit_var: ContextVar[bool | None] = ContextVar("cache_hit", default=None)


def request_id_from_scope(scope: MutableMapping[str, Any]) -> str:
    """Read the request id off the ASGI scope, falling back to the contextvar.

    Needed because Starlette dispatches the catch-all `Exception` handler from
    `ServerErrorMiddleware`, which sits *outside* user middleware — so by the
    time that handler builds a response body, this middleware's `finally` has
    already reset the contextvar and it reads as "-". The scope outlives that,
    so the 500 body carries the same id as the access log and the response
    header rather than a placeholder.
    """
    return scope.get(SCOPE_REQUEST_ID) or request_id_var.get()

# Attributes present on every LogRecord; anything else was passed via `extra=`
# and should be surfaced in the JSON payload.
_STOCK_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__
) | {"message", "asctime", "taskName"}


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log records."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
                  + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        for key, value in record.__dict__.items():
            if key not in _STOCK_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root handler.

    Also re-points uvicorn's loggers at it, otherwise access lines stay in
    uvicorn's own text format and the log stream is half-structured.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    # uvicorn.access duplicates our own access record; ours has request_id.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


class RequestContextMiddleware:
    """Assigns/propagates X-Request-ID and emits one JSON access record."""

    def __init__(self, app: Any, logger_name: str = "serving.access") -> None:
        self.app = app
        self.logger = logging.getLogger(logger_name)

    async def __call__(self, scope: MutableMapping[str, Any],
                       receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        rid = headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        scope[SCOPE_REQUEST_ID] = rid
        token = request_id_var.set(rid)
        cache_token = cache_hit_var.set(None)
        started = time.perf_counter()
        status_holder = {"status": 500}

        async def send_wrapper(message: dict) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                # Echo the id back so a client can correlate without guessing.
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + [
                    (REQUEST_ID_HEADER.encode(), rid.encode())
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_s = time.perf_counter() - started
            duration_ms = round(duration_s * 1000, 3)
            # Labelled by ROUTE PATTERN, not raw path. These endpoints happen to
            # have no path parameters, but labelling by raw path is how metric
            # cardinality explodes the moment one is added.
            route = scope.get("route_pattern") or scope.get("path", "-")
            prom.observe_response(route, status_holder["status"], duration_s)
            self.logger.info(
                "request",
                extra={
                    "route": scope.get("path", "-"),
                    "method": scope.get("method", "-"),
                    "status": status_holder["status"],
                    "duration_ms": duration_ms,
                    "cache_hit": cache_hit_var.get(),
                },
            )
            request_id_var.reset(token)
            cache_hit_var.reset(cache_token)
