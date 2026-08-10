"""Error taxonomy for the serving layer.

Before this, any exception escaping the pipeline became a bare FastAPI 500 with a
stack trace rendered toward the client. Two problems: the client cannot tell a
retryable condition from a permanent one, and internal paths/versions leak.

Every failure now maps to a status a caller can act on, and every body carries
the request id so a report can be tied to a log line:

    {"error": {"code": "...", "message": "...", "request_id": "..."}}

Status choices, and why:

- **422 validation** — the request itself is malformed. Never retry unchanged.
- **503 overloaded / not ready / draining** — capacity or lifecycle, not the
  request. Retryable, and carries `Retry-After`.
- **504 upstream timeout** — a dependency *we* call (a remote generator API)
  exceeded its deadline. Distinct from 503: the fault is downstream of us.
- **500 unexpected** — a real bug. Message is fixed text; the traceback goes to
  the log under the request id, never to the client.

Note the deliberate split between 503 and 504 around timeouts. The plan asked for
"timeout -> 504" in the taxonomy *and* "503 + Retry-After" for the in-process
execution deadline. Those are different events and both are right:
`SERVE_TIMEOUT_S` firing means *we* are saturated (503, retry later), whereas a
`UpstreamTimeout` means something we depend on stalled (504). See `app.py` for
the 503 degraded path.
"""
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.serving.obs import request_id_from_scope


class ServingError(Exception):
    """Base for errors with a deliberate HTTP mapping."""

    status_code = 500
    code = "internal_error"
    retry_after: int | None = None

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message or self.code


class ValidationFailed(ServingError):
    status_code = 422
    code = "validation_failed"


class ServiceOverloaded(ServingError):
    """Admission control or the execution deadline rejected the request."""

    status_code = 503
    code = "overloaded"
    retry_after = 1


class ServiceNotReady(ServingError):
    """Singletons are still building, or the process is draining."""

    status_code = 503
    code = "not_ready"
    retry_after = 5


class UpstreamTimeout(ServingError):
    """A dependency we call exceeded its deadline."""

    status_code = 504
    code = "upstream_timeout"


def error_body(request: Request, code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message,
                      "request_id": request_id_from_scope(request.scope)}}


def _response(request: Request, status: int, code: str, message: str,
              retry_after: int | None = None,
              extra: dict[str, Any] | None = None) -> JSONResponse:
    body = error_body(request, code, message)
    if extra:
        body.update(extra)
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(status_code=status, content=body, headers=headers)


def install_exception_handlers(app: FastAPI) -> None:
    # A worker that abandoned at a stage boundary because its deadline passed.
    # Normally nobody observes it — wait_for has already answered the client —
    # but if it does surface it is the same condition as the execution deadline,
    # so it must not become a 500.
    from src.pipeline.iterrag_pipeline import DeadlineExceeded

    @app.exception_handler(DeadlineExceeded)
    async def _deadline(request: Request, exc: DeadlineExceeded) -> JSONResponse:
        return _response(request, 503, "deadline_exceeded", str(exc), retry_after=1)

    @app.exception_handler(ServingError)
    async def _serving_error(request: Request, exc: ServingError) -> JSONResponse:
        return _response(request, exc.status_code, exc.code, exc.message,
                         exc.retry_after)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request,
                          exc: RequestValidationError) -> JSONResponse:
        # Pydantic's raw error list carries input values; summarise instead of
        # echoing it back.
        fields = sorted({".".join(str(p) for p in e.get("loc", ())[1:])
                         for e in exc.errors()} - {""})
        detail = f"invalid or missing fields: {', '.join(fields)}" if fields \
            else "request body failed validation"
        return _response(request, 422, "validation_failed", detail)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Logged with traceback under the request id; the client gets nothing
        # about internals.
        import logging
        logging.getLogger("serving.error").exception(
            "unhandled exception", extra={"route": request.url.path}
        )
        return _response(request, 500, "internal_error", "internal error")
