"""One error format for the whole API, and the mapping from library errors to HTTP statuses.

Every error response has the same shape::

    {"error": {"code": "upstream_rate_limited", "message": "...", "request_id": "..."}}

so clients write one error parser. Messages are **fixed strings, never exception text**:
provider and library exceptions can contain request details, URLs or fragments of user data. The
real exception is logged (with the request id) and the client gets a generic message.

Mapping of Module 02/06/07 errors:

=============================================== ====== =============================
Error                                           Status Code
=============================================== ====== =============================
``RateLimitError``                              429    ``upstream_rate_limited`` (+ ``Retry-After``)
``TransientError`` (timeout, overload, 5xx)     503    ``upstream_unavailable``
``ConfigurationError``, ``AuthenticationError`` 503    ``service_misconfigured``
other ``LLMError`` (bad request, empty reply…)  502    ``bad_upstream_response``
``BudgetExceededError``                         413    ``context_too_large``
request validation                              422    ``validation_error``
anything unexpected                             500    ``internal_error``
=============================================== ====== =============================

4xx/5xx statuses follow the usual convention: 4xx means the caller can fix the request, 5xx means
the service or its provider failed.
"""

import logging
import math
from dataclasses import dataclass, field

from context_eng.budget import BudgetExceededError
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from llm_apis.base_client import (
    AuthenticationError,
    ConfigurationError,
    LLMError,
    RateLimitError,
    TransientError,
)
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

_HTTP_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
}


class ApiError(Exception):
    """An error with an explicit HTTP status, raised by routes and dependencies."""

    def __init__(
        self, status: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        """Create the error.

        Args:
            status: HTTP status code.
            code: Stable machine-readable code.
            message: Safe, human-readable message (never exception text).
            headers: Extra response headers.
        """
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """A rendered error: status, code, message and headers."""

    status: int
    code: str
    message: str
    headers: dict[str, str] = field(default_factory=dict)


def describe_llm_error(exc: Exception) -> ErrorInfo:
    """Translate a library exception into an :class:`ErrorInfo` (see the module table)."""
    if isinstance(exc, RateLimitError):
        headers = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after)))
        return ErrorInfo(429, "upstream_rate_limited", "The AI provider is rate limiting.", headers)
    if isinstance(exc, TransientError):
        return ErrorInfo(503, "upstream_unavailable", "The AI provider is temporarily unavailable.")
    if isinstance(exc, ConfigurationError | AuthenticationError):
        return ErrorInfo(503, "service_misconfigured", "The service is not configured correctly.")
    if isinstance(exc, BudgetExceededError):
        return ErrorInfo(413, "context_too_large", "The request does not fit the context budget.")
    return ErrorInfo(502, "bad_upstream_response", "The AI provider returned an unusable response.")


def request_id_of(request: Request) -> str:
    """The request id set by the middleware (``"unknown"`` if it did not run)."""
    return str(getattr(request.state, "request_id", "unknown"))


def error_response(
    request: Request, status: int, code: str, message: str,
    headers: dict[str, str] | None = None, details: object | None = None,
) -> JSONResponse:  # fmt: skip
    """Build the standard error response."""
    body: dict[str, object] = {
        "code": code,
        "message": message,
        "request_id": request_id_of(request),
    }
    if details is not None:
        body["details"] = details
    # Added here too: the outermost 500 handler runs outside the request-context middleware.
    all_headers = {**(headers or {}), "X-Request-ID": request_id_of(request)}
    return JSONResponse({"error": body}, status_code=status, headers=all_headers)


def install_error_handlers(app: FastAPI) -> None:
    """Register the handlers that produce the standard error format."""

    async def api_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, ApiError)
        return error_response(request, exc.status, exc.code, exc.message, exc.headers)

    async def http_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        code = _HTTP_CODES.get(exc.status_code, "http_error")
        message = "request body too large" if exc.status_code == 413 else str(exc.detail)
        return error_response(request, exc.status_code, code, message, dict(exc.headers or {}))

    async def validation_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        details = [
            {"location": ".".join(str(p) for p in e["loc"]), "message": str(e["msg"])}
            for e in exc.errors()
        ]
        return error_response(
            request,
            422,
            "validation_error",
            "The request is invalid.",
            details=jsonable_encoder(details),
        )

    async def library_error(request: Request, exc: Exception) -> JSONResponse:
        info = describe_llm_error(exc)
        logger.warning(
            "request failed",
            extra={"request_id": request_id_of(request), "error": type(exc).__name__},
        )
        return error_response(request, info.status, info.code, info.message, info.headers)

    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled error", exc_info=exc, extra={"request_id": request_id_of(request)})
        return error_response(request, 500, "internal_error", "Internal server error.")

    app.add_exception_handler(ApiError, api_error)
    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(LLMError, library_error)
    app.add_exception_handler(BudgetExceededError, library_error)
    app.add_exception_handler(Exception, unexpected)
