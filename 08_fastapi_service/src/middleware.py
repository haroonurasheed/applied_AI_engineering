"""Request context: request ids, a request-size limit and one access-log line per request.

Implemented as a plain ASGI middleware (not ``BaseHTTPMiddleware``) so it does not buffer or
break streaming responses.

* **Request id**: a caller-supplied ``X-Request-ID`` is reused only if it is short and made of
  safe characters (so it cannot inject log lines or headers); otherwise a random one is made. It
  is returned in the ``X-Request-ID`` response header and in every error body.
* **Size limit**: a declared ``Content-Length`` over the limit is rejected immediately with 413;
  for chunked bodies the bytes are counted as they arrive and the request is aborted with 413 once
  the limit is passed. The body is never fully read into memory beyond the limit.
* **Logging**: method, path, status and duration only. Query strings, headers and bodies (which can
  hold user data and secrets) are never logged.
"""

import logging
import re
import time
import uuid

from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestContextMiddleware:
    """ASGI middleware: request id, size limit, access log."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        """Wrap ``app`` with a body limit of ``max_body_bytes``."""
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI connection."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        supplied = headers.get("x-request-id", "")
        request_id = supplied if _SAFE_ID.fullmatch(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise HTTPException(413)
            return message

        declared = headers.get("content-length", "")
        try:
            if declared.isdigit() and int(declared) > self.max_body_bytes:
                response = JSONResponse(
                    {"error": {"code": "payload_too_large", "message": "request body too large",
                               "request_id": request_id}},
                    status_code=413,
                )  # fmt: skip
                await response(scope, receive, send_with_id)
            else:
                await self.app(scope, limited_receive, send_with_id)
        finally:
            logger.info(
                "request",
                extra={
                    "request_id": request_id,
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
