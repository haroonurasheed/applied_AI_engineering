"""API-key authentication.

Callers send ``X-API-Key: <key>``. Keys come from ``SERVICE_API_KEYS`` and are kept only as
SHA-256 digests; comparison is constant-time (``hmac.compare_digest``) over fixed-length digests,
so neither the key length nor a matching prefix leaks through timing. A missing and an invalid key
get the same 401, so the endpoint does not reveal which. ``/health`` and ``/ready`` are public;
everything under ``/v1`` requires a key.

This is deliberately simple shared-secret auth: it identifies *callers*, not end users, has no
scopes, expiry or rotation tooling, and keys must travel over TLS (terminate TLS at a proxy).
"""

import hmac
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from .errors import ApiError
from .settings import digest

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(request: Request, key: Annotated[str | None, Depends(_header)]) -> None:
    """Dependency: allow the request only with a valid API key (unless auth is disabled).

    Raises:
        ApiError: 401 if the key is missing or not accepted.
    """
    if request.app.state.auth_disabled:
        return
    accepted: frozenset[str] = request.app.state.api_key_digests
    supplied = digest(key) if key else ""
    # Check every configured key (no early exit) to keep timing independent of which one matched.
    matches = [hmac.compare_digest(supplied, candidate) for candidate in accepted]
    if not key or not any(matches):
        raise ApiError(
            401, "unauthorized", "Missing or invalid API key.", {"WWW-Authenticate": "ApiKey"}
        )
