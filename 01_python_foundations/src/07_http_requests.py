"""HTTP requests with httpx: calling APIs with timeouts and clean error handling.

What it does:
    Builds a configured ``httpx.Client``, performs GET and POST requests, sets explicit
    timeouts, and translates low-level transport errors into a small domain hierarchy.
    ``httpx.MockTransport`` lets the same code run fully offline.

Why it matters in AI engineering:
    OpenAI, Anthropic, vector databases and MCP servers are all reached over HTTP. A request
    without a timeout can hang an agent forever; unhandled 429/5xx responses crash pipelines;
    and a mock transport makes tests fast, free and deterministic (no API keys needed).

Practical example:
    ``get_json``, ``post_json`` and ``create_chat_completion`` against a *fictional* local
    chat endpoint served by a mock transport. Real provider SDKs arrive in module 02.

PHP comparison:
    * ``httpx`` ~ Guzzle or Symfony HttpClient; ``MockTransport`` ~ Guzzle ``MockHandler`` /
      Symfony ``MockHttpClient``.
    * Reuse one ``Client`` (connection pooling, shared headers), like a configured Guzzle
      client; use ``with`` or ``close()`` to release it.
    * ``response.raise_for_status()`` ~ Guzzle's ``http_errors`` option.
    * ``response.json()`` ~ ``json_decode($body, true)`` but raises on invalid JSON.
    * ``requests`` has no default timeout; httpx defaults to 5s, and we set it explicitly.

Interview explanation:
    "I inject the transport so unit tests never hit the network. Every call has connect and
    read timeouts, errors are mapped to domain exceptions with the original chained, and
    secrets only live in headers, never in logs."

Run:
    python 01_python_foundations/src/07_http_requests.py   (offline, uses a mock transport)
"""

import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(10.0, connect=5.0)


class ApiError(Exception):
    """Base class for HTTP API failures."""


class ApiTimeoutError(ApiError):
    """The request timed out (usually transient)."""


class ApiConnectionError(ApiError):
    """The server could not be reached (DNS, refused connection, TLS...)."""


class ApiStatusError(ApiError):
    """The server answered with a 4xx or 5xx status."""

    def __init__(self, status_code: int, body: str) -> None:
        """Create the error.

        Args:
            status_code: HTTP status returned.
            body: Start of the response body, for diagnostics.
        """
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body

    @property
    def is_retryable(self) -> bool:
        """Whether the failure is likely transient (rate limit or server error)."""
        return self.status_code == 429 or self.status_code >= 500


def build_client(
    *,
    base_url: str,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout: httpx.Timeout = DEFAULT_TIMEOUT,
) -> httpx.Client:
    """Create a reusable client with shared headers and timeouts.

    Args:
        base_url: Prefix for every request path.
        api_key: Optional bearer token (read from the environment by the caller).
        transport: Custom transport; pass ``httpx.MockTransport`` in tests.
        timeout: Connect/read/write/pool timeouts.

    Returns:
        A configured :class:`httpx.Client`.
    """
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(base_url=base_url, headers=headers, timeout=timeout, transport=transport)


def _request_json(client: httpx.Client, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """Send a request and return the JSON object, mapping failures to :class:`ApiError`."""
    logger.info("HTTP %s %s", method, path)  # never log headers: they hold credentials
    try:
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
    except httpx.TimeoutException as exc:  # must precede TransportError (its parent)
        raise ApiTimeoutError(f"{method} {path} timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise ApiStatusError(exc.response.status_code, exc.response.text[:200]) from exc
    except httpx.TransportError as exc:
        raise ApiConnectionError(f"{method} {path} failed: {exc}") from exc
    try:
        data = response.json()
    except ValueError as exc:
        raise ApiError(f"{method} {path} returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise ApiError(f"{method} {path} returned {type(data).__name__}, expected an object")
    return data


def get_json(
    client: httpx.Client, path: str, *, params: dict[str, str | int] | None = None
) -> dict[str, Any]:
    """GET ``path`` and return the decoded JSON object.

    Raises:
        ApiError: On timeout, connection failure, error status or invalid JSON.
    """
    return _request_json(client, "GET", path, params=params)


def post_json(client: httpx.Client, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST ``payload`` as JSON to ``path`` and return the decoded JSON object.

    Raises:
        ApiError: On timeout, connection failure, error status or invalid JSON.
    """
    return _request_json(client, "POST", path, json=payload)


def create_chat_completion(
    client: httpx.Client, *, model: str, messages: list[dict[str, str]], max_tokens: int = 256
) -> str:
    """Call the fictional ``/v1/chat`` endpoint and return the reply text.

    Args:
        client: Client from :func:`build_client`.
        model: Model name (comes from configuration, never hardcoded in real code).
        messages: Chat messages.
        max_tokens: Upper bound on generated tokens.

    Returns:
        The assistant reply.

    Raises:
        ApiError: On any HTTP failure or if the response lacks a ``reply`` string.
    """
    data = post_json(
        client, "/v1/chat", {"model": model, "messages": messages, "max_tokens": max_tokens}
    )
    reply = data.get("reply")
    if not isinstance(reply, str):
        raise ApiError("Response is missing a string 'reply'")
    return reply


def demo_transport() -> httpx.MockTransport:
    """Return a mock transport that imitates a small API, including failures."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/v1/chat":
            body = json.loads(request.content)
            last = body["messages"][-1]["content"]
            return httpx.Response(200, json={"reply": f"mock reply to: {last}"})
        if path == "/limited":
            return httpx.Response(429, json={"error": "rate limited"})
        if path == "/slow":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def main() -> None:
    """Run the offline demo."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with build_client(base_url="http://mock.local", transport=demo_transport()) as client:
        print(get_json(client, "/health"))
        print(
            create_chat_completion(
                client, model="example-model", messages=[{"role": "user", "content": "Hi"}]
            )
        )
        for path in ("/limited", "/slow", "/missing"):
            try:
                get_json(client, path)
            except ApiTimeoutError as exc:
                print("timeout:", exc)
            except ApiStatusError as exc:
                print(f"status {exc.status_code}, retryable={exc.is_retryable}")


if __name__ == "__main__":
    main()
