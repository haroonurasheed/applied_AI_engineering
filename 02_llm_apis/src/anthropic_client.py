"""Anthropic adapter: the Messages API through the official ``anthropic`` SDK.

What it is:
    :class:`AnthropicClient`, an :class:`LLMClient` backed by ``client.messages.create``.

How it works:
    Unlike OpenAI, the system prompt is a top-level ``system`` parameter, not a message;
    ``max_tokens`` is **required**; the reply is a list of typed content blocks, so text is the
    concatenation of the ``text`` blocks. Usage is ``input_tokens`` / ``output_tokens`` and the
    stop reason is ``end_turn`` / ``max_tokens`` / ``refusal`` / ... SDK retries are disabled
    (``max_retries=0``) so :mod:`.retry_handler` is the only retry layer.

Why it matters:
    The two APIs look similar but differ in details that cause real bugs (system prompt location,
    required parameters, response shape, usage names). A faithful adapter hides them from callers
    without lying about them.

Practical implementation:
    ``AnthropicClient(api_key, model, timeout_seconds)``; build from
    :class:`~.config.ProviderConfig` with :meth:`AnthropicClient.from_config`.

    ``temperature`` is **not supported** by this adapter: the installed ``messages.create`` has no
    such parameter and current Claude models reject sampling parameters. Passing one raises
    :class:`InvalidRequestError` instead of being silently ignored, so behaviour never differs
    from what the caller asked for. Check Anthropic's documentation if you target an older model.

Production problems:
    * ``stop_reason == "max_tokens"`` means truncation (``LLMResponse.truncated``).
    * ``stop_reason == "refusal"`` returns HTTP 200 with possibly no text: reported as
      :class:`EmptyResponseError` with the stop reason.
    * Overload responses (HTTP 5xx/529) are mapped to :class:`TransientError` (retryable).
    * Always read the answer through content blocks; do not assume ``content[0]`` is text.

Interview explanation:
    "Same interface, different wire format: system is top-level, max_tokens is mandatory, content
    is blocks. I normalise those once in the adapter and document the capability differences,
    like sampling parameters, rather than hiding them."
"""

import time
from typing import TYPE_CHECKING, Self, cast

import anthropic
from anthropic.types import MessageParam
from pydantic import SecretStr

from .base_client import (
    EmptyResponseError,
    InvalidRequestError,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    ProviderError,
    TransientError,
    error_from_status,
    parse_retry_after,
)
from .config import ProviderConfig
from .token_usage import usage_from_anthropic

if TYPE_CHECKING:
    import httpx2


def translate_anthropic_error(exc: anthropic.AnthropicError, timeout_seconds: float) -> LLMError:
    """Map an Anthropic SDK exception to this package's error taxonomy (returned, not raised).

    Shared with module 03 so tool-use requests fail in exactly the same way.

    Args:
        exc: The exception raised by the SDK.
        timeout_seconds: Configured timeout, used in the message for timeouts.

    Returns:
        The matching :class:`LLMError` subclass instance.
    """
    if isinstance(exc, anthropic.APITimeoutError):
        return TransientError(f"anthropic request timed out after {timeout_seconds}s")
    if isinstance(exc, anthropic.APIConnectionError):
        return TransientError("anthropic connection failed")
    if isinstance(exc, anthropic.APIStatusError):
        retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
        return error_from_status("anthropic", exc.status_code, exc.message, retry_after)
    return ProviderError(f"anthropic SDK error: {type(exc).__name__}")


class AnthropicClient(LLMClient):
    """Messages API client for Claude models."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str,
        *,
        timeout_seconds: float = 30.0,
        http_client: "httpx2.Client | None" = None,
    ) -> None:
        """Create the client.

        Args:
            api_key: Secret API key (unwrapped only to build the SDK client).
            model: Model name from configuration.
            timeout_seconds: Per-request timeout in seconds.
            http_client: Optional custom HTTP client (used by tests).
        """
        super().__init__("anthropic", model)
        self._timeout = timeout_seconds
        self._sdk = anthropic.Anthropic(
            api_key=api_key.get_secret_value(),
            timeout=timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    @property
    def sdk(self) -> anthropic.Anthropic:
        """The configured official SDK client (no SDK retries; timeout set)."""
        return self._sdk

    @property
    def timeout_seconds(self) -> float:
        """The per-request timeout in seconds."""
        return self._timeout

    @classmethod
    def from_config(
        cls, config: ProviderConfig, *, http_client: "httpx2.Client | None" = None
    ) -> Self:
        """Build a client from validated settings."""
        return cls(
            config.api_key,
            config.model,
            timeout_seconds=config.timeout_seconds,
            http_client=http_client,
        )

    def _send(self, request: LLMRequest) -> LLMResponse:
        if request.temperature is not None:
            raise InvalidRequestError(
                "anthropic adapter does not support 'temperature'; leave it unset"
            )
        messages = cast(
            "list[MessageParam]", [{"role": m.role, "content": m.content} for m in request.messages]
        )

        started = time.perf_counter()
        try:
            message = self._sdk.messages.create(
                model=self.model,
                max_tokens=request.max_tokens,
                messages=messages,
                system=anthropic.omit if request.system is None else request.system,
            )
        except anthropic.AnthropicError as exc:
            raise translate_anthropic_error(exc, self._timeout) from exc
        latency = time.perf_counter() - started

        text = "".join(block.text for block in message.content if block.type == "text")
        if not text.strip():
            raise EmptyResponseError(
                f"anthropic returned no text (stop_reason={message.stop_reason})"
            )
        return LLMResponse(
            provider="anthropic",
            model=message.model,
            text=text,
            usage=usage_from_anthropic(message),
            latency_s=latency,
            finish_reason=message.stop_reason,
            request_id=getattr(message, "_request_id", None) or message.id,
        )
