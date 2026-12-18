"""OpenAI adapter: Chat Completions through the official ``openai`` SDK.

What it is:
    :class:`OpenAIClient`, an :class:`LLMClient` backed by ``client.chat.completions.create``.

How it works:
    The system prompt becomes a leading ``{"role": "system"}`` message (OpenAI keeps it inside
    ``messages``; newer models also accept a ``developer`` role). ``max_completion_tokens`` is
    used because ``max_tokens`` is deprecated for chat completions and rejected by reasoning
    models; ``temperature`` is only sent when set because some models reject it. The SDK's own
    retries are disabled (``max_retries=0``) so :mod:`.retry_handler` is the only retry layer,
    and a per-request timeout is passed to the SDK.

Why it matters:
    OpenAI is the most common integration target; the adapter shows the real SDK usage and, more
    importantly, the translation of its exceptions into the neutral taxonomy.

Practical implementation:
    ``OpenAIClient(api_key, model, timeout_seconds)`` - built from
    :class:`~.config.ProviderConfig` via :meth:`OpenAIClient.from_config`. ``http_client`` can
    be injected so tests run the *real* SDK against a mock transport.

Production problems:
    * ``finish_reason == "length"`` means the answer was cut off (see ``LLMResponse.truncated``).
    * ``message.content`` can be ``None`` (refusal or tool call): reported as
      :class:`EmptyResponseError`, not silently returned as an empty string.
    * Parameter support differs per model (temperature, token parameter): verify against the
      current API reference for your configured model.
    * Never log the request body at INFO: it contains user data.

Interview explanation:
    "A thin adapter: build SDK arguments from a neutral request, measure latency around the call,
    normalise the response and usage, and translate every SDK exception into my taxonomy so the
    retry layer never needs to know about OpenAI."
"""

import time
from typing import TYPE_CHECKING, Self, cast

import openai
from openai.types.chat import ChatCompletionMessageParam
from pydantic import SecretStr

from .base_client import (
    EmptyResponseError,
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
from .token_usage import usage_from_openai

if TYPE_CHECKING:
    import httpx2


def translate_openai_error(exc: openai.OpenAIError, timeout_seconds: float) -> LLMError:
    """Map an OpenAI SDK exception to this package's error taxonomy (returned, not raised).

    Shared with module 03 so tool-calling requests fail in exactly the same way.

    Args:
        exc: The exception raised by the SDK.
        timeout_seconds: Configured timeout, used in the message for timeouts.

    Returns:
        The matching :class:`LLMError` subclass instance.
    """
    if isinstance(exc, openai.APITimeoutError):
        return TransientError(f"openai request timed out after {timeout_seconds}s")
    if isinstance(exc, openai.APIConnectionError):
        return TransientError("openai connection failed")
    if isinstance(exc, openai.APIStatusError):
        retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
        return error_from_status("openai", exc.status_code, exc.message, retry_after)
    return ProviderError(f"openai SDK error: {type(exc).__name__}")


class OpenAIClient(LLMClient):
    """Chat Completions client for OpenAI models."""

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
        super().__init__("openai", model)
        self._timeout = timeout_seconds
        self._sdk = openai.OpenAI(
            api_key=api_key.get_secret_value(),
            timeout=timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    @property
    def sdk(self) -> openai.OpenAI:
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
        raw: list[dict[str, str]] = []
        if request.system:
            raw.append({"role": "system", "content": request.system})
        raw.extend({"role": m.role, "content": m.content} for m in request.messages)
        messages = cast("list[ChatCompletionMessageParam]", raw)

        started = time.perf_counter()
        try:
            completion = self._sdk.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=request.max_tokens,
                temperature=openai.omit if request.temperature is None else request.temperature,
            )
        except openai.OpenAIError as exc:
            raise translate_openai_error(exc, self._timeout) from exc
        latency = time.perf_counter() - started

        if not completion.choices:
            raise EmptyResponseError("openai returned no choices")
        choice = completion.choices[0]
        text = choice.message.content
        if text is None or not text.strip():
            reason = "refusal" if choice.message.refusal else str(choice.finish_reason)
            raise EmptyResponseError(f"openai returned no text (finish_reason={reason})")
        return LLMResponse(
            provider="openai",
            model=completion.model,
            text=text,
            usage=usage_from_openai(completion),
            latency_s=latency,
            finish_reason=choice.finish_reason,
            request_id=getattr(completion, "_request_id", None) or completion.id,
        )
