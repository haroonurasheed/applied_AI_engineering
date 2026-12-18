"""Provider-agnostic client interface, request/response types and the error taxonomy.

What it is:
    A small contract (:class:`LLMClient`) that every provider adapter implements, plus the
    value objects exchanged through it and a typed exception hierarchy.

How it works:
    Callers build messages and call :meth:`LLMClient.complete`. The base class validates the
    request and logs the outcome (metadata only, never prompts or keys); subclasses implement
    :meth:`LLMClient._send` and translate SDK exceptions into the taxonomy below.

Why it matters:
    Application code (agents, RAG, FastAPI) must not care which vendor is behind the call, and
    retry logic must not parse vendor-specific exceptions. A neutral error taxonomy lets one
    retry policy serve every provider, and a fake client makes tests trivial.

Practical implementation:
    Errors are split by *what the caller should do*:

    * :class:`RateLimitError`, :class:`TransientError` - retry later (recoverable).
    * :class:`AuthenticationError`, :class:`InvalidRequestError`, :class:`ConfigurationError`,
      :class:`EmptyResponseError`, :class:`ProviderError` - retrying cannot help.

Production problems:
    Providers differ on parameter names, where the system prompt goes, which sampling
    parameters exist, and stop-reason vocabulary. Hiding all of that behind one interface is
    leaky by nature: document the differences (see the README) instead of pretending they do
    not exist, and fail loudly when a feature is unsupported.

Interview explanation:
    "I define the interface by what the application needs, map each SDK's exceptions into a
    small taxonomy keyed on retryability, and keep logging in the base class so every provider
    is observable in the same way."
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .token_usage import TokenUsage

logger = logging.getLogger(__name__)

type Role = Literal["user", "assistant"]
_ROLES = frozenset({"user", "assistant"})
_TRUNCATED_REASONS = frozenset({"length", "max_tokens"})


class LLMError(Exception):
    """Base class for every error raised by this module's clients."""


class ConfigurationError(LLMError):
    """Required configuration (credentials, model name) is missing or invalid."""


class AuthenticationError(LLMError):
    """The provider rejected the credentials or permissions (not retryable)."""


class InvalidRequestError(LLMError):
    """The provider rejected the request itself, e.g. bad model name or parameters."""


class RateLimitError(LLMError):
    """The provider asked us to slow down (retryable after a delay)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        """Create the error.

        Args:
            message: Human-readable description.
            retry_after: Seconds the provider asked us to wait, if it said so.
        """
        super().__init__(message)
        self.retry_after = retry_after


class TransientError(LLMError):
    """Timeout, connection failure or 5xx/overload: probably temporary (retryable)."""


class EmptyResponseError(LLMError):
    """The provider answered successfully but returned no usable text."""


class ProviderError(LLMError):
    """An unclassified provider failure (not retried by default)."""


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header expressed in seconds.

    HTTP-date values and garbage return ``None`` so the caller falls back to backoff.
    """
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def error_from_status(
    provider: str, status_code: int, message: str, retry_after: float | None = None
) -> LLMError:
    """Map an HTTP status to the error taxonomy.

    Args:
        provider: Provider name for the message.
        status_code: HTTP status of the failed response.
        message: Provider-supplied error text (truncated to 300 characters).
        retry_after: Parsed ``Retry-After`` seconds, if any.

    Returns:
        The matching :class:`LLMError` subclass instance (not raised).
    """
    detail = f"{provider} returned HTTP {status_code}: {message[:300]}"
    if status_code in (401, 403):
        return AuthenticationError(detail)
    if status_code == 429:
        return RateLimitError(detail, retry_after=retry_after)
    if status_code in (408, 409) or status_code >= 500:
        return TransientError(detail)
    if status_code == 404:
        return InvalidRequestError(f"{detail} (check that the configured model name exists)")
    return InvalidRequestError(detail)


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One conversation turn. The system prompt is passed separately.

    Attributes:
        role: ``"user"`` or ``"assistant"``.
        content: Non-empty message text.
    """

    role: Role
    content: str

    def __post_init__(self) -> None:
        """Validate role and content."""
        if self.role not in _ROLES:
            raise ValueError(f"role must be 'user' or 'assistant', got {self.role!r}")
        if not self.content.strip():
            raise ValueError("content must not be blank")


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A validated, provider-neutral completion request.

    Attributes:
        messages: Conversation turns; the first must be from the user.
        system: Optional system prompt.
        max_tokens: Upper bound on generated tokens.
        temperature: Sampling temperature, or ``None`` for the provider default.
    """

    messages: tuple[ChatMessage, ...]
    system: str | None = None
    max_tokens: int = 1024
    temperature: float | None = None

    def __post_init__(self) -> None:
        """Validate the request before any network call is made."""
        if not self.messages:
            raise ValueError("messages must not be empty")
        if self.messages[0].role != "user":
            raise ValueError("the first message must come from the user")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.system is not None and not self.system.strip():
            raise ValueError("system must not be blank when provided")
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """A normalised provider response.

    Attributes:
        provider: ``"openai"`` or ``"anthropic"``.
        model: Model name as reported by the provider in the response.
        text: Generated text (non-empty).
        usage: Provider-reported token usage, or ``None`` if not reported.
        latency_s: Wall-clock seconds spent in the successful provider call.
        finish_reason: Provider stop reason (``stop``, ``length``, ``end_turn``, ...).
        request_id: Provider id useful when contacting support.
    """

    provider: str
    model: str
    text: str
    usage: TokenUsage | None
    latency_s: float
    finish_reason: str | None = None
    request_id: str | None = None

    @property
    def truncated(self) -> bool:
        """Whether generation stopped because ``max_tokens`` was reached."""
        return self.finish_reason in _TRUNCATED_REASONS


class LLMClient(ABC):
    """Abstract base class for provider adapters (template-method pattern)."""

    def __init__(self, provider: str, model: str) -> None:
        """Create a client.

        Args:
            provider: Short provider name used in logs and responses.
            model: Model identifier from configuration (never hardcoded).

        Raises:
            ConfigurationError: If ``model`` is blank.
        """
        if not model.strip():
            raise ConfigurationError(f"{provider}: model name must not be blank")
        self.provider = provider
        self.model = model

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Validate the request, call the provider and log the outcome.

        Args:
            messages: Conversation turns (first must be a user turn).
            system: Optional system prompt.
            max_tokens: Upper bound on generated tokens.
            temperature: Sampling temperature; some providers/models reject it.

        Returns:
            The normalised response.

        Raises:
            ValueError: If the request is invalid (raised before any network call).
            LLMError: A subclass describing why the provider call failed.
        """
        request = LLMRequest(tuple(messages), system, max_tokens, temperature)
        try:
            response = self._send(request)
        except LLMError as exc:
            logger.warning(
                "llm_call failed",
                extra={"provider": self.provider, "model": self.model, "error": type(exc).__name__},
            )
            raise
        usage = response.usage
        logger.info(
            "llm_call completed",
            extra={
                "provider": response.provider,
                "model": response.model,
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "latency_ms": round(response.latency_s * 1000, 1),
                "finish_reason": response.finish_reason,
                "request_id": response.request_id,
            },
        )
        return response

    @abstractmethod
    def _send(self, request: LLMRequest) -> LLMResponse:
        """Perform the provider call. Subclasses must raise only :class:`LLMError` types."""
