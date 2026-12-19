"""Token counting: a fast, *conservative* estimate used to plan prompts before sending them.

What it is:
    Providers bill and limit by tokens, but exact counts need the provider's tokenizer (OpenAI:
    ``tiktoken``; Anthropic: the token-counting endpoint) or the ``usage`` reported *after* a call.
    Planning needs a number *before* the call, offline and free.

How it works:
    :class:`HeuristicCounter` estimates ``ceil(utf-8 bytes / bytes_per_token)``. English averages
    roughly 4 characters (bytes) per token; the default of 3 deliberately over-counts so a prompt
    that "fits" by this estimate is very unlikely to exceed the real limit. Using *bytes* instead of
    characters also over-counts correctly for non-Latin scripts, where one character is often one
    or more tokens but three bytes.

Why not ``tiktoken``:
    It is OpenAI-specific (Anthropic and others tokenise differently), needs a vocabulary download
    on first use, and adds a dependency. :class:`TokenCounter` is an interface, so an exact
    counter can be plugged in without touching the budgeting code.

Production problems:
    * An estimate is not an invoice: calibrate it against provider-reported ``usage`` and keep a
      safety margin (see :class:`~.budget.ContextBudget`).
    * Chat formats add hidden tokens per message; ``per_message_overhead`` models that.
    * Tool definitions and images count too; budget for them separately if you use them.

Interview explanation:
    "I plan with a cheap conservative estimator behind an interface, add a safety margin, and use
    the provider's reported usage as the source of truth afterwards."
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

from llm_apis.base_client import ChatMessage


class TokenCounter(ABC):
    """Counts (or estimates) the tokens in a text."""

    @abstractmethod
    def count(self, text: str) -> int:
        """Return a non-negative token count for ``text``."""


class HeuristicCounter(TokenCounter):
    """Conservative byte-based estimate (see the module docstring)."""

    def __init__(self, bytes_per_token: float = 3.0) -> None:
        """Create the counter.

        Args:
            bytes_per_token: Assumed UTF-8 bytes per token (lower = more conservative).

        Raises:
            ValueError: If it is not positive and finite.
        """
        if not math.isfinite(bytes_per_token) or bytes_per_token <= 0:
            raise ValueError("bytes_per_token must be positive and finite")
        self._bytes_per_token = bytes_per_token

    def count(self, text: str) -> int:
        """Estimate the tokens in ``text`` (0 for empty text)."""
        return math.ceil(len(text.encode("utf-8")) / self._bytes_per_token)


def count_messages(
    counter: TokenCounter,
    messages: Sequence[ChatMessage],
    *,
    system: str | None = None,
    per_message_overhead: int = 4,
) -> int:
    """Estimate the input tokens of a request: system prompt, messages and per-message overhead."""
    if per_message_overhead < 0:
        raise ValueError("per_message_overhead must be >= 0")
    total = counter.count(system) + per_message_overhead if system else 0
    for message in messages:
        total += counter.count(message.content) + per_message_overhead
    return total
