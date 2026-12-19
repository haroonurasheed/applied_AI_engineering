r"""Streaming text from a model, and formatting it as Server-Sent Events (SSE).

SSE is a one-way, text-based stream over a normal HTTP response (``Content-Type:
text/event-stream``): each event is ``event: <name>\\ndata: <json>\\n\\n``. Browsers consume it with
``EventSource``; proxies must not buffer it (the service sends ``Cache-Control: no-cache`` and
``X-Accel-Buffering: no``).

Streamers (all return an iterator of text pieces):

* :class:`OpenAIStreamer` / :class:`AnthropicStreamer`: *real* token streaming through the
  official SDKs' streaming APIs, with errors mapped to Module 02's taxonomy.
* :class:`ChunkedStreamer`: wraps any Module 02 ``LLMClient``, completes the whole answer first,
  then yields it in pieces. This is **simulated** streaming (no latency benefit); it keeps the
  offline demo and tests independent of credentials and shows the same wire format.

Mid-stream failures cannot change the HTTP status (headers are already sent), so the route emits
a final ``event: error`` instead. Failures *before* the first piece are raised normally so the
client still gets a proper status code.
"""

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import Any, cast

import anthropic
import openai
from llm_apis.anthropic_client import AnthropicClient, translate_anthropic_error
from llm_apis.base_client import ChatMessage, EmptyResponseError, LLMClient
from llm_apis.openai_client import OpenAIClient, translate_openai_error

_WORD = re.compile(r"\S+\s*")


def format_sse(event: str, data: object) -> str:
    """Format one SSE event (``data`` is JSON-encoded, so it can never contain a raw newline)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class TextStreamer(ABC):
    """Produces a model answer as a stream of text pieces."""

    provider: str
    model: str

    @abstractmethod
    def stream(
        self, messages: Sequence[ChatMessage], *, system: str, max_tokens: int
    ) -> Iterator[str]:
        """Yield text pieces; raise a Module 02 ``LLMError`` on failure."""


class ChunkedStreamer(TextStreamer):
    """Simulated streaming over a blocking client (see the module docstring)."""

    def __init__(self, client: LLMClient) -> None:
        """Wrap ``client``."""
        self._client = client
        self.provider = client.provider
        self.model = client.model

    def stream(
        self, messages: Sequence[ChatMessage], *, system: str, max_tokens: int
    ) -> Iterator[str]:
        """Complete the answer, then yield it word by word."""
        response = self._client.complete(messages, system=system, max_tokens=max_tokens)
        yield from _WORD.findall(response.text)


class OpenAIStreamer(TextStreamer):
    """Real streaming with the OpenAI SDK (chat completions, ``stream=True``)."""

    provider = "openai"

    def __init__(self, client: OpenAIClient) -> None:
        """Use ``client``'s SDK instance, model and timeout."""
        self._client = client
        self.model = client.model

    def stream(
        self, messages: Sequence[ChatMessage], *, system: str, max_tokens: int
    ) -> Iterator[str]:
        """Yield the text deltas; raises ``EmptyResponseError`` if there were none."""
        raw: list[dict[str, str]] = [{"role": "system", "content": system}]
        raw.extend({"role": m.role, "content": m.content} for m in messages)
        produced = False
        try:
            stream = self._client.sdk.chat.completions.create(
                model=self.model,
                messages=cast("Any", raw),
                max_completion_tokens=max_tokens,
                stream=True,
            )
            with stream:
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        produced = True
                        yield chunk.choices[0].delta.content
        except openai.OpenAIError as exc:
            raise translate_openai_error(exc, self._client.timeout_seconds) from exc
        if not produced:
            raise EmptyResponseError("openai streamed no text")


class AnthropicStreamer(TextStreamer):
    """Real streaming with the Anthropic SDK (``messages.stream``)."""

    provider = "anthropic"

    def __init__(self, client: AnthropicClient) -> None:
        """Use ``client``'s SDK instance, model and timeout."""
        self._client = client
        self.model = client.model

    def stream(
        self, messages: Sequence[ChatMessage], *, system: str, max_tokens: int
    ) -> Iterator[str]:
        """Yield the text deltas; raises ``EmptyResponseError`` if there were none."""
        raw = cast("Any", [{"role": m.role, "content": m.content} for m in messages])
        produced = False
        try:
            with self._client.sdk.messages.stream(
                model=self.model, max_tokens=max_tokens, messages=raw, system=system
            ) as stream:
                for text in stream.text_stream:
                    if text:
                        produced = True
                        yield text
        except anthropic.AnthropicError as exc:
            raise translate_anthropic_error(exc, self._client.timeout_seconds) from exc
        if not produced:
            raise EmptyResponseError("anthropic streamed no text")
