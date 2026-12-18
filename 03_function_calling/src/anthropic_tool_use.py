"""Anthropic tool use (Messages API).

What it is:
    :class:`AnthropicToolAdapter`, the Anthropic half of the tool loop. It reuses module 02's
    :class:`~llm_apis.anthropic_client.AnthropicClient` (credentials, model, timeout, SDK instance
    with SDK retries disabled), module 02's error translation and retry policy, and its usage
    accounting.

The protocol:
    * Tools are declared as ``{"name", "description", "input_schema"}``.
    * When the model wants a tool, ``stop_reason`` is ``"tool_use"`` and ``content`` holds blocks:
      optional ``text`` plus one or more ``{"type": "tool_use", "id", "name", "input": {...}}``.
      ``input`` is **already a parsed object** (unlike OpenAI's JSON string) but is still untrusted.
    * You append the assistant message **with its content blocks unchanged** (thinking blocks, if
      any, must come back exactly as returned), then send *one* user message whose content is a list
      of ``{"type": "tool_result", "tool_use_id", "content", "is_error"?}`` blocks - one per
      ``tool_use`` block, tool results first. Splitting results across messages is not allowed.

OpenAI vs Anthropic, in short:
    ================  =============================  =================================
    concern           OpenAI Responses               Anthropic Messages
    ================  =============================  =================================
    tool declaration  flat ``parameters``            ``input_schema``
    call              ``function_call`` item         ``tool_use`` content block
    arguments         JSON **string**                parsed **object**
    result            ``function_call_output`` item  ``tool_result`` block in a user message
    error marker      none (put it in the output)    ``is_error: true``
    multiple calls    several output items           several blocks, one result message
    ================  =============================  =================================

Production problems:
    * ``stop_reason == "max_tokens"`` with ``tool_use`` blocks means the input may be cut off: the
      loop refuses to run it (``truncated``).
    * ``refusal`` returns HTTP 200 without text: reported as an empty-response error.
    * ``pause_turn`` belongs to server-side tools, which this module does not use: unsupported.
    * Forcing a tool (``tool_choice`` ``any``/``tool``) is rejected by some current models, so this
      adapter leaves ``tool_choice`` on its default and relies on descriptions plus validation.
    * No ``temperature``: module 02's adapter does not support it for Anthropic either.

Interview explanation:
    "Anthropic returns parsed ``tool_use`` blocks and expects every ``tool_result`` for that turn
    in one
    user message, keyed by ``tool_use_id``, with ``is_error`` for failures. The assistant turn goes
    back verbatim."
"""

import time
from collections.abc import Callable, Sequence
from typing import Any, cast

import anthropic
from anthropic.types import MessageParam, ToolParam
from llm_apis.anthropic_client import AnthropicClient, translate_anthropic_error
from llm_apis.base_client import EmptyResponseError, ProviderError
from llm_apis.retry_handler import RetryPolicy, retry_call
from llm_apis.token_usage import usage_from_anthropic

from .execution_loop import ModelTurn, ToolCallingAdapter
from .tool_executor import ToolCall, ToolResult
from .tool_registry import ToolRegistry


class AnthropicToolAdapter(ToolCallingAdapter):
    """Tool-use adapter for Claude models."""

    provider = "anthropic"

    def __init__(
        self,
        client: AnthropicClient,
        *,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the adapter.

        Args:
            client: Module 02 client (supplies SDK, model name and timeout).
            retry_policy: Retry limits for recoverable errors; ``None`` disables retries.
            sleep: Injectable sleep (tests).
        """
        self._client = client
        self._retry = retry_policy
        self._sleep = sleep
        self.model = client.model

    def start(self, user_message: str) -> list[Any]:
        """Return a new history holding the user's message."""
        return [{"role": "user", "content": user_message}]

    def generate(
        self,
        history: Sequence[Any],
        *,
        system: str | None,
        registry: ToolRegistry,
        max_tokens: int,
    ) -> ModelTurn:
        """Call Anthropic with the history and the registry's tools."""

        def attempt() -> ModelTurn:
            started = time.perf_counter()
            tools = registry.anthropic_tools()
            try:
                message = self._client.sdk.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=cast("list[MessageParam]", list(history)),
                    system=system if system else anthropic.omit,
                    tools=cast("list[ToolParam]", tools) if tools else anthropic.omit,
                )
            except anthropic.AnthropicError as exc:
                raise translate_anthropic_error(exc, self._client.timeout_seconds) from exc
            latency = time.perf_counter() - started
            if message.stop_reason == "pause_turn":
                raise ProviderError("anthropic pause_turn (server tools) is not supported here")
            calls = tuple(
                ToolCall(block.id, block.name, cast("dict[str, Any]", block.input))
                for block in message.content
                if block.type == "tool_use"
            )
            text = "".join(block.text for block in message.content if block.type == "text")
            if not calls and not text.strip() and message.stop_reason == "refusal":
                raise EmptyResponseError("anthropic returned no text (stop_reason=refusal)")
            return ModelTurn(
                text=text,
                tool_calls=calls,
                usage=usage_from_anthropic(message),
                latency_s=latency,
                finish_reason=message.stop_reason,
                truncated=message.stop_reason == "max_tokens",
                native={
                    "role": "assistant",
                    "content": [
                        b.model_dump(mode="json", exclude_none=True) for b in message.content
                    ],
                },
            )

        if self._retry is None:
            return attempt()
        return retry_call(attempt, self._retry, sleep=self._sleep)

    def record_turn(self, history: list[Any], turn: ModelTurn) -> None:
        """Append the assistant message with its content blocks unchanged."""
        history.append(turn.native)

    def record_results(self, history: list[Any], results: Sequence[ToolResult]) -> None:
        """Append ONE user message holding a ``tool_result`` block per ``tool_use`` block."""
        blocks: list[dict[str, Any]] = []
        for result in results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": result.call_id,
                "content": result.content,
            }
            if not result.ok:
                block["is_error"] = True
            blocks.append(block)
        history.append({"role": "user", "content": blocks})
