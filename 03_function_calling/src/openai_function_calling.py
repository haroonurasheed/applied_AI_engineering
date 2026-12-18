"""OpenAI function calling, for both the Responses API and Chat Completions.

What it is:
    :class:`OpenAIToolAdapter`, the OpenAI half of the tool loop. It reuses module 02's
    :class:`~llm_apis.openai_client.OpenAIClient` (credentials, model, timeout, SDK instance with
    SDK
    retries disabled), module 02's error translation and retry policy, and its usage accounting.

Two wire formats (``api=``):
    * ``"responses"`` (default): OpenAI's current API; OpenAI's guide states newer models require it
      for tool calling. The model's ``output`` is a list of *items*. A function request is an item
      ``{"type": "function_call", "call_id", "name", "arguments": "<JSON string>"}``. You append the
      output items to ``input`` **unchanged** (reasoning items included) and answer each call with
      ``{"type": "function_call_output", "call_id", "output": "<string>"}``. The tool is declared
      flat:
      ``{"type": "function", "name", "description", "parameters", "strict"}``.
    * ``"chat_completions"``: the older API used by module 02. The assistant message carries
      ``tool_calls: [{"id", "type": "function", "function": {"name", "arguments"}}]``; each call is
      answered by ``{"role": "tool", "tool_call_id", "content"}``. Tools are declared as
      ``{"type": "function", "function": {...}}``.

How a turn works:
    1. ``generate`` sends history + tool definitions and reads back text and any function calls
       (several in one reply are *parallel tool calls*).
    2. ``record_turn`` appends the model's reply to the history verbatim.
    3. ``record_results`` appends one result per call id.

Why it matters:
    The two formats look similar and fail differently. Dropping a reasoning item, forgetting a call
    id, or sending ``arguments`` as an object (it is a JSON *string*) produces errors that only
    appear on the second request of a conversation.

Production problems:
    * Arguments are a JSON string that may be malformed or truncated: parsed by the executor, never
      trusted here. A reply cut off by the token limit is flagged ``truncated``.
    * ``tool_choice`` is left at its default (``auto``): the model may answer without a tool.
    * The Responses API stores responses server-side by default; set ``store`` per your data policy.
    * Only function tools are declared, so other item types (e.g. custom tool calls) are ignored.
    * Strict mode (``strict: true``) needs every field required and no optional defaults; this
      module
      uses non-strict schemas plus local validation instead.

Interview explanation:
    "Same loop, two protocols. In Responses I append output items verbatim and answer ``call_id``
    with
    ``function_call_output``; in Chat Completions I append the assistant message with
    ``tool_calls`` and
    answer each ``tool_call_id`` with a ``tool`` message. I keep arguments as untrusted strings
    until
    the executor validates them."
"""

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import openai
from llm_apis.base_client import EmptyResponseError, ProviderError
from llm_apis.openai_client import OpenAIClient, translate_openai_error
from llm_apis.retry_handler import RetryPolicy, retry_call
from llm_apis.token_usage import usage_from_openai, usage_from_openai_responses
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses import ResponseInputParam

from .execution_loop import ModelTurn, ToolCallingAdapter
from .tool_executor import ToolCall, ToolResult
from .tool_registry import ToolRegistry

OpenAIApi = Literal["responses", "chat_completions"]


class OpenAIToolAdapter(ToolCallingAdapter):
    """Tool-calling adapter for OpenAI models."""

    provider = "openai"

    def __init__(
        self,
        client: OpenAIClient,
        *,
        api: OpenAIApi = "responses",
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the adapter.

        Args:
            client: Module 02 client (supplies SDK, model name and timeout).
            api: Which OpenAI API to speak.
            retry_policy: Retry limits for recoverable errors; ``None`` disables retries.
            sleep: Injectable sleep (tests).
        """
        self._client = client
        self._api: OpenAIApi = api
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
        """Call OpenAI with the history and the registry's tools."""

        def attempt() -> ModelTurn:
            started = time.perf_counter()
            try:
                if self._api == "responses":
                    return self._responses_turn(history, system, registry, max_tokens, started)
                return self._chat_turn(history, system, registry, max_tokens, started)
            except openai.OpenAIError as exc:
                raise translate_openai_error(exc, self._client.timeout_seconds) from exc

        if self._retry is None:
            return attempt()
        return retry_call(attempt, self._retry, sleep=self._sleep)

    def record_turn(self, history: list[Any], turn: ModelTurn) -> None:
        """Append the model's reply verbatim (Responses: items; Chat: one message)."""
        if self._api == "responses":
            history.extend(turn.native)
        else:
            history.append(turn.native)

    def record_results(self, history: list[Any], results: Sequence[ToolResult]) -> None:
        """Append one result per call id."""
        for result in results:
            if self._api == "responses":
                history.append(
                    {
                        "type": "function_call_output",
                        "call_id": result.call_id,
                        "output": result.content,
                    }
                )
            else:
                history.append(
                    {"role": "tool", "tool_call_id": result.call_id, "content": result.content}
                )

    # -- Responses API ------------------------------------------------------------------------

    def _responses_turn(
        self,
        history: Sequence[Any],
        system: str | None,
        registry: ToolRegistry,
        max_tokens: int,
        started: float,
    ) -> ModelTurn:
        tools = registry.openai_responses_tools()
        response = self._client.sdk.responses.create(
            model=self.model,
            input=cast("ResponseInputParam", list(history)),
            instructions=system if system else openai.omit,
            tools=cast("Any", tools) if tools else openai.omit,
            max_output_tokens=max_tokens,
        )
        latency = time.perf_counter() - started
        if response.status in ("failed", "cancelled"):
            code = response.error.code if response.error else "unknown"
            raise ProviderError(f"openai response {response.status} ({code})")
        calls = tuple(
            ToolCall(item.call_id, item.name, item.arguments)
            for item in response.output
            if item.type == "function_call"
        )
        reason = response.incomplete_details.reason if response.incomplete_details else None
        return ModelTurn(
            text=response.output_text,
            tool_calls=calls,
            usage=usage_from_openai_responses(response),
            latency_s=latency,
            finish_reason=reason or response.status,
            truncated=response.status == "incomplete" and reason == "max_output_tokens",
            native=[item.model_dump(mode="json", exclude_none=True) for item in response.output],
        )

    # -- Chat Completions ---------------------------------------------------------------------

    def _chat_turn(
        self,
        history: Sequence[Any],
        system: str | None,
        registry: ToolRegistry,
        max_tokens: int,
        started: float,
    ) -> ModelTurn:
        messages: list[Any] = ([{"role": "system", "content": system}] if system else []) + list(
            history
        )
        tools = registry.openai_chat_tools()
        completion = self._client.sdk.chat.completions.create(
            model=self.model,
            messages=cast("list[ChatCompletionMessageParam]", messages),
            tools=cast("Any", tools) if tools else openai.omit,
            max_completion_tokens=max_tokens,
        )
        latency = time.perf_counter() - started
        if not completion.choices:
            raise EmptyResponseError("openai returned no choices")
        choice = completion.choices[0]
        message = choice.message
        function_calls = [tc for tc in (message.tool_calls or []) if tc.type == "function"]
        native: dict[str, Any] = {"role": "assistant", "content": message.content}
        if function_calls:
            native["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in function_calls
            ]
        return ModelTurn(
            text=message.content or "",
            tool_calls=tuple(
                ToolCall(tc.id, tc.function.name, tc.function.arguments) for tc in function_calls
            ),
            usage=usage_from_openai(completion),
            latency_s=latency,
            finish_reason=choice.finish_reason,
            truncated=choice.finish_reason == "length",
            native=native,
        )
