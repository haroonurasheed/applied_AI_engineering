"""The tool-execution loop: LLM → tool request → execution → result → LLM … → final answer.

What it is:
    :class:`ToolLoop` drives the full cycle against any :class:`ToolCallingAdapter` (OpenAI or
    Anthropic) and returns a :class:`LoopResult` with the final text, every model turn and every
    tool result.

How it works:
    1. Send the conversation and the tool definitions to the model.
    2. If the reply contains no tool calls, that text is the final answer.
    3. Otherwise record the assistant turn **exactly as the provider returned it**, execute every
       requested call, and append one result per call id.
    4. Go to 1, at most ``max_iterations`` times.

    Provider rules the loop depends on: *every* call id must receive a result (otherwise the next
    request is rejected), results must follow the assistant turn that requested them, and Anthropic
    requires all results of one turn in a single user message. The adapters implement those rules;
    the loop only guarantees it hands them one result per call, in order.

Safety limits (loops are the main way an agent burns money):
    * ``max_iterations`` model calls; if the last reply still wants tools, the loop stops with
      :class:`MaxIterationsError` instead of running them.
    * ``max_calls_per_turn`` and ``max_total_tool_calls``: excess calls are *answered* with a
      ``call_limit_exceeded`` error result (keeping the history valid) rather than executed.
    * ``max_total_seconds`` wall-clock deadline checked before each model call.
    * A reply cut off by ``max_tokens`` that contains tool calls is never executed (its arguments
      may
      be truncated): :class:`TruncatedToolCallError`.

Error handling:
    Tool failures never abort the loop: they become error results so the model can explain or
    recover. Provider failures (module 02's :class:`~llm_apis.base_client.LLMError` family, after
    the
    adapter's retries) propagate to the caller unchanged.

Production problems:
    * Unbounded history growth: each iteration re-sends everything (module 07 covers trimming).
    * The model repeating the same failing call: bounded by the limits above; add repeat detection
      or a stricter budget for production.
    * ``LoopResult.history`` contains user data and tool output: do not log it at INFO.

Interview explanation:
    "A bounded while-loop around two calls: ask the model, run what it requests, feed back results.
    Correctness lives in the history: preserve the assistant turn verbatim, answer every call id,
    and cap iterations, calls, time and result size."
"""

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llm_apis.base_client import EmptyResponseError
from llm_apis.token_usage import TokenUsage, sum_usage

from .tool_executor import ToolCall, ToolExecutor, ToolResult
from .tool_registry import ToolRegistry
from .tool_schema import ToolError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """One model reply, normalised across providers.

    Attributes:
        text: Text the model produced (may accompany tool calls).
        tool_calls: Calls the model requested (empty for a final answer).
        usage: Provider-reported usage, or ``None``.
        latency_s: Seconds spent in the provider call.
        finish_reason: Provider stop/finish reason.
        truncated: Whether generation hit the token limit.
        native: Provider-native representation to append to the history verbatim.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: TokenUsage | None
    latency_s: float
    finish_reason: str | None
    truncated: bool
    native: Any


class ToolCallingAdapter(ABC):
    """Provider-specific half of the loop: wire formats and history rules."""

    provider: str
    model: str

    @abstractmethod
    def start(self, user_message: str) -> list[Any]:
        """Return a new provider-native history containing the user's message."""

    @abstractmethod
    def generate(
        self,
        history: Sequence[Any],
        *,
        system: str | None,
        registry: ToolRegistry,
        max_tokens: int,
    ) -> ModelTurn:
        """Call the model with the history and the registry's tools.

        Raises:
            llm_apis.base_client.LLMError: On provider failure (after any configured retries).
        """

    @abstractmethod
    def record_turn(self, history: list[Any], turn: ModelTurn) -> None:
        """Append the assistant turn to ``history`` exactly as the provider requires."""

    @abstractmethod
    def record_results(self, history: list[Any], results: Sequence[ToolResult]) -> None:
        """Append one result per tool call, in call order, in the provider's format."""


@dataclass(frozen=True, slots=True)
class LoopResult:
    """Everything that happened during one :meth:`ToolLoop.run`.

    Attributes:
        text: The final answer (empty only for partial results carried by errors).
        provider: Provider name.
        model: Model name.
        turns: Every model reply, in order.
        tool_results: Every tool result, in order.
        history: Snapshot of the provider-native history (sensitive: do not log).
    """

    text: str
    provider: str
    model: str
    turns: tuple[ModelTurn, ...]
    tool_results: tuple[ToolResult, ...]
    history: tuple[Any, ...]

    @property
    def iterations(self) -> int:
        """Number of model calls made."""
        return len(self.turns)

    @property
    def usage(self) -> TokenUsage | None:
        """Summed *reported* usage (a lower bound if any call reported none)."""
        return sum_usage(t.usage for t in self.turns)


class ToolLoopError(ToolError):
    """Base class for loop-level failures.

    Attributes:
        result: Partial :class:`LoopResult` up to the failure (``text`` is empty).
    """

    def __init__(self, message: str, result: LoopResult) -> None:
        """Create the error."""
        super().__init__(message)
        self.result = result


class MaxIterationsError(ToolLoopError):
    """The model still wanted tools after ``max_iterations`` model calls."""


class DeadlineExceededError(ToolLoopError):
    """The loop exceeded ``max_total_seconds``."""


class TruncatedToolCallError(ToolLoopError):
    """The model's reply was cut off mid tool call; nothing was executed."""


class ToolLoop:
    """Runs the bounded request → execute → respond cycle."""

    def __init__(
        self,
        adapter: ToolCallingAdapter,
        executor: ToolExecutor,
        *,
        system: str | None = None,
        max_tokens: int = 1024,
        max_iterations: int = 5,
        max_calls_per_turn: int = 8,
        max_total_tool_calls: int = 20,
        max_total_seconds: float = 120.0,
    ) -> None:
        """Create a loop.

        Args:
            adapter: Provider adapter (OpenAI or Anthropic).
            executor: Executes tool calls against its registry.
            system: Optional system prompt.
            max_tokens: Output token limit per model call.
            max_iterations: Maximum model calls per run.
            max_calls_per_turn: Tool calls executed per model reply; extras get error results.
            max_total_tool_calls: Tool calls executed per run; extras get error results.
            max_total_seconds: Wall-clock budget per run.

        Raises:
            ValueError: If any limit is not positive.
        """
        limits = (max_tokens, max_iterations, max_calls_per_turn, max_total_tool_calls)
        if min(limits) < 1 or max_total_seconds <= 0:
            raise ValueError("all limits must be positive")
        self._adapter = adapter
        self._executor = executor
        self._system = system
        self._max_tokens = max_tokens
        self._max_iterations = max_iterations
        self._max_per_turn = max_calls_per_turn
        self._max_total = max_total_tool_calls
        self._max_seconds = max_total_seconds

    def run(self, user_message: str) -> LoopResult:
        """Answer ``user_message``, calling tools as the model requests.

        Raises:
            ToolLoopError: A limit was hit (see subclasses; carries the partial result).
            llm_apis.base_client.LLMError: A provider failure (incl. empty final answer).
        """
        history = self._adapter.start(user_message)
        turns: list[ModelTurn] = []
        results: list[ToolResult] = []
        deadline = time.monotonic() + self._max_seconds

        def snapshot(text: str = "") -> LoopResult:
            return LoopResult(
                text, self._adapter.provider, self._adapter.model,
                tuple(turns), tuple(results), tuple(history),
            )  # fmt: skip

        for iteration in range(1, self._max_iterations + 1):
            if time.monotonic() > deadline:
                raise DeadlineExceededError(f"exceeded {self._max_seconds:g}s budget", snapshot())
            turn = self._adapter.generate(
                history, system=self._system, registry=self._executor.registry,
                max_tokens=self._max_tokens,
            )  # fmt: skip
            turns.append(turn)
            logger.info(
                "tool_loop turn",
                extra={"iteration": iteration, "tool_calls": len(turn.tool_calls),
                       "finish_reason": turn.finish_reason},
            )  # fmt: skip

            if not turn.tool_calls:
                if not turn.text.strip():
                    raise EmptyResponseError(
                        f"{self._adapter.provider} returned no final text "
                        f"(finish_reason={turn.finish_reason})"
                    )
                self._adapter.record_turn(history, turn)
                return snapshot(turn.text)
            if turn.truncated:
                raise TruncatedToolCallError("reply was cut off mid tool call", snapshot())
            if iteration == self._max_iterations:
                raise MaxIterationsError(
                    f"model still requested tools after {self._max_iterations} iterations",
                    snapshot(),
                )

            self._adapter.record_turn(history, turn)
            turn_results = self._run_calls(turn.tool_calls, already_executed=len(results))
            results.extend(turn_results)
            self._adapter.record_results(history, turn_results)

        raise AssertionError("unreachable: loop always returns or raises")  # pragma: no cover

    def _run_calls(self, calls: Sequence[ToolCall], *, already_executed: int) -> list[ToolResult]:
        """Execute what the budgets allow; answer the rest with an error result."""
        budget = min(self._max_per_turn, max(0, self._max_total - already_executed))
        executed = iter(self._executor.execute_all(calls[:budget]))
        results: list[ToolResult] = []
        for index, call in enumerate(calls):
            if index < budget:
                results.append(next(executed))
            else:
                results.append(
                    ToolResult.failure(
                        call,
                        "call_limit_exceeded",
                        "Too many tool calls were requested; this one was not run. "
                        "Answer with the information you already have or request fewer calls.",
                    )
                )
        return results
