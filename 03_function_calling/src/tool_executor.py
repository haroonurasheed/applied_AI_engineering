"""Tool execution: run model-requested tools safely and always return a structured result.

What it is:
    :class:`ToolExecutor` takes provider-neutral :class:`ToolCall` objects and returns
    :class:`ToolResult` objects. **It never raises for a bad call**: every failure becomes a result
    the model can read and react to, because a tool call that gets no answer breaks the
    conversation (both providers require a result for every call id).

How it works (per call):
    1. look the name up in the registry (allow-list) → ``unknown_tool``
    2. parse and validate arguments → ``invalid_arguments`` (field-level problems, no values)
    3. run the handler in a worker thread with a timeout → ``timeout``
    4. expected domain failure (:class:`~.tool_schema.ToolFailureError`) → ``tool_failure`` with its
       safe message; any other exception → generic ``tool_error`` (details only in server logs)
    5. serialise the return value to JSON, bounded by ``max_result_chars`` →
       ``result_not_serializable`` / ``result_too_large``

    Several calls in one model turn (parallel tool calls) are executed concurrently and returned in
    the original order.

Why it matters (security):
    Only registered handlers can run, only with validated arguments, never ``eval``/``exec``,
    never with arbitrary SQL or shell. Time and output size are bounded so one call cannot stall or
    flood the conversation. Logs contain tool names, ids, outcomes and durations, **never arguments
    or results** (they may hold personal data or secrets).

Production problems:
    * **Timeouts cannot kill a thread.** A hung handler keeps running in the background and
      occupies a worker. The pool is bounded so leaks are bounded; for hard isolation run risky
      tools
      in a subprocess or container. Prefer handlers that take their own network timeouts.
    * Side-effecting tools need idempotency keys; this module's example tools are read-only.
    * Return less, not more: huge results waste tokens and can carry prompt-injection payloads
      (treat tool output as untrusted data).

Interview explanation:
    "The executor is a total function: any call, valid or not, yields a structured result. It
    enforces allow-listing, validation, time and size limits, and separates errors the model should
    see from internals that only go to logs."
"""

import json
import logging
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from pydantic_core import PydanticSerializationError, to_jsonable_python

from .tool_registry import ToolRegistry, UnknownToolError
from .tool_schema import Tool, ToolFailureError, ToolInput
from .tool_validation import ToolArgumentError, parse_arguments, validate_arguments

logger = logging.getLogger(__name__)

_MAX_FAILURE_MESSAGE_CHARS = 500


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A provider-neutral request from the model to run a tool.

    Attributes:
        id: Provider-assigned call id; the result must reference it.
        name: Requested tool name (untrusted).
        arguments: JSON string (OpenAI), decoded mapping (Anthropic) or ``None`` (untrusted).
    """

    id: str
    name: str
    arguments: str | Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class ToolResult:
    """The structured outcome of one tool call.

    Attributes:
        call_id: The id of the :class:`ToolCall` this answers.
        name: Tool name as requested.
        ok: Whether the tool ran and returned a value.
        content: JSON text sent back to the model: ``{"ok": true, "result": ...}`` or
            ``{"ok": false, "error": {"type": ..., "message": ..., ...}}``.
        error_type: ``None`` on success, else one of ``unknown_tool``, ``invalid_arguments``,
            ``timeout``, ``tool_failure``, ``tool_error``, ``result_not_serializable``,
            ``result_too_large`` or ``call_limit_exceeded``.
        duration_s: Time spent executing (0 for calls rejected before running).
    """

    call_id: str
    name: str
    ok: bool
    content: str
    error_type: str | None = None
    duration_s: float = 0.0

    @classmethod
    def failure(
        cls,
        call: ToolCall,
        error_type: str,
        message: str,
        *,
        problems: Sequence[str] = (),
        duration_s: float = 0.0,
        extra: Mapping[str, Any] | None = None,
    ) -> Self:
        """Build an error result for ``call``."""
        error: dict[str, Any] = {"type": error_type, "message": message}
        if problems:
            error["problems"] = list(problems)
        if extra:
            error.update(extra)
        content = json.dumps({"ok": False, "error": error})
        return cls(call.id, call.name, False, content, error_type, duration_s)

    @classmethod
    def success(cls, call: ToolCall, result_json: str, duration_s: float) -> Self:
        """Build a success result from already-serialised JSON."""
        return cls(
            call.id, call.name, True, f'{{"ok": true, "result": {result_json}}}', None, duration_s
        )


@dataclass(slots=True)
class _Pending:
    call: ToolCall
    tool: Tool[Any]
    arguments: ToolInput
    future: Future[object]
    started: float


class ToolExecutor:
    """Executes tool calls against a :class:`ToolRegistry` with limits (see module docstring)."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        timeout_seconds: float = 10.0,
        max_result_chars: int = 8_000,
        max_workers: int = 4,
    ) -> None:
        """Create an executor.

        Args:
            registry: The allow-list of runnable tools.
            timeout_seconds: Per-call wall-clock limit.
            max_result_chars: Largest serialised result returned to the model.
            max_workers: Worker threads (bounds concurrency and leaked hung calls).

        Raises:
            ValueError: If a limit is not positive.
        """
        if timeout_seconds <= 0 or max_result_chars < 1 or max_workers < 1:
            raise ValueError("timeout_seconds, max_result_chars and max_workers must be positive")
        self._registry = registry
        self._timeout = timeout_seconds
        self._max_chars = max_result_chars
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tool")

    @property
    def registry(self) -> ToolRegistry:
        """The registry this executor resolves tools from."""
        return self._registry

    def close(self) -> None:
        """Release worker threads without waiting for hung handlers."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> Self:
        """Enter a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the executor."""
        self.close()

    def execute(self, call: ToolCall) -> ToolResult:
        """Execute one call (never raises for invalid calls or failing tools)."""
        return self.execute_all([call])[0]

    def execute_all(self, calls: Sequence[ToolCall]) -> list[ToolResult]:
        """Execute calls concurrently and return results in the order of ``calls``."""
        slots: list[ToolResult | _Pending] = [self._prepare(call) for call in calls]
        results = [self._finish(slot) if isinstance(slot, _Pending) else slot for slot in slots]
        for result in results:
            self._log(result)
        return results

    # -- internals ----------------------------------------------------------------------------

    def _prepare(self, call: ToolCall) -> ToolResult | _Pending:
        """Resolve and validate; on success, submit the handler to the pool."""
        try:
            tool = self._registry.get(call.name)
        except UnknownToolError as exc:
            return ToolResult.failure(
                call,
                "unknown_tool",
                f"Unknown tool {call.name[:64]!r}. Use one of the available tools.",
                extra={"available_tools": list(exc.available)},
            )
        try:
            arguments = validate_arguments(tool, parse_arguments(call.arguments))
        except ToolArgumentError as exc:
            return ToolResult.failure(
                call,
                "invalid_arguments",
                f"{exc} [{exc.kind}]. Fix the arguments and call the tool again.",
                problems=exc.problems,
            )
        started = time.perf_counter()
        future: Future[object] = self._pool.submit(tool.handler, arguments)
        return _Pending(call, tool, arguments, future, started)

    def _finish(self, pending: _Pending) -> ToolResult:
        """Wait for a submitted handler and convert the outcome to a result."""
        call = pending.call
        remaining = max(0.0, self._timeout - (time.perf_counter() - pending.started))
        try:
            value = pending.future.result(timeout=remaining)
        except TimeoutError:
            pending.future.cancel()  # only helps if it has not started; a running thread continues
            return ToolResult.failure(
                call,
                "timeout",
                f"Tool did not finish within {self._timeout:g} seconds.",
                duration_s=self._timeout,
            )
        except ToolFailureError as exc:
            return ToolResult.failure(
                call,
                "tool_failure",
                str(exc)[:_MAX_FAILURE_MESSAGE_CHARS],
                duration_s=time.perf_counter() - pending.started,
            )
        except Exception:
            logger.exception(
                "tool raised unexpectedly", extra={"tool": call.name, "call_id": call.id}
            )
            return ToolResult.failure(
                call,
                "tool_error",
                "The tool failed with an internal error. Do not retry with the same input.",
                duration_s=time.perf_counter() - pending.started,
            )
        duration = time.perf_counter() - pending.started
        try:
            result_json = json.dumps(to_jsonable_python(value))
        except (PydanticSerializationError, TypeError, ValueError, RecursionError):
            return ToolResult.failure(
                call,
                "result_not_serializable",
                "The tool returned data that is not JSON.",
                duration_s=duration,
            )
        if len(result_json) > self._max_chars:
            return ToolResult.failure(
                call,
                "result_too_large",
                f"Result exceeds {self._max_chars} characters. Request less data.",
                duration_s=duration,
            )
        return ToolResult.success(call, result_json, duration)

    @staticmethod
    def _log(result: ToolResult) -> None:
        """Log the outcome (no arguments, no result content)."""
        logger.info(
            "tool_call finished",
            extra={
                "tool": result.name,
                "call_id": result.call_id,
                "ok": result.ok,
                "error_type": result.error_type,
                "duration_ms": round(result.duration_s * 1000, 1),
            },
        )
