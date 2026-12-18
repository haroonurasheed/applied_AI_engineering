"""Exceptions and error handling: failing safely when models and tools misbehave.

What it does:
    Demonstrates a custom exception hierarchy, ``try/except/else/finally``, exception
    chaining (``raise ... from``), narrow catching and retry with exponential backoff.

Why it matters in AI engineering:
    LLM systems fail constantly: rate limits, timeouts, malformed JSON, tools that raise.
    Good code distinguishes *transient* errors (retry) from *permanent* ones (surface), never
    swallows errors silently, and keeps the original cause for debugging.

Practical example:
    ``parse_tool_call`` (bad model JSON), ``execute_tool`` (tool errors wrapped in a domain
    exception) and ``call_with_retry`` (backoff on rate limits).

PHP comparison:
    * ``try/catch/finally`` is the same idea; Python adds ``else`` (runs only if no error).
    * ``except A, B`` is written ``except (A, B):``; ``except*`` handles ``ExceptionGroup``.
    * ``raise NewError(...) from exc`` ~ ``new NewError($msg, 0, $previous)``.
    * Exceptions subclass ``Exception`` (not ``Throwable``/``Error`` split); a bare
      ``except:`` also catches ``KeyboardInterrupt``, so never use it.
    * Python style is EAFP ("ask forgiveness"): try, then handle, instead of pre-checking.
    * Exceptions are cheap enough to use for normal control flow (e.g. ``StopIteration``).

Interview explanation:
    "I define a small hierarchy rooted in one base class so callers can catch broadly or
    narrowly. I retry only transient errors, cap attempts, back off exponentially, log each
    retry and chain the original cause."

Run:
    python 01_python_foundations/src/05_exceptions_and_error_handling.py
"""

import json
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base class for all errors raised by this example's LLM helpers."""


class RateLimitError(LLMError):
    """The provider asked us to slow down (transient: safe to retry)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        """Create the error.

        Args:
            message: Human-readable description.
            retry_after: Seconds the server asked us to wait, if known.
        """
        super().__init__(message)
        self.retry_after = retry_after


class InvalidResponseError(LLMError):
    """The model returned something we cannot use (permanent for this response)."""


class ToolExecutionError(LLMError):
    """A tool requested by the model failed or was unknown."""

    def __init__(self, tool_name: str, message: str) -> None:
        """Create the error.

        Args:
            tool_name: Name of the tool that failed.
            message: Human-readable description.
        """
        super().__init__(f"Tool {tool_name!r}: {message}")
        self.tool_name = tool_name


def parse_tool_call(raw: str) -> tuple[str, dict[str, Any]]:
    """Parse ``{"name": ..., "arguments": {...}}`` produced by a model.

    Args:
        raw: JSON text from the model.

    Returns:
        The tool name and its arguments.

    Raises:
        InvalidResponseError: If the text is not valid JSON or has the wrong shape.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidResponseError(f"Model returned invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise InvalidResponseError("Tool call must be a JSON object")
    name, arguments = data.get("name"), data.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise InvalidResponseError("Tool call needs a string 'name' and an object 'arguments'")
    return name, arguments


def execute_tool(
    registry: Mapping[str, Callable[..., Any]], name: str, arguments: Mapping[str, Any]
) -> Any:
    """Run a registered tool, converting every failure into :class:`ToolExecutionError`.

    The broad ``except Exception`` is deliberate: this is the boundary between untrusted
    model requests and our code, and one bad tool must not crash the agent loop.

    Args:
        registry: Mapping of tool name to callable.
        name: Requested tool name.
        arguments: Keyword arguments for the tool.

    Returns:
        Whatever the tool returns.

    Raises:
        ToolExecutionError: If the tool is unknown, the arguments do not fit or it raises.
    """
    try:
        tool = registry[name]
    except KeyError as exc:
        raise ToolExecutionError(name, "unknown tool") from exc
    try:
        return tool(**arguments)
    except TypeError as exc:
        raise ToolExecutionError(name, f"bad arguments ({exc})") from exc
    except Exception as exc:
        logger.exception("Tool %s raised", name)
        raise ToolExecutionError(name, f"failed ({type(exc).__name__})") from exc


def call_with_retry[T](
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``operation``, retrying on :class:`RateLimitError` with exponential backoff.

    Args:
        operation: Zero-argument callable to run.
        max_attempts: Total attempts, including the first.
        base_delay: Delay before the first retry; doubles each time.
        sleep: Injectable sleep so tests run instantly.

    Returns:
        The operation's result.

    Raises:
        ValueError: If ``max_attempts`` < 1.
        RateLimitError: If every attempt was rate limited.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    attempt = 0
    while True:
        attempt += 1
        try:
            result = operation()
        except RateLimitError as exc:
            if attempt >= max_attempts:
                logger.error("Giving up after %d attempts", attempt)
                raise
            delay = (
                exc.retry_after if exc.retry_after is not None else base_delay * 2 ** (attempt - 1)
            )
            logger.warning(
                "Rate limited (attempt %d/%d); retrying in %.2fs", attempt, max_attempts, delay
            )
            sleep(delay)
        else:
            return result  # runs only when no exception occurred
        finally:
            logger.debug("Attempt %d finished", attempt)  # always runs


def main() -> None:
    """Run a short demo."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(parse_tool_call('{"name": "search", "arguments": {"q": "rag"}}'))
    try:
        parse_tool_call("not json {")
    except InvalidResponseError as exc:
        print("Caught:", exc, "| cause:", type(exc.__cause__).__name__)

    registry: dict[str, Callable[..., Any]] = {"add": lambda a, b: a + b, "boom": lambda: 1 / 0}
    print(execute_tool(registry, "add", {"a": 1, "b": 2}))
    for name, args in [("add", {"a": 1}), ("missing", {}), ("boom", {})]:
        try:
            execute_tool(registry, name, args)
        except ToolExecutionError as exc:
            print("Caught:", exc)

    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RateLimitError("429 Too Many Requests")
        return "ok"

    print(call_with_retry(flaky, base_delay=0.01))


if __name__ == "__main__":
    main()
