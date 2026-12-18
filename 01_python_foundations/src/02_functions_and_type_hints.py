"""Functions and type hints: small, typed, reusable building blocks.

What it does:
    Covers parameters (positional, keyword-only, defaults, ``*args``, ``**kwargs``), return
    types, ``X | None`` for optional values, generics, closures and decorators.

Why it matters in AI engineering:
    LLM apps are pipelines of small functions (build prompt, count tokens, trim, chunk).
    Type hints document the contract, catch bugs with ``mypy`` and are the source of truth
    for tool schemas later (module 03: a typed function becomes a tool definition).

Practical example:
    ``build_prompt``, ``estimate_tokens``, ``truncate_to_budget``, ``chunk_text`` and a
    ``timed`` decorator, i.e. the helpers every RAG or agent project needs.

PHP comparison:
    * Hints are **not enforced at runtime** (PHP enforces scalar types with
      ``declare(strict_types=1)``); ``mypy`` checks them statically, like PHPStan/Psalm.
    * ``str | None`` ~ ``?string``; ``list[str]`` ~ ``string[]`` docblock, but real syntax.
    * Keyword-only (``*,``) and positional-only (``/``) markers; call by name like PHP 8
      named arguments, but the function author decides which parameters allow it.
    * Default values are evaluated **once** at definition: never use ``[]`` or ``{}``.
    * Objects are passed by reference (like PHP objects); rebinding a name does not affect
      the caller.
    * Decorators ~ middleware or attributes wrapping a callable.

Interview explanation:
    "I annotate every public function and run mypy in strict mode. I use keyword-only
    arguments for options, ``None`` defaults instead of mutable defaults, and decorators for
    cross-cutting concerns like timing or retries."

Run:
    python 01_python_foundations/src/02_functions_and_type_hints.py
"""

import functools
import logging
import math
import time
from collections.abc import Callable, Sequence
from string import Formatter
from typing import Literal

logger = logging.getLogger(__name__)

type Role = Literal["system", "user", "assistant", "tool"]
type Message = dict[str, str]


def make_message(role: Role, content: str, *, name: str | None = None) -> Message:
    """Build a chat message dict.

    Args:
        role: Who is speaking.
        content: The message text.
        name: Optional participant or tool name (keyword-only).

    Returns:
        A message dict ready to place in a request body.
    """
    message: Message = {"role": role, "content": content}
    if name is not None:
        message["name"] = name
    return message


def build_prompt(template: str, /, **variables: str) -> str:
    """Fill a ``{placeholder}`` template, failing loudly if a variable is missing.

    ``template`` is positional-only, so a variable may itself be called ``template``.

    Args:
        template: Text containing simple ``{name}`` placeholders.
        **variables: Values for the placeholders.

    Returns:
        The rendered prompt.

    Raises:
        ValueError: If the template needs variables that were not supplied.
    """
    needed = {field for _, field, _, _ in Formatter().parse(template) if field}
    missing = needed - variables.keys()
    if missing:
        raise ValueError(f"Missing prompt variables: {sorted(missing)}")
    return template.format(**variables)


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Roughly estimate the token count of ``text``.

    A heuristic (about 4 characters per token for English). Real tokenizers arrive in
    module 07; this is enough to budget context windows safely.

    Args:
        text: Text to measure.
        chars_per_token: Average characters per token.

    Returns:
        Estimated token count (rounded up).

    Raises:
        ValueError: If ``chars_per_token`` is not positive.
    """
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive")
    return math.ceil(len(text) / chars_per_token)


@functools.cache
def estimate_tokens_cached(text: str) -> int:
    """Memoized :func:`estimate_tokens` (``functools.cache`` ~ a tiny in-process cache)."""
    return estimate_tokens(text)


def truncate_to_budget(
    text: str, max_tokens: int, *, chars_per_token: float = 4.0, suffix: str = "..."
) -> str:
    """Trim ``text`` so its estimated size fits in ``max_tokens``.

    Args:
        text: Text to shorten.
        max_tokens: Token budget.
        chars_per_token: Heuristic used by :func:`estimate_tokens`.
        suffix: Marker appended when text was cut.

    Returns:
        ``text`` unchanged if it fits, else a shortened copy ending in ``suffix``.

    Raises:
        ValueError: If ``max_tokens`` is negative.
    """
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    max_chars = int(max_tokens * chars_per_token)
    if len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


def chunk_text(text: str, *, size: int, overlap: int = 0) -> list[str]:
    """Split ``text`` into fixed-size character chunks with optional overlap (for RAG).

    Args:
        text: Text to split.
        size: Maximum characters per chunk.
        overlap: Characters shared between neighbouring chunks.

    Returns:
        The chunks in order; an empty list for empty text.

    Raises:
        ValueError: If ``size`` < 1 or ``overlap`` is not in ``[0, size)``.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and < size")
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def add_stop_sequence(sequence: str, existing: list[str] | None = None) -> list[str]:
    """Return a new stop-sequence list; shows the safe alternative to ``existing=[]``.

    Args:
        sequence: Stop sequence to add.
        existing: Current sequences, left unmodified.

    Returns:
        A new list containing ``existing`` plus ``sequence``.
    """
    stops = [] if existing is None else list(existing)
    stops.append(sequence)
    return stops


def first[T](items: Sequence[T], default: T | None = None) -> T | None:
    """Return the first item or ``default`` (a generic function, PEP 695 syntax).

    Args:
        items: Any sequence.
        default: Value returned when ``items`` is empty.

    Returns:
        The first element, or ``default``.
    """
    return items[0] if items else default


def total_tokens(*counts: int) -> int:
    """Sum any number of token counts (``*args`` collects extras into a tuple)."""
    return sum(counts)


def make_token_counter(chars_per_token: float) -> Callable[[str], int]:
    """Return a counter with ``chars_per_token`` baked in (a closure).

    Args:
        chars_per_token: Heuristic captured by the returned function.

    Returns:
        A function mapping text to an estimated token count.
    """

    def count(text: str) -> int:
        return estimate_tokens(text, chars_per_token)

    return count


def timed[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Log how long ``func`` takes (a decorator that preserves the signature).

    Args:
        func: Function to wrap.

    Returns:
        The wrapped function with the same parameters and return type.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.debug("%s took %.4fs", func.__name__, time.perf_counter() - start)

    return wrapper


@timed
def render_conversation(messages: Sequence[Message]) -> str:
    """Render messages as ``role: content`` lines (used to show ``@timed`` in action)."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def main() -> None:
    """Run a short demo."""
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    print(make_message("user", "Hi", name="haroon"))
    print(build_prompt("Translate to {lang}: {text}", lang="French", text="hello"))
    try:
        build_prompt("Hello {name}")
    except ValueError as exc:
        print("Caught:", exc)
    print(estimate_tokens("A short prompt about invoices."))
    print(truncate_to_budget("word " * 100, 10))
    print(chunk_text("abcdefghij", size=4, overlap=1))
    print(add_stop_sequence("END"), first([], default="empty"), total_tokens(10, 20, 5))
    counter = make_token_counter(2.0)
    print(counter("abcdefgh"))
    print(render_conversation([make_message("user", "ping"), make_message("assistant", "pong")]))


if __name__ == "__main__":
    main()
