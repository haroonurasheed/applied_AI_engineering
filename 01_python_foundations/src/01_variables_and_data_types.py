"""Variables and data types: the raw material of every LLM request and response.

What it does:
    Shows Python's core types: ``str``, ``int``, ``float``, ``bool``, ``list``, ``tuple``,
    ``set``, ``dict`` and ``None``. Each has a small AI-flavoured use.

Why it matters in AI engineering:
    A chat request is a ``list`` of ``dict`` messages; an embedding is a ``list[float]``;
    deduplicating retrieved chunk ids is a ``set``; money is ``Decimal``, not ``float``;
    and the JSON a model returns arrives as these exact types.

Practical example:
    ``cosine_similarity`` (embedding comparison) and ``estimate_cost_usd`` (token billing).

PHP comparison:
    * Python is strongly typed at runtime: ``"5" + 1`` raises ``TypeError``. PHP coerces.
    * ``"0"`` is **truthy** in Python (falsy in PHP). Only ``""``, ``0``, ``0.0``, ``None``
      and empty containers are falsy.
    * ``int`` has unlimited size; ``/`` always returns ``float``; ``//`` floors toward
      negative infinity (``-7 // 2 == -4``) while PHP ``intdiv(-7, 2) === -3``.
    * ``list`` ~ indexed array, ``dict`` ~ associative array (insertion ordered, keys must be
      hashable), ``set`` ~ ``array_unique`` keys with fast membership, ``None`` ~ ``null``.
    * ``tuple`` has no PHP equivalent: an immutable, hashable sequence (think read-only array).
    * Strings are immutable sequences of Unicode code points (``len`` ~ ``mb_strlen``).

Interview explanation:
    "Python's built-ins map directly onto JSON, so request and response handling is native.
    I use ``Decimal`` for money, ``math.isclose`` for float comparison, tuples for immutable
    records and sets for deduplication."

Run:
    python 01_python_foundations/src/01_variables_and_data_types.py
"""

import math
from decimal import Decimal
from typing import Any


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity of two equal-length vectors (embeddings).

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        A value in ``[-1.0, 1.0]``; ``1.0`` means the vectors point the same way.

    Raises:
        ValueError: If lengths differ or either vector has zero magnitude.
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot compare a zero-magnitude vector")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (norm_a * norm_b)


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    *,
    input_usd_per_million: Decimal,
    output_usd_per_million: Decimal,
) -> Decimal:
    """Compute the cost of one LLM call without floating-point drift.

    Prices are arguments, never constants: they change, and differ per model.

    Args:
        input_tokens: Prompt tokens billed.
        output_tokens: Completion tokens billed.
        input_usd_per_million: USD per million input tokens.
        output_usd_per_million: USD per million output tokens.

    Returns:
        The exact cost in USD.

    Raises:
        ValueError: If a token count is negative.
    """
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    total = Decimal(input_tokens) * input_usd_per_million
    total += Decimal(output_tokens) * output_usd_per_million
    return total / Decimal(1_000_000)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def demo_strings() -> None:
    """Show string handling used when building prompts."""
    _section("str")
    prompt = "  Summarise the ticket in ONE sentence.  "
    print(repr(prompt.strip().lower()))  # methods return new strings: str is immutable
    model, version = "example-model", 2
    print(f"{model}-v{version}")  # f-string ~ PHP "{$model}-v{$version}"
    text = "naïve café 日本"
    print(len(text), "characters,", len(text.encode("utf-8")), "UTF-8 bytes")
    row = "a,b,c"
    print(row.split(","), " | ".join(["x", "y"]))  # explode / implode
    template = "line one\nline two"
    print(template.splitlines())  # ~ explode("\n", $template)


def demo_numbers() -> None:
    """Show int, float and Decimal behaviour that matters for tokens and cost."""
    _section("int / float / Decimal")
    context_window = 128_000  # underscores are only for readability
    print(context_window // 3, context_window % 3, divmod(context_window, 3))
    print(-7 // 2, "(floors; PHP intdiv gives -3)")
    print(2**100, "(no integer overflow)")
    print(0.1 + 0.2, 0.1 + 0.2 == 0.3, math.isclose(0.1 + 0.2, 0.3))
    cost = estimate_cost_usd(
        1_000,
        500,
        input_usd_per_million=Decimal("3"),
        output_usd_per_million=Decimal("15"),
    )
    print(f"Example cost with placeholder prices: ${cost}")


def demo_booleans_and_none() -> None:
    """Show truthiness rules, which differ from PHP in a few important places."""
    _section("bool / None")
    samples: list[object] = ["", "0", "False", 0, 0.0, [], {}, None, [0]]
    for value in samples:
        print(f"{value!r:>8} -> {bool(value)}")
    api_key: str | None = None
    print("key missing" if api_key is None else "key present")  # identity check for None
    print(api_key or "fallback")  # `or` returns an operand, like PHP's ?:


def demo_collections() -> None:
    """Show list, tuple, set and dict in LLM-shaped data."""
    _section("list / tuple / set / dict")
    messages = [  # list of dicts == the JSON body of a chat request
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Hello"},
    ]
    messages.append({"role": "assistant", "content": "Hi!"})
    print(len(messages), messages[-1]["content"])

    usage = (120, 45)  # tuple: fixed record, cannot be modified
    prompt_tokens, completion_tokens = usage  # unpacking ~ PHP list($a, $b) = $usage
    print(prompt_tokens + completion_tokens)

    retrieved_ids = ["doc1", "doc2", "doc1", "doc3"]
    unique_ids = set(retrieved_ids)  # unordered, no duplicates
    print(sorted(unique_ids), {"doc1", "doc9"} & unique_ids, {"doc1"} | {"doc2"})

    config: dict[str, Any] = {"temperature": 0.2, "max_tokens": 256}
    print(config.get("top_p", 1.0))  # ~ $config['top_p'] ?? 1.0
    config.setdefault("stop", [])
    print(config)
    print(type(config).__name__, isinstance(True, int))  # bool is a subclass of int


def main() -> None:
    """Run every demo in this file."""
    demo_strings()
    demo_numbers()
    demo_booleans_and_none()
    demo_collections()


if __name__ == "__main__":
    main()
