"""Lists, dicts and comprehensions: reshaping data between your app and an LLM.

What it does:
    Shows list/dict/set comprehensions, generator expressions, ``sorted`` with ``key``,
    ``collections.Counter``/``defaultdict``, dict merging (``|``), unpacking and batching.

Why it matters in AI engineering:
    Most AI glue code is data reshaping: filter messages, group documents, index records by
    id, rank retrieval scores, batch texts for an embeddings endpoint, count tokens or words.

Practical example:
    ``extract_user_messages``, ``group_by_role``, ``index_by_id``, ``top_k``, ``batch`` and
    ``rank_documents`` (a toy vector search).

PHP comparison:
    * ``[f(x) for x in xs if cond]`` ~ ``array_map`` + ``array_filter`` in one readable line.
    * ``{d["id"]: d for d in docs}`` ~ ``array_column($docs, null, 'id')``.
    * ``sorted(xs, key=...)`` ~ ``usort`` but returns a new list; the sort is stable.
    * ``a | b`` merges dicts (right wins) ~ ``array_merge`` / ``+`` (PHP's ``+`` keeps left!).
    * ``{**a, "k": 1}`` ~ ``[...$a, 'k' => 1]``.
    * Assignment never copies: ``b = a`` shares one list (PHP arrays copy on write). Use
      ``list(a)``/``a.copy()`` (shallow) or ``copy.deepcopy`` for nested data.
    * Generator expressions ~ PHP generators (``yield``): lazy, memory-friendly.

Interview explanation:
    "I use comprehensions for simple transformations and generators for big or streaming
    data. I'm careful about shallow versus deep copies when messages are shared."

Run:
    python 01_python_foundations/src/04_list_dict_and_comprehensions.py
"""

import heapq
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import batched
from typing import Any

type Doc = dict[str, Any]


def extract_user_messages(messages: Sequence[Mapping[str, str]]) -> list[str]:
    """Return the content of every user message (list comprehension with a filter)."""
    return [m["content"] for m in messages if m["role"] == "user"]


def group_by_role(messages: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """Group message contents by role using ``defaultdict`` (no key-exists checks)."""
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for message in messages:
        grouped[message["role"]].append(message["content"])
    return dict(grouped)


def index_by_id(docs: Sequence[Doc]) -> dict[str, Doc]:
    """Index documents by their ``id`` (dict comprehension ~ ``array_column``)."""
    return {doc["id"]: doc for doc in docs}


def unique_tags(docs: Sequence[Doc]) -> set[str]:
    """Collect distinct tags across documents (set comprehension with nested loop)."""
    return {tag for doc in docs for tag in doc.get("tags", [])}


def flatten[T](nested: Sequence[Sequence[T]]) -> list[T]:
    """Flatten one level of nesting, e.g. a list of retrieved chunk lists."""
    return [item for inner in nested for item in inner]


def count_words(texts: Sequence[str]) -> Counter[str]:
    """Count lower-cased words across texts (``Counter`` ~ array_count_values)."""
    return Counter(word for text in texts for word in text.lower().split())


def top_k(scores: Mapping[str, float], k: int) -> list[tuple[str, float]]:
    """Return the ``k`` highest-scoring items, best first.

    Args:
        scores: Mapping of item id to score.
        k: How many items to return.

    Returns:
        ``(id, score)`` tuples sorted by score, descending.

    Raises:
        ValueError: If ``k`` is negative.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    return heapq.nlargest(k, scores.items(), key=lambda item: item[1])


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product of two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def rank_documents(
    query: Sequence[float], embeddings: Mapping[str, Sequence[float]], k: int
) -> list[tuple[str, float]]:
    """Toy vector search: score every document by dot product and keep the top ``k``."""
    return top_k({doc_id: dot(query, vector) for doc_id, vector in embeddings.items()}, k)


def merge_configs(*configs: Mapping[str, Any]) -> dict[str, Any]:
    """Merge dicts left to right; later values win (``|`` operator)."""
    merged: dict[str, Any] = {}
    for config in configs:
        merged = merged | dict(config)
    return merged


def batch[T](items: Sequence[T], size: int) -> Iterator[list[T]]:
    """Yield lists of at most ``size`` items, e.g. to respect embedding API limits.

    Args:
        items: Items to split.
        size: Maximum batch size.

    Yields:
        Consecutive batches; the last may be smaller.

    Raises:
        ValueError: If ``size`` < 1.
    """
    if size < 1:
        raise ValueError("size must be at least 1")
    for group in batched(items, size):
        yield list(group)


def number_chunks(chunks: Sequence[str], *, source: str) -> list[Doc]:
    """Attach ids and sources to chunks using ``enumerate`` and dict literals."""
    return [{"id": f"{source}#{i}", "text": text} for i, text in enumerate(chunks, start=1)]


def main() -> None:
    """Run a short demo."""
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Explain RAG"},
    ]
    print(extract_user_messages(messages))
    print(group_by_role(messages))

    docs: list[Doc] = [
        {"id": "a", "tags": ["rag", "python"]},
        {"id": "b", "tags": ["agents", "python"]},
    ]
    print(list(index_by_id(docs)), sorted(unique_tags(docs)))
    print(flatten([[1, 2], [3], []]))
    print(count_words(["the cat", "The dog"]).most_common(1))

    embeddings = {"a": [1.0, 0.0], "b": [0.6, 0.8], "c": [0.0, 1.0]}
    print(rank_documents([1.0, 0.2], embeddings, k=2))
    print(merge_configs({"temperature": 0.7, "n": 1}, {"temperature": 0.0}))
    print(list(batch(list(range(7)), 3)))
    print(number_chunks(["alpha", "beta"], source="guide.md"))

    original = [[1], [2]]
    shallow = list(original)
    shallow[0].append(99)  # nested list is shared!
    print("shallow copy shares nested data:", original)

    lazy = (len(text) for text in ["a", "bb", "ccc"])  # nothing computed yet
    print(sum(lazy))


if __name__ == "__main__":
    main()
