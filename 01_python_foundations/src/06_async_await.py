r"""Async/await: running many slow LLM or API calls concurrently.

What it does:
    Demonstrates ``async def``/``await``, ``asyncio.gather``, a ``Semaphore`` for rate
    limiting, ``asyncio.timeout``, tolerant gathering, ``TaskGroup`` (structured
    concurrency), async generators for token streaming and ``asyncio.to_thread``.

Why it matters in AI engineering:
    An LLM call takes seconds and is pure waiting. Ten sequential calls take ten times as
    long as ten concurrent ones. Agents fan out tool calls, RAG embeds many chunks, and
    FastAPI (module 08) is async-first. Streaming responses are async iterators.

Practical example:
    ``fake_llm_call`` simulates an API call with ``asyncio.sleep``; the runners compare
    sequential, concurrent, bounded and failing scenarios. No network is used.

PHP comparison:
    * PHP-FPM gives each request its own process and blocks freely; Python's event loop
      runs many tasks in **one thread**, switching only at ``await`` points.
    * Closest PHP analogues: Guzzle promises, ReactPHP, Amp, Swoole or Fibers.
    * ``await`` is cooperative: one blocking call (``time.sleep``, a sync HTTP client) freezes
      every task. Use ``asyncio.sleep`` or push blocking work to ``asyncio.to_thread``.
    * ``asyncio.gather`` ~ ``Promise\all``; ``async with``/``async for`` have no PHP syntax.
    * Async helps with I/O waiting, not CPU-heavy work (use processes for that).

Interview explanation:
    "Async lets one process overlap many I/O waits. I bound concurrency with a semaphore to
    respect rate limits, set timeouts on every await, and use TaskGroup so a failure cancels
    sibling tasks instead of leaking them."

Run:
    python 01_python_foundations/src/06_async_await.py
"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterable, Sequence


class SimulatedCallError(RuntimeError):
    """Raised by :func:`fake_llm_call` when asked to fail."""


async def fake_llm_call(prompt: str, *, latency: float = 0.1, fail: bool = False) -> str:
    """Pretend to call an LLM API.

    Args:
        prompt: The prompt text.
        latency: Seconds to wait, simulating network and generation time.
        fail: Raise :class:`SimulatedCallError` after waiting.

    Returns:
        A canned answer containing the prompt.

    Raises:
        SimulatedCallError: If ``fail`` is true.
    """
    await asyncio.sleep(latency)  # yields control to the event loop
    if fail:
        raise SimulatedCallError(f"call failed for {prompt!r}")
    return f"answer to: {prompt}"


async def run_sequential(prompts: Sequence[str], *, latency: float = 0.1) -> list[str]:
    """Await calls one after another (total time ~ sum of latencies)."""
    return [await fake_llm_call(prompt, latency=latency) for prompt in prompts]


async def run_concurrent(prompts: Sequence[str], *, latency: float = 0.1) -> list[str]:
    """Run all calls at once with ``gather`` (total time ~ the slowest call)."""
    return list(await asyncio.gather(*(fake_llm_call(p, latency=latency) for p in prompts)))


async def run_bounded(prompts: Sequence[str], *, limit: int, latency: float = 0.1) -> list[str]:
    """Run concurrently but never more than ``limit`` calls at a time.

    Args:
        prompts: Prompts to send.
        limit: Maximum simultaneous calls (a rate-limit friendly cap).
        latency: Simulated latency per call.

    Returns:
        Answers in the same order as ``prompts``.

    Raises:
        ValueError: If ``limit`` < 1.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    semaphore = asyncio.Semaphore(limit)

    async def worker(prompt: str) -> str:
        async with semaphore:
            return await fake_llm_call(prompt, latency=latency)

    return list(await asyncio.gather(*(worker(p) for p in prompts)))


async def call_with_timeout(prompt: str, *, latency: float, timeout: float) -> str:
    """Abort a call that takes longer than ``timeout`` seconds.

    Raises:
        TimeoutError: If the call exceeds ``timeout``.
    """
    async with asyncio.timeout(timeout):
        return await fake_llm_call(prompt, latency=latency)


async def gather_tolerant(
    prompts: Sequence[str], *, failing: Iterable[str] = (), latency: float = 0.05
) -> tuple[list[str], list[Exception]]:
    """Run all calls and keep going when some fail (``return_exceptions=True``).

    Args:
        prompts: Prompts to send.
        failing: Prompts that should raise.
        latency: Simulated latency per call.

    Returns:
        A tuple of successful answers and collected exceptions.
    """
    failing_set = set(failing)
    results = await asyncio.gather(
        *(fake_llm_call(p, latency=latency, fail=p in failing_set) for p in prompts),
        return_exceptions=True,
    )
    answers = [r for r in results if isinstance(r, str)]
    errors = [r for r in results if isinstance(r, Exception)]
    return answers, errors


async def run_task_group(
    prompts: Sequence[str], *, failing: Iterable[str] = (), latency: float = 0.05
) -> list[str]:
    """Run calls in a ``TaskGroup``: the first failure cancels the rest.

    Raises:
        ExceptionGroup: Containing every error raised inside the group.
    """
    failing_set = set(failing)
    async with asyncio.TaskGroup() as group:
        tasks = [
            group.create_task(fake_llm_call(p, latency=latency, fail=p in failing_set))
            for p in prompts
        ]
    return [task.result() for task in tasks]


async def stream_tokens(text: str, *, delay: float = 0.0) -> AsyncIterator[str]:
    """Yield words one at a time, like a streaming LLM response."""
    for word in text.split():
        await asyncio.sleep(delay)
        yield word


async def collect_stream(stream: AsyncIterator[str]) -> str:
    """Consume an async iterator and join its pieces (``async for`` comprehension)."""
    return " ".join([token async for token in stream])


async def run_blocking[T](func: Callable[[], T]) -> T:
    """Run a blocking, synchronous function in a worker thread without freezing the loop."""
    return await asyncio.to_thread(func)


async def _demo() -> None:
    prompts = [f"question {i}" for i in range(5)]

    start = time.perf_counter()
    await run_sequential(prompts, latency=0.1)
    print(f"sequential: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    await run_concurrent(prompts, latency=0.1)
    print(f"concurrent: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    await run_bounded(prompts, limit=2, latency=0.1)
    print(f"bounded(2): {time.perf_counter() - start:.2f}s")

    try:
        await call_with_timeout("slow", latency=1.0, timeout=0.05)
    except TimeoutError:
        print("timeout caught")

    answers, errors = await gather_tolerant(["a", "b", "c"], failing=["b"])
    print(len(answers), "ok,", len(errors), "failed")

    try:
        await run_task_group(["a", "b"], failing=["b"])
    except* SimulatedCallError as group:  # `except*` handles ExceptionGroup members
        print("task group failed with", len(group.exceptions), "error(s)")

    print(await collect_stream(stream_tokens("tokens arrive one by one")))
    print(await run_blocking(lambda: sum(range(1_000))))


def main() -> None:
    """Run the demo (``asyncio.run`` starts the event loop, like a front controller)."""
    asyncio.run(_demo())


if __name__ == "__main__":
    main()
