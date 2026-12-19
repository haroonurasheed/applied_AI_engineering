"""Generic retry with exponential backoff, jitter and an overall time limit.

What it is:
    Module 02's ``retry_call`` retries *LLM* errors. Real systems also call tools, databases and
    HTTP APIs, whose "transient" errors look different. :func:`retry` is the same idea with the
    decision injected: you say which exceptions are retryable.

How it works:
    * Backoff maths is **reused** from Module 02's ``RetryPolicy`` (base delay, multiplier, cap,
      jitter, ``max_retries``): one policy type across the repository.
    * Only ``Exception`` subclasses are caught (never ``KeyboardInterrupt``/``SystemExit``).
    * A provider hint (``Retry-After``) can be supplied via ``retry_after_of``; one longer than the
      policy's ``max_delay`` means "give up now" (waiting that long is not worth it).
    * ``max_elapsed`` bounds the *total* time, including waits: retries multiply latency, so a
      request with a 5 s budget must not sleep through ten backoffs.
    * On exhaustion the **original** exception is raised (not a wrapper), so callers' ``except``
      clauses keep working.

Production problems:
    * **Only retry idempotent operations.** A retried "charge the card" can charge twice; use
      idempotency keys or do not retry.
    * Retries multiply load during an outage (retry storms). Combine with a circuit breaker
      (:mod:`~.circuit_breaker`) and keep ``max_retries`` small.
    * Never retry validation/auth errors: they will fail the same way.
    * Sleeping blocks the thread: this is the synchronous variant; an async twin is not provided.

Interview explanation:
    "Retry only what is transient and idempotent, back off exponentially with jitter, cap attempts
    and total time, honour server hints, and re-raise the original error when giving up."
"""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from llm_apis.base_client import RateLimitError, TransientError
from llm_apis.retry_handler import RetryPolicy

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetryEvent:
    """Passed to ``on_retry`` before each wait.

    Attributes:
        retry: 1 for the first retry.
        delay_s: Seconds about to be slept.
        error: The exception that triggered the retry.
    """

    retry: int
    delay_s: float
    error: Exception


def default_is_retryable(exc: Exception) -> bool:
    """Transient by default: timeouts, dropped connections and Module 02's recoverable errors."""
    return isinstance(exc, TimeoutError | ConnectionError | RateLimitError | TransientError)


def default_retry_after(exc: Exception) -> float | None:
    """Provider ``Retry-After`` hint carried by Module 02's ``RateLimitError`` (else ``None``)."""
    return exc.retry_after if isinstance(exc, RateLimitError) else None


def retry[T](
    operation: Callable[[], T],
    policy: RetryPolicy,
    *,
    is_retryable: Callable[[Exception], bool] = default_is_retryable,
    retry_after_of: Callable[[Exception], float | None] = default_retry_after,
    max_elapsed: float | None = None,
    on_retry: Callable[[RetryEvent], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Run ``operation``, retrying retryable failures according to ``policy``.

    Args:
        operation: Zero-argument callable; **must be safe to run more than once**.
        policy: Retry count and backoff (Module 02's ``RetryPolicy``).
        is_retryable: Decides whether an exception is worth retrying.
        retry_after_of: Optional server hint (seconds) for an exception.
        max_elapsed: Overall time limit in seconds (``None`` = unlimited).
        on_retry: Callback invoked before each wait (metrics, tests).
        sleep: Injectable sleep.
        rng: Injectable randomness for jitter.
        clock: Injectable monotonic clock.

    Returns:
        The operation's result.

    Raises:
        ValueError: If ``max_elapsed`` is not positive.
        Exception: The operation's last exception when attempts, time or hints run out, or the
            exception is not retryable.
    """
    if max_elapsed is not None and max_elapsed <= 0:
        raise ValueError("max_elapsed must be positive")
    started = clock()
    retries_done = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if not is_retryable(exc) or retries_done >= policy.max_retries:
                raise
            delay = policy.delay_for(retries_done + 1, retry_after=retry_after_of(exc), rng=rng)
            if delay is None:
                logger.warning("retry abandoned: server asked for a wait longer than max_delay")
                raise
            if max_elapsed is not None and (clock() - started) + delay > max_elapsed:
                logger.warning("retry abandoned: time budget exhausted")
                raise
            retries_done += 1
            logger.warning(
                "retry scheduled",
                extra={
                    "retry": retries_done,
                    "delay_s": round(delay, 3),
                    "error": type(exc).__name__,
                },
            )
            if on_retry is not None:
                on_retry(RetryEvent(retries_done, delay, exc))
            sleep(delay)
