"""Retry handling: bounded retries with exponential backoff, only for recoverable errors.

What it is:
    A small policy plus a function (:func:`retry_call`) and a client decorator
    (:class:`RetryingClient`) that re-run a failed LLM call when - and only when - retrying
    can plausibly help.

How it works:
    ``delay(n) = min(max_delay, base_delay x multiplier^(n-1))`` with *equal jitter*
    (half fixed, half random) so many clients do not retry in lockstep (thundering herd).
    A provider ``Retry-After`` hint is honoured; if it exceeds ``max_delay`` we stop instead of
    waiting longer than the budget. Retried: :class:`RateLimitError`, :class:`TransientError`.
    Never retried: authentication, invalid request, configuration, empty response, unknown.
    The SDKs' own retries are disabled (``max_retries=0``) so there is exactly one retry layer,
    visible in our logs.

Why it matters:
    Rate limits and brief outages are normal at scale. Without retries users see random
    failures; with unbounded or immediate retries you amplify an outage and burn money.

Practical implementation:
    ``RetryPolicy(max_retries=3)`` means at most 4 attempts and a hard upper bound on total
    sleep. ``sleep`` and ``rng`` are injectable so tests run instantly and deterministically.

Idempotency considerations:
    A retry is safe when repeating the request has no side effect other than cost. A plain
    completion qualifies (it is *semantically* idempotent: you may get different text, and a
    request that timed out client-side may still have been processed and billed, so you can pay
    twice). It is **not** safe to blindly retry operations that cause side effects, such as a
    tool call that sends an email or charges a card: make those idempotent with an idempotency
    key or a "have I done this already?" check *before* retrying (module 03/04). Also never
    retry non-recoverable errors: a 400 or 401 will fail identically every time.

Production problems:
    * Retry storms: always cap attempts, cap delay and add jitter.
    * Layered retries (SDK x your code x gateway) multiply: keep one layer.
    * Retrying inside a request that has its own deadline: budget total time.
    * Silent retries hide degradation: log every retry with attempt count and delay.

Interview explanation:
    "Retry only transient failures, bounded in attempts and delay, with exponential backoff and
    jitter, honouring Retry-After. I make sure the operation is idempotent or side-effect-free
    first, keep a single retry layer, and log every attempt."
"""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from .base_client import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    RateLimitError,
    TransientError,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How aggressively to retry.

    Attributes:
        max_retries: Retries after the first attempt (``0`` disables retrying).
        base_delay: Seconds before the first retry.
        max_delay: Upper bound for any single wait; also the longest ``Retry-After`` we accept.
        multiplier: Growth factor per retry.
        jitter: Randomise each wait between 50% and 100% of its nominal value.
    """

    max_retries: int = 3
    base_delay: float = 0.5
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: bool = True

    def __post_init__(self) -> None:
        """Validate the policy."""
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must be >= 0")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")

    def delay_for(
        self, retry_number: int, *, retry_after: float | None = None, rng: Callable[[], float]
    ) -> float | None:
        """Return how long to wait before retry number ``retry_number`` (1-based).

        Args:
            retry_number: 1 for the first retry, 2 for the second, ...
            retry_after: Provider-requested wait in seconds, if any.
            rng: Callable returning a float in ``[0, 1)`` (injectable for tests).

        Returns:
            Seconds to sleep, or ``None`` if the provider asked for a wait longer than
            ``max_delay`` (the caller should give up).
        """
        if retry_after is not None:
            return retry_after if retry_after <= self.max_delay else None
        delay = min(self.max_delay, self.base_delay * self.multiplier ** (retry_number - 1))
        return delay * (0.5 + 0.5 * rng()) if self.jitter else delay


def is_retryable(exc: BaseException) -> bool:
    """Return whether ``exc`` is a recoverable failure worth retrying."""
    return isinstance(exc, RateLimitError | TransientError)


def retry_call[T](
    operation: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Run ``operation``, retrying recoverable errors according to ``policy``.

    Args:
        operation: Zero-argument callable (it must be safe to run more than once).
        policy: Retry limits and backoff.
        sleep: Injectable sleep function.
        rng: Injectable random source for jitter.

    Returns:
        The operation's result.

    Raises:
        LLMError: The last error if attempts are exhausted, the error is not recoverable, or
            the provider's ``Retry-After`` exceeds the policy's ``max_delay``.
    """
    retries_done = 0
    while True:
        try:
            return operation()
        except LLMError as exc:
            if not is_retryable(exc):
                raise
            if retries_done >= policy.max_retries:
                logger.error("llm_retry exhausted", extra={"retries": retries_done})
                raise
            retry_after = exc.retry_after if isinstance(exc, RateLimitError) else None
            delay = policy.delay_for(retries_done + 1, retry_after=retry_after, rng=rng)
            if delay is None:
                logger.error("llm_retry abandoned: Retry-After exceeds max_delay")
                raise
            retries_done += 1
            logger.warning(
                "llm_retry scheduled",
                extra={
                    "retry": retries_done,
                    "max_retries": policy.max_retries,
                    "delay_s": round(delay, 3),
                    "error": type(exc).__name__,
                },
            )
            sleep(delay)


class RetryingClient(LLMClient):
    """Decorator that adds :func:`retry_call` behaviour to any :class:`LLMClient`."""

    def __init__(
        self,
        inner: LLMClient,
        policy: RetryPolicy,
        *,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        """Wrap ``inner``.

        Args:
            inner: The client to protect.
            policy: Retry limits and backoff.
            sleep: Injectable sleep function.
            rng: Injectable random source for jitter.
        """
        super().__init__(inner.provider, inner.model)
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._rng = rng

    def _send(self, request: LLMRequest) -> LLMResponse:
        def attempt() -> LLMResponse:
            # Public `complete` so every attempt is validated and logged by the inner client.
            return self._inner.complete(
                request.messages,
                system=request.system,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )

        return retry_call(
            attempt,
            self._policy,
            sleep=self._sleep,
            rng=self._rng,
        )
