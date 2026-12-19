"""Circuit breaker: stop calling a dependency that is failing, and probe it later.

What it is:
    Retries help with a *blip*; during an *outage* they make things worse (more load on a struggling
    provider, more waiting for every caller). A circuit breaker fails fast instead.

States:
    * **closed**: calls pass through; consecutive failures are counted.
    * **open**: after ``failure_threshold`` consecutive failures, calls are rejected at once with
      :class:`CircuitOpenError` for ``recovery_timeout`` seconds.
    * **half-open**: after the timeout, *one* trial call is allowed. Success closes the circuit;
      failure re-opens it for another full timeout. Other callers are rejected while the trial runs.

Only failures matched by ``is_failure`` count (e.g. timeouts and 5xx, not "invalid request": a bad
argument says nothing about the dependency's health). The breaker is thread-safe and the clock is
injectable. Compose it *outside* retry: ``breaker.call(lambda: retry(op, policy))`` counts one
failure per exhausted retry sequence, not per attempt.

Limitations: state is per process (not shared between workers); one breaker per dependency.

Interview explanation:
    "Fail fast while a dependency is down, probe with a single request after a cool-down, and only
    count failures that indicate dependency health."
"""

import logging
import threading
import time
from collections.abc import Callable
from enum import StrEnum

from .retry import default_is_retryable

logger = logging.getLogger(__name__)


class CircuitOpenError(RuntimeError):
    """The circuit is open: the call was rejected without being attempted."""


class CircuitState(StrEnum):
    """Breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Thread-safe circuit breaker (see the module docstring)."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        is_failure: Callable[[Exception], bool] = default_is_retryable,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create a breaker.

        Args:
            failure_threshold: Consecutive failures that open the circuit.
            recovery_timeout: Seconds to stay open before allowing a trial call.
            is_failure: Which exceptions count as dependency failures.
            clock: Injectable monotonic clock.

        Raises:
            ValueError: If the threshold is below 1 or the timeout is not positive.
        """
        if failure_threshold < 1 or recovery_timeout <= 0:
            raise ValueError("failure_threshold must be >= 1 and recovery_timeout > 0")
        self._threshold = failure_threshold
        self._timeout = recovery_timeout
        self._is_failure = is_failure
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trial_in_flight = False

    @property
    def state(self) -> CircuitState:
        """Current state (an open circuit past its timeout reports ``half_open``)."""
        with self._lock:
            return self._effective_state()

    def _effective_state(self) -> CircuitState:
        if self._state is CircuitState.OPEN and self._clock() - self._opened_at >= self._timeout:
            return CircuitState.HALF_OPEN
        return self._state

    def call[T](self, operation: Callable[[], T]) -> T:
        """Run ``operation`` through the breaker.

        Raises:
            CircuitOpenError: If the circuit is open (or a trial call is already running).
            Exception: Whatever ``operation`` raises.
        """
        with self._lock:
            state = self._effective_state()
            if state is CircuitState.OPEN or (
                state is CircuitState.HALF_OPEN and self._trial_in_flight
            ):
                raise CircuitOpenError("circuit is open")
            trial = state is CircuitState.HALF_OPEN
            if trial:
                self._state = CircuitState.HALF_OPEN
                self._trial_in_flight = True
        try:
            result = operation()
        except Exception as exc:
            if self._is_failure(exc):
                self._record_failure(trial)
            else:
                self._record_success(trial)  # the dependency answered; the *request* was bad
            raise
        self._record_success(trial)
        return result

    def _record_success(self, trial: bool) -> None:
        with self._lock:
            if trial:
                self._trial_in_flight = False
                logger.info("circuit closed")
            self._state = CircuitState.CLOSED
            self._failures = 0

    def _record_failure(self, trial: bool) -> None:
        with self._lock:
            if trial:
                self._trial_in_flight = False
            self._failures += 1
            if trial or self._failures >= self._threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                logger.warning("circuit opened", extra={"failures": self._failures})
