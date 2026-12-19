"""Failure injection and deterministic time for tests (and demos).

LLM systems fail in ways happy-path tests never see: rate limits, timeouts, empty or garbled
replies, slow calls. This module makes those failures *scriptable* so retry, fallback and
degradation logic can be tested deterministically, with no network and no real waiting.

* :class:`Script`: an ordered list of outcomes consumed one per call. An ``Exception`` instance is
  raised; anything else is returned. After the script is exhausted the last outcome repeats (or an
  ``IndexError`` is raised with ``strict=True``, which catches "called more often than planned").
* :class:`FaultyClient`: a Module 02 ``LLMClient`` driven by a script: ``None`` delegates to the
  wrapped client, an exception is raised, a string becomes the response text (e.g. malformed JSON).
* :class:`ManualClock`: a fake monotonic clock whose ``sleep`` just advances time, so a test of
  "give up after 10 s" runs instantly and exactly.

Used by this module's own tests and reusable by every other module's tests.
"""

import threading
from collections.abc import Callable
from typing import Any

from llm_apis.base_client import LLMClient, LLMRequest, LLMResponse


class Script:
    """A sequence of outcomes (see the module docstring)."""

    def __init__(self, *outcomes: object, strict: bool = False) -> None:
        """Create a script.

        Args:
            *outcomes: Exceptions to raise or values to return, one per call.
            strict: Raise ``IndexError`` once the script is exhausted instead of repeating the last.

        Raises:
            ValueError: If no outcomes are given.
        """
        if not outcomes:
            raise ValueError("a script needs at least one outcome")
        self._outcomes = list(outcomes)
        self._strict = strict
        self._lock = threading.Lock()
        self.calls = 0

    def next(self) -> object:
        """Consume the next outcome (raising it if it is an exception)."""
        with self._lock:
            index = self.calls
            self.calls += 1
        if index >= len(self._outcomes):
            if self._strict:
                raise IndexError(f"script exhausted after {len(self._outcomes)} calls")
            index = len(self._outcomes) - 1
        outcome = self._outcomes[index]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def __call__(self) -> Any:
        """Use the script as a zero-argument operation."""
        return self.next()


class FaultyClient(LLMClient):
    """An ``LLMClient`` whose behaviour per call is scripted (see the module docstring)."""

    def __init__(self, inner: LLMClient, script: Script) -> None:
        """Wrap ``inner``; outcomes: ``None`` = delegate, exception = raise, str = reply text."""
        super().__init__(inner.provider, inner.model)
        self._inner = inner
        self._script = script

    def _send(self, request: LLMRequest) -> LLMResponse:
        outcome = self._script.next()
        if outcome is None:
            return self._inner.complete(
                request.messages,
                system=request.system,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
        if isinstance(outcome, str):
            return LLMResponse(self.provider, self.model, outcome, None, 0.0, "stop")
        raise TypeError(f"unsupported script outcome: {type(outcome).__name__}")  # pragma: no cover


class ManualClock:
    """A fake clock: ``now()`` only moves when ``sleep``/``advance`` is called."""

    def __init__(self, start: float = 0.0) -> None:
        """Start at ``start`` seconds."""
        self._now = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        """Current fake time."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Move time forward."""
        self._now += seconds

    def sleep(self, seconds: float) -> None:
        """Record the sleep and advance time instead of waiting."""
        self.sleeps.append(seconds)
        self._now += seconds

    @property
    def clock(self) -> Callable[[], float]:
        """The ``now`` function, for injection."""
        return self.now
