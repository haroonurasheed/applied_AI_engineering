"""Shared test helpers (imported as ``ctx_helpers``)."""

from llm_apis.base_client import LLMClient, LLMError, LLMRequest, LLMResponse
from llm_apis.token_usage import TokenUsage


class FakeSummarizer(LLMClient):
    """Returns canned texts (or raises) and records requests."""

    def __init__(self, *outcomes: str | Exception, usage: TokenUsage | None = None) -> None:
        super().__init__("fake", "fake-model")
        self._outcomes = list(outcomes)
        self._usage = usage
        self.requests: list[LLMRequest] = []

    def _send(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResponse("fake", "fake-model", outcome, self._usage, 0.0, "stop")


class BoomError(LLMError):
    """A provider failure for tests."""
