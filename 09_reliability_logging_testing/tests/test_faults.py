"""Tests for faults.py (the testing toolkit tests itself)."""

import pytest
from llm_apis.base_client import ChatMessage, LLMClient, LLMRequest, LLMResponse, TransientError
from reliability.faults import FaultyClient, ManualClock, Script


class Inner(LLMClient):
    def __init__(self) -> None:
        super().__init__("inner", "inner-model")
        self.sent = 0

    def _send(self, request: LLMRequest) -> LLMResponse:
        self.sent += 1
        return LLMResponse("inner", "inner-model", "real answer", None, 0.0, "stop")


def test_script_returns_raises_and_repeats_the_last_outcome() -> None:
    script = Script("a", TransientError("b"), "c")
    assert script() == "a"
    with pytest.raises(TransientError):
        script()
    assert script() == "c"
    assert script() == "c"
    assert script.calls == 4


def test_strict_script_detects_extra_calls() -> None:
    script = Script("only", strict=True)
    script()
    with pytest.raises(IndexError, match="exhausted"):
        script()


def test_empty_script_is_rejected() -> None:
    with pytest.raises(ValueError):
        Script()


def test_faulty_client_delegates_raises_and_fabricates() -> None:
    inner = Inner()
    client = FaultyClient(inner, Script(None, TransientError("down"), "{not json"))
    messages = [ChatMessage("user", "hi")]
    assert client.complete(messages).text == "real answer"
    with pytest.raises(TransientError):
        client.complete(messages)
    assert client.complete(messages).text == "{not json"
    assert inner.sent == 1
    assert (client.provider, client.model) == ("inner", "inner-model")


def test_manual_clock() -> None:
    clock = ManualClock(10.0)
    assert clock.clock() == 10.0
    clock.sleep(2.5)
    clock.advance(0.5)
    assert clock.now() == 13.0
    assert clock.sleeps == [2.5]
