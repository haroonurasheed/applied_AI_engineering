"""Tests for 03_classes_and_oop.py."""

import dataclasses

import pytest


@pytest.fixture
def oop(load_example):
    return load_example("03_classes_and_oop.py")


def test_message_is_immutable_and_validates_role(oop):
    message = oop.Message("user", "hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        message.content = "changed"
    with pytest.raises(ValueError, match="Invalid role"):
        oop.Message("robot", "hi")


def test_message_equality_is_by_value(oop):
    assert oop.Message("user", "a") == oop.Message("user", "a")


def test_abstract_provider_cannot_be_instantiated(oop):
    with pytest.raises(TypeError):
        oop.LLMProvider("x")


def test_echo_provider_inheritance_and_call_count(oop):
    provider = oop.EchoProvider()
    assert isinstance(provider, oop.LLMProvider)
    assert provider.complete([oop.Message("user", "hello")]) == "echo: hello"
    assert provider.call_count == 1


def test_complete_rejects_empty_messages_and_does_not_count(oop):
    provider = oop.EchoProvider()
    with pytest.raises(ValueError):
        provider.complete([])
    assert provider.call_count == 0


def test_call_count_is_read_only(oop):
    provider = oop.EchoProvider()
    with pytest.raises(AttributeError):
        provider.call_count = 5


def test_repr_never_exposes_api_key(oop):
    class Dummy(oop.LLMProvider):
        def _generate(self, messages):
            return "x"

    secret = "super-secret-value"  # noqa: S105
    provider = Dummy("dummy", api_key=secret)
    assert provider.has_credentials
    assert secret not in repr(provider)
    assert "api_key=set" in repr(provider)


def test_scripted_provider_replays_then_fails(oop):
    provider = oop.ScriptedProvider(["one", "two"])
    messages = [oop.Message("user", "q")]
    assert [provider.complete(messages), provider.complete(messages)] == ["one", "two"]
    with pytest.raises(RuntimeError, match="no replies left"):
        provider.complete(messages)


def test_conversation_protocols_and_defensive_copy(oop):
    conversation = oop.Conversation("Be brief")
    conversation.add("user", "hi")
    assert len(conversation) == 2
    assert [m.role for m in conversation] == ["system", "user"]
    snapshot = conversation.messages
    conversation.add("assistant", "hello")
    assert len(snapshot) == 2  # snapshot unaffected by later changes
    assert isinstance(snapshot, tuple)


def test_conversation_alternative_constructor_and_static_helper(oop):
    conversation = oop.Conversation.from_pairs([("user", "a"), ("assistant", "b")])
    assert len(conversation) == 2
    assert oop.Conversation.is_valid_role("tool")
    assert not oop.Conversation.is_valid_role("admin")


def test_conversation_rejects_invalid_role(oop):
    with pytest.raises(ValueError):
        oop.Conversation().add("hacker", "x")


def test_estimated_tokens(oop):
    conversation = oop.Conversation()
    conversation.add("user", "abcdefgh")  # 8 chars -> 2 tokens
    assert conversation.estimated_tokens == 2


def test_agent_works_with_any_object_satisfying_the_protocol(oop):
    class Duck:
        def complete(self, messages):
            return f"{len(messages)} messages seen"

    agent = oop.SimpleAgent(Duck(), "system")
    assert agent.ask("q1") == "2 messages seen"
    assert agent.ask("q2") == "4 messages seen"  # history grows with the assistant reply


def test_agent_records_conversation_with_scripted_provider(oop):
    agent = oop.SimpleAgent(oop.ScriptedProvider(["a1"]), "sys")
    agent.ask("q")
    assert [m.role for m in agent.conversation] == ["system", "user", "assistant"]
