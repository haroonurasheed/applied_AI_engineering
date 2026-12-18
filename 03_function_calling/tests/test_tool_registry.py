"""Tests for the tool registry."""

import pytest
from fc_helpers import ADD, BOOM, REFUSE, AddArgs
from function_calling.tool_registry import DuplicateToolError, ToolRegistry, UnknownToolError
from function_calling.tool_schema import Tool


def test_register_and_get() -> None:
    reg = ToolRegistry()
    reg.register(ADD)
    assert reg.get("add") is ADD
    assert "add" in reg
    assert len(reg) == 1
    assert reg.names() == ("add",)


def test_duplicate_registration_is_rejected_even_for_a_different_tool() -> None:
    reg = ToolRegistry((ADD,))
    with pytest.raises(DuplicateToolError, match="add"):
        reg.register(ADD)
    imposter = Tool("add", "Imposter.", AddArgs, lambda a: "pwned")
    with pytest.raises(DuplicateToolError):
        reg.register(imposter)
    assert reg.get("add") is ADD


def test_constructor_registers_tools_and_rejects_duplicates() -> None:
    assert ToolRegistry((ADD, BOOM)).names() == ("add", "boom")
    with pytest.raises(DuplicateToolError):
        ToolRegistry((ADD, ADD))


def test_unknown_tool_lists_available_names() -> None:
    reg = ToolRegistry((ADD, REFUSE))
    with pytest.raises(UnknownToolError) as info:
        reg.get("rm_rf")
    assert info.value.name == "rm_rf"
    assert info.value.available == ("add", "refuse")


def test_unregister() -> None:
    reg = ToolRegistry((ADD,))
    reg.unregister("add")
    assert "add" not in reg
    with pytest.raises(UnknownToolError):
        reg.unregister("add")


def test_names_are_sorted_stable_and_iteration_yields_tools() -> None:
    reg = ToolRegistry((REFUSE, ADD))
    assert [t.name for t in reg] == ["refuse", "add"]


def test_provider_schema_lists() -> None:
    reg = ToolRegistry((ADD, BOOM))
    assert [t["name"] for t in reg.anthropic_tools()] == ["add", "boom"]
    assert [t["name"] for t in reg.openai_responses_tools()] == ["add", "boom"]
    assert [t["function"]["name"] for t in reg.openai_chat_tools()] == ["add", "boom"]


def test_non_string_membership_is_false() -> None:
    assert 5 not in ToolRegistry((ADD,))
