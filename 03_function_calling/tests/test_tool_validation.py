"""Tests for argument parsing and validation (untrusted model output)."""

import pytest
from fc_helpers import ADD
from function_calling.tool_validation import (
    MAX_ARGUMENT_CHARS,
    ToolArgumentError,
    parse_arguments,
    validate_arguments,
)


def test_parse_json_string() -> None:
    assert parse_arguments('{"a": 1}') == {"a": 1}


def test_parse_mapping_passthrough() -> None:
    assert parse_arguments({"a": 1}) == {"a": 1}


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_empty_arguments_mean_empty_object(raw: str | None) -> None:
    assert parse_arguments(raw) == {}


@pytest.mark.parametrize("raw", ["{not json", '{"a": 1', "```json\n{}\n```", "None"])
def test_malformed_json(raw: str) -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments(raw)
    assert info.value.kind == "invalid_json"


@pytest.mark.parametrize("raw", ["[1, 2]", '"text"', "42", "null"])
def test_non_object_json(raw: str) -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments(raw)
    assert info.value.kind == "not_an_object"


def test_too_large() -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments('{"a": "' + "x" * MAX_ARGUMENT_CHARS + '"}')
    assert info.value.kind == "too_large"


def test_custom_limit() -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments('{"a": 1}', max_chars=3)
    assert info.value.kind == "too_large"


def test_deeply_nested_json_is_rejected_not_crashed() -> None:
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments("[" * 5000 + "]" * 5000, max_chars=100_000)
    assert info.value.kind in {"invalid_json", "not_an_object"}


def test_validate_ok_and_defaults() -> None:
    args = validate_arguments(ADD, {"a": 2})
    assert (args.a, args.b) == (2, 0)


def test_validate_missing_required_field() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_arguments(ADD, {})
    assert info.value.kind == "validation"
    assert any(p.startswith("a:") for p in info.value.problems)


def test_validate_wrong_type_and_range() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_arguments(ADD, {"a": "many", "b": -1})
    assert len(info.value.problems) == 2


def test_validate_rejects_unknown_fields() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_arguments(ADD, {"a": 1, "admin": True})
    assert any("admin" in p for p in info.value.problems)


def test_problems_never_echo_input_values() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_arguments(ADD, {"a": "SECRET-VALUE-123"})
    assert "SECRET-VALUE-123" not in str(info.value)
    assert all("SECRET-VALUE-123" not in p for p in info.value.problems)


def test_circular_mapping_is_rejected_not_raised() -> None:
    circular: dict[str, object] = {}
    circular["self"] = circular
    with pytest.raises(ToolArgumentError) as info:
        parse_arguments(circular)
    assert info.value.kind == "invalid_json"
