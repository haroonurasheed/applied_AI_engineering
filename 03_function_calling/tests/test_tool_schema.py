"""Tests for tool definitions and their provider-specific schemas."""

import pytest
from fc_helpers import ADD, AddArgs
from function_calling.tool_schema import Tool, ToolInput, tool
from pydantic import ValidationError


def test_json_schema_has_properties_and_no_title() -> None:
    schema = ADD.json_schema()
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"a", "b"}
    assert schema["required"] == ["a"]
    assert schema["additionalProperties"] is False
    assert "title" not in schema


def test_anthropic_shape() -> None:
    assert ADD.to_anthropic() == {
        "name": "add",
        "description": "Add two integers.",
        "input_schema": ADD.json_schema(),
    }


def test_openai_responses_shape_is_flat_and_non_strict() -> None:
    spec = ADD.to_openai_responses()
    assert spec["type"] == "function"
    assert spec["name"] == "add"
    assert spec["parameters"] == ADD.json_schema()
    assert spec["strict"] is False
    assert "function" not in spec


def test_openai_chat_shape_is_nested() -> None:
    spec = ADD.to_openai_chat()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "add"
    assert spec["function"]["parameters"] == ADD.json_schema()


@pytest.mark.parametrize("name", ["", "1abc", "has space", "a" * 65, "semi;colon"])
def test_invalid_names_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        Tool(name, "desc", AddArgs, lambda a: None)


@pytest.mark.parametrize("description", ["", "   ", "x" * 1025])
def test_invalid_descriptions_rejected(description: str) -> None:
    with pytest.raises(ValueError, match="description"):
        Tool("ok", description, AddArgs, lambda a: None)


def test_input_model_must_subclass_tool_input() -> None:
    from pydantic import BaseModel

    class Plain(BaseModel):
        x: int

    with pytest.raises(TypeError):
        Tool("ok", "desc", Plain, lambda a: None)  # type: ignore[type-var]


def test_tool_input_forbids_extra_fields_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        AddArgs.model_validate({"a": 1, "extra": 2})
    args = AddArgs(a=1)
    with pytest.raises(ValidationError):
        args.a = 2  # type: ignore[misc]


def test_decorator_builds_a_tool() -> None:
    class Args(ToolInput):
        x: int

    @tool("double", "Double a number.", Args)
    def double(args: Args) -> int:
        return args.x * 2

    assert isinstance(double, Tool)
    assert double.name == "double"
    assert double.handler(Args(x=4)) == 8
