"""Tests for 08_pydantic_models.py."""

import json

import pytest
from pydantic import ValidationError


@pytest.fixture
def pm(load_example):
    return load_example("08_pydantic_models.py")


def valid_request(pm, **overrides):
    data = {"model": "example-model", "messages": [{"role": "user", "content": "hi"}]}
    return pm.ChatRequest(**(data | overrides))


def test_chat_request_defaults_and_whitespace_stripping(pm):
    request = valid_request(pm, messages=[{"role": "user", "content": "  hi  "}])
    assert request.messages[0].content == "hi"
    assert request.temperature == 0.7
    assert request.stop == []


def test_chat_request_coerces_numeric_strings_in_lax_mode(pm):
    assert valid_request(pm, temperature="0.2").temperature == 0.2


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": ""},
        {"messages": []},
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"max_tokens": 0},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"stop": [" "]},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [{"role": "user", "content": ""}]},
    ],
)
def test_chat_request_rejects_invalid_values(pm, overrides):
    with pytest.raises(ValidationError):
        valid_request(pm, **overrides)


def test_chat_request_requires_a_user_message(pm):
    with pytest.raises(ValidationError, match="role 'user'"):
        valid_request(pm, messages=[{"role": "system", "content": "only system"}])


def test_validation_error_reports_every_problem(pm):
    with pytest.raises(ValidationError) as info:
        pm.ChatRequest(model="", messages=[], temperature=5)
    locations = {error["loc"][0] for error in info.value.errors()}
    assert {"model", "messages", "temperature"} <= locations


def test_messages_are_frozen(pm):
    message = pm.ChatMessage(role="user", content="hi")
    with pytest.raises(ValidationError):
        message.content = "changed"


def test_serialization_round_trip(pm):
    request = valid_request(pm, stop=["END"])
    restored = pm.ChatRequest.model_validate_json(request.model_dump_json())
    assert restored == request
    assert json.loads(request.model_dump_json())["messages"][0]["role"] == "user"


def test_parse_tool_call_valid_and_invalid(pm):
    call = pm.parse_tool_call('{"name": "get_weather", "arguments": {"city": "Lahore"}}')
    assert call.name == "get_weather"
    assert call.arguments == {"city": "Lahore"}
    for raw in ('{"name": "rm -rf /"}', '{"name": "ok", "arguments": []}', "not json"):
        with pytest.raises(ValidationError):
            pm.parse_tool_call(raw)


def test_token_usage_computed_field_is_serialized(pm):
    usage = pm.TokenUsage(prompt_tokens=10, completion_tokens=5)
    assert usage.total_tokens == 15
    assert usage.model_dump()["total_tokens"] == 15
    with pytest.raises(ValidationError):
        pm.TokenUsage(prompt_tokens=-1, completion_tokens=0)


def test_tool_definition_contains_json_schema(pm):
    definition = pm.tool_definition("get_weather", "Get weather.", pm.WeatherArgs)
    schema = definition["parameters"]
    assert definition["name"] == "get_weather"
    assert schema["required"] == ["city"]
    assert schema["properties"]["unit"]["enum"] == ["celsius", "fahrenheit"]


def test_app_config_masks_secrets(pm):
    secret = "not-a-real-key"  # noqa: S105
    config = pm.AppConfig.from_env({"OPENAI_API_KEY": secret})
    assert secret not in repr(config)
    assert secret not in config.model_dump_json()
    assert config.openai_api_key.get_secret_value() == secret


def test_app_config_treats_blank_values_as_unset_and_uses_defaults(pm):
    config = pm.AppConfig.from_env({"OPENAI_API_KEY": "", "OPENAI_MODEL": "  ", "LOG_LEVEL": ""})
    assert config.openai_api_key is None
    assert config.openai_model is None
    assert config.log_level == "INFO"
    assert config.llm_max_retries == 3


def test_app_config_parses_and_validates_env_strings(pm):
    config = pm.AppConfig.from_env({"LLM_TIMEOUT_SECONDS": "12.5", "LLM_MAX_RETRIES": "5"})
    assert (config.llm_timeout_seconds, config.llm_max_retries) == (12.5, 5)
    for env in ({"LOG_LEVEL": "LOUD"}, {"LLM_TIMEOUT_SECONDS": "0"}, {"LLM_MAX_RETRIES": "99"}):
        with pytest.raises(ValidationError):
            pm.AppConfig.from_env(env)
