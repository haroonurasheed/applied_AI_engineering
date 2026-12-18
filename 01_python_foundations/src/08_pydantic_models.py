r"""Pydantic models: validating everything that crosses a boundary.

What it does:
    Declares typed models with field constraints, custom validators, computed fields,
    secret handling, JSON (de)serialization and JSON Schema generation (Pydantic v2).

Why it matters in AI engineering:
    Model output is untrusted text. Validating it into typed objects is how you safely
    handle tool-call arguments, structured outputs and API payloads. FastAPI (module 08)
    uses Pydantic for requests and responses, and ``model_json_schema()`` produces the
    JSON Schema used to describe tools to an LLM (module 03).

Practical example:
    ``ChatRequest`` (validated request), ``ToolCall`` (parsing model JSON),
    ``tool_definition`` (schema for function calling) and ``AppConfig`` (validated settings
    with a masked ``SecretStr`` API key).

PHP comparison:
    * ``BaseModel`` ~ a DTO with Symfony Validator constraints, or a Laravel FormRequest,
      but validation, coercion and serialization are in one declaration.
    * ``model_dump()`` ~ ``toArray()``; ``model_dump_json()`` ~ ``json_encode``;
      ``model_validate_json()`` ~ hydrating a DTO via the Symfony Serializer.
    * ``Field(ge=0, max_length=4)`` ~ ``Assert\Range`` / ``Assert\Count``.
    * ``frozen=True`` ~ ``readonly`` properties.
    * Pydantic **coerces** in lax mode (``"5"`` becomes ``5``); use ``strict=True`` to forbid.

Interview explanation:
    "I never trust LLM output: I parse it into Pydantic models and handle ``ValidationError``
    by retrying or asking the model to correct itself. I also generate tool schemas from the
    same models, so the contract has a single source of truth."

Run:
    python 01_python_foundations/src/08_pydantic_models.py
"""

from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)

Role = Literal["system", "user", "assistant", "tool"]


class ChatMessage(BaseModel):
    """One chat message (immutable; surrounding whitespace is stripped)."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    role: Role
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """A validated chat request, independent of any provider."""

    model: str = Field(min_length=1, description="Model name, supplied from configuration")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0, le=200_000)
    stop: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("stop")
    @classmethod
    def _no_blank_stops(cls, value: list[str]) -> list[str]:
        """Reject empty stop sequences, which providers treat as errors."""
        if any(not item.strip() for item in value):
            raise ValueError("stop sequences must not be blank")
        return value

    @model_validator(mode="after")
    def _needs_user_message(self) -> Self:
        """Require at least one user message (a cross-field rule)."""
        if not any(m.role == "user" for m in self.messages):
            raise ValueError("at least one message must have role 'user'")
        return self


class ToolCall(BaseModel):
    """A tool invocation requested by the model."""

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    arguments: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    """Token accounting returned by a provider."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        """Prompt plus completion tokens (included when serializing)."""
        return self.prompt_tokens + self.completion_tokens


class WeatherArgs(BaseModel):
    """Example tool arguments, used to show schema generation."""

    city: str = Field(min_length=1, description="City name, e.g. 'Lahore'")
    unit: Literal["celsius", "fahrenheit"] = "celsius"


def tool_definition(name: str, description: str, args_model: type[BaseModel]) -> dict[str, Any]:
    """Build a generic function-calling tool definition from a Pydantic model.

    Providers wrap this shape slightly differently (module 03); the JSON Schema is the core.

    Args:
        name: Tool name shown to the model.
        description: What the tool does and when to use it.
        args_model: Model describing the arguments.

    Returns:
        A dict with ``name``, ``description`` and ``parameters`` (JSON Schema).
    """
    return {"name": name, "description": description, "parameters": args_model.model_json_schema()}


def parse_tool_call(raw_json: str) -> ToolCall:
    """Validate model-produced JSON into a :class:`ToolCall`.

    Raises:
        ValidationError: If the JSON is malformed or violates the constraints.
    """
    return ToolCall.model_validate_json(raw_json)


class AppConfig(BaseModel):
    """Validated application settings built from environment variables."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_model: str | None = None
    anthropic_model: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Self:
        """Build settings from an environment-like mapping.

        Blank values (as in ``.env.example``) are treated as unset. Passing the mapping in,
        instead of reading ``os.environ``, keeps this trivially testable.

        Args:
            env: Environment variables, e.g. ``os.environ``.

        Returns:
            A validated, immutable configuration.

        Raises:
            ValidationError: If a value is present but invalid.
        """
        values = {
            field: env[key]
            for field, key in {
                "openai_api_key": "OPENAI_API_KEY",
                "anthropic_api_key": "ANTHROPIC_API_KEY",
                "openai_model": "OPENAI_MODEL",
                "anthropic_model": "ANTHROPIC_MODEL",
                "log_level": "LOG_LEVEL",
                "llm_timeout_seconds": "LLM_TIMEOUT_SECONDS",
                "llm_max_retries": "LLM_MAX_RETRIES",
            }.items()
            if env.get(key, "").strip()
        }
        return cls.model_validate(values)


def main() -> None:
    """Run a short demo."""
    request = ChatRequest(
        model="example-model",
        messages=[{"role": "user", "content": "  Hello  "}],  # type: ignore[list-item]
        temperature="0.2",  # type: ignore[arg-type]  # lax mode coerces the string to 0.2
    )
    print(request.model_dump())
    print(request.model_dump_json())

    try:
        ChatRequest(model="", messages=[], temperature=5, max_tokens=0)
    except ValidationError as exc:
        for error in exc.errors():
            print("invalid:", ".".join(str(p) for p in error["loc"]), "->", error["msg"])

    print(parse_tool_call('{"name": "get_weather", "arguments": {"city": "Lahore"}}'))
    try:
        parse_tool_call('{"name": "rm -rf /", "arguments": {}}')
    except ValidationError as exc:
        print("rejected tool name:", exc.errors()[0]["type"])

    print(TokenUsage(prompt_tokens=120, completion_tokens=30).model_dump())
    print(tool_definition("get_weather", "Get current weather.", WeatherArgs))

    config = AppConfig.from_env({"OPENAI_API_KEY": "demo-not-a-real-key", "LOG_LEVEL": "DEBUG"})
    print(config.openai_api_key, config.log_level)  # SecretStr prints as **********


if __name__ == "__main__":
    main()
