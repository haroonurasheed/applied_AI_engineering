"""Tests for config.py."""

from pathlib import Path

import pytest
from llm_apis.base_client import ConfigurationError
from llm_apis.config import ENV_FILE, REPO_ROOT, Settings
from pydantic import ValidationError


def test_defaults_without_any_environment():
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.llm_timeout_seconds == 30.0
    assert settings.llm_max_retries == 3
    assert settings.openai_api_key is None
    assert settings.anthropic_model is None


def test_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k-openai")
    monkeypatch.setenv("OPENAI_MODEL", "some-model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")
    settings = Settings(_env_file=None)
    assert settings.openai_model == "some-model"
    assert settings.llm_timeout_seconds == 12.5
    assert settings.llm_max_retries == 5
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "k-openai"


def test_api_keys_are_masked_in_repr_and_dumps(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "super-secret-value")
    settings = Settings(_env_file=None)
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings)
    assert "super-secret-value" not in settings.model_dump_json()


def test_blank_values_are_treated_as_unset(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")
    monkeypatch.setenv("LOG_LEVEL", "")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is None
    assert settings.openai_model is None
    assert settings.log_level == "INFO"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LOG_LEVEL", "LOUD"),
        ("APP_ENV", "staging"),
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_TIMEOUT_SECONDS", "-3"),
        ("LLM_MAX_RETRIES", "99"),
        ("LLM_MAX_RETRIES", "-1"),
        ("OPENAI_INPUT_USD_PER_MILLION", "-1"),
    ],
)
def test_invalid_values_are_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_are_immutable():
    with pytest.raises(ValidationError):
        Settings(_env_file=None).log_level = "DEBUG"  # type: ignore[misc]


def test_dotenv_file_is_loaded_and_environment_wins(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_MODEL=from-file\nANTHROPIC_MODEL=file-claude\n")
    monkeypatch.setenv("OPENAI_MODEL", "from-env")
    settings = Settings(_env_file=env_file)
    assert settings.openai_model == "from-env"
    assert settings.anthropic_model == "file-claude"


def test_env_example_template_is_valid_and_contains_no_secrets():
    """Guards drift: the committed template must load cleanly and stay blank."""
    template = REPO_ROOT / ".env.example"
    settings = Settings(_env_file=template)
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None
    assert settings.openai_model is None
    assert settings.anthropic_model is None
    assert settings.app_env == "development"  # inline `# comment` is stripped
    assert settings.llm_timeout_seconds == 30.0


def test_default_env_file_is_repo_root_dotenv():
    assert ENV_FILE == REPO_ROOT / ".env"
    assert ENV_FILE.name == ".env"


def test_openai_config_requires_key_and_model_and_names_them():
    with pytest.raises(ConfigurationError) as info:
        Settings(_env_file=None).openai_config()
    assert "OPENAI_API_KEY" in str(info.value)
    assert "OPENAI_MODEL" in str(info.value)


def test_missing_only_model_is_reported_specifically(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    with pytest.raises(ConfigurationError) as info:
        Settings(_env_file=None).anthropic_config()
    assert "ANTHROPIC_MODEL" in str(info.value)
    assert "ANTHROPIC_API_KEY" not in str(info.value)


def test_error_message_never_contains_secret_values(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "leaky-secret-123")
    with pytest.raises(ConfigurationError) as info:
        Settings(_env_file=None).openai_config()
    assert "leaky-secret-123" not in str(info.value)


def test_provider_config_when_complete(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "m1")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "9")
    config = Settings(_env_file=None).openai_config()
    assert (config.provider, config.model, config.timeout_seconds) == ("openai", "m1", 9.0)
    assert config.pricing is None
    assert "k" not in repr(config.api_key).replace("SecretStr", "")  # masked


def test_pricing_requires_both_prices(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_MODEL", "m")
    monkeypatch.setenv("ANTHROPIC_INPUT_USD_PER_MILLION", "1.5")
    assert Settings(_env_file=None).anthropic_config().pricing is None
    monkeypatch.setenv("ANTHROPIC_OUTPUT_USD_PER_MILLION", "7.5")
    pricing = Settings(_env_file=None).anthropic_config().pricing
    assert pricing is not None
    assert str(pricing.input_per_million) == "1.5"
    assert str(pricing.output_per_million) == "7.5"
