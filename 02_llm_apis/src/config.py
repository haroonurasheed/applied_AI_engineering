"""Configuration: credentials and model names come from the environment, never from code.

What it is:
    A typed :class:`Settings` object (``pydantic-settings``) that reads environment variables
    and, if present, the repository-root ``.env`` file.

How it works:
    Real environment variables override ``.env``. Blank values (as in ``.env.example``) count
    as unset (``env_ignore_empty``). API keys are ``SecretStr`` so ``repr``/logging show
    ``**********``. :meth:`Settings.openai_config` / :meth:`Settings.anthropic_config` check
    that a provider is *fully* configured and raise :class:`ConfigurationError` naming the
    missing variables (never their values).

Why it matters:
    Hardcoded keys leak through Git; hardcoded model names break when models are retired or
    renamed. Validating at start-up turns a confusing 401/404 deep in a request into a clear
    message. Whether a model name is *valid* can only be known by the provider, so this module
    checks presence, not validity (a bad name surfaces as :class:`InvalidRequestError`).

Practical implementation:
    ``Settings()`` is created by the caller and passed down explicitly (no global singleton).
    Tests construct ``Settings(_env_file=None)`` so a developer's real ``.env`` can never leak
    into a test run.

Production problems:
    * ``.env`` committed by accident: it is git-ignored; ``.env.example`` holds blanks only.
    * Secrets in logs/tracebacks: use ``SecretStr`` and only call ``get_secret_value()`` at the
      moment of constructing the SDK client.
    * Config drift between environments: validate all settings at start-up, fail fast.
    * Pricing is configuration too: it changes, so it is optional and env-driven.

Interview explanation:
    "Twelve-factor config: everything environment-specific lives in env vars, typed and
    validated once at start-up, with secrets masked. The code refuses to start a provider that
    is half-configured and never assumes a model name is valid."
"""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .base_client import ConfigurationError
from .token_usage import Pricing

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    """Everything needed to build one provider client.

    Attributes:
        provider: ``"openai"`` or ``"anthropic"``.
        api_key: Secret credential (masked in ``repr``).
        model: Model name from configuration.
        timeout_seconds: Per-request timeout.
        pricing: Optional prices for cost estimates.
    """

    provider: str
    api_key: SecretStr
    model: str
    timeout_seconds: float
    pricing: Pricing | None = None


class Settings(BaseSettings):
    """Application settings loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    llm_max_retries: int = Field(default=3, ge=0, le=10)

    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    openai_input_usd_per_million: Decimal | None = Field(default=None, ge=0)
    openai_output_usd_per_million: Decimal | None = Field(default=None, ge=0)

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    anthropic_input_usd_per_million: Decimal | None = Field(default=None, ge=0)
    anthropic_output_usd_per_million: Decimal | None = Field(default=None, ge=0)

    def openai_config(self) -> ProviderConfig:
        """Return validated OpenAI settings.

        Raises:
            ConfigurationError: If ``OPENAI_API_KEY`` or ``OPENAI_MODEL`` is missing.
        """
        return self._provider_config(
            "openai",
            ("OPENAI_API_KEY", self.openai_api_key),
            ("OPENAI_MODEL", self.openai_model),
            self.openai_input_usd_per_million,
            self.openai_output_usd_per_million,
        )

    def anthropic_config(self) -> ProviderConfig:
        """Return validated Anthropic settings.

        Raises:
            ConfigurationError: If ``ANTHROPIC_API_KEY`` or ``ANTHROPIC_MODEL`` is missing.
        """
        return self._provider_config(
            "anthropic",
            ("ANTHROPIC_API_KEY", self.anthropic_api_key),
            ("ANTHROPIC_MODEL", self.anthropic_model),
            self.anthropic_input_usd_per_million,
            self.anthropic_output_usd_per_million,
        )

    def _provider_config(
        self,
        provider: str,
        key: tuple[str, SecretStr | None],
        model: tuple[str, str | None],
        input_price: Decimal | None,
        output_price: Decimal | None,
    ) -> ProviderConfig:
        missing = [name for name, value in (key, model) if value is None]
        if missing:
            raise ConfigurationError(
                f"{provider} is not configured; set {' and '.join(missing)} (see .env.example)"
            )
        api_key, model_name = key[1], model[1]
        assert api_key is not None
        assert model_name is not None
        pricing = (
            Pricing(input_price, output_price)
            if input_price is not None and output_price is not None
            else None
        )
        return ProviderConfig(provider, api_key, model_name, self.llm_timeout_seconds, pricing)
