"""Helpers shared by the runnable examples (credential loading, logging, printing)."""

import logging
import sys
from typing import NoReturn

from pydantic import ValidationError

from ..base_client import ConfigurationError, LLMClient, LLMResponse
from ..config import ProviderConfig, Settings
from ..retry_handler import RetryingClient, RetryPolicy
from ..token_usage import Pricing, estimate_cost


def fail(message: str) -> NoReturn:
    """Print a clean error (no traceback, no secrets) and exit with status 2."""
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def load_settings() -> Settings:
    """Load settings, exiting with a readable message if a value is invalid."""
    try:
        settings = Settings()
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors(include_input=False))
        fail(f"invalid configuration for: {fields} (see .env.example)")
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    return settings


def require(settings: Settings, provider: str) -> ProviderConfig:
    """Return the provider config or exit with the configuration error message."""
    getter = settings.openai_config if provider == "openai" else settings.anthropic_config
    try:
        return getter()
    except ConfigurationError as exc:
        fail(str(exc))


def with_retries(client: LLMClient, settings: Settings) -> LLMClient:
    """Wrap ``client`` with the retry policy derived from settings."""
    return RetryingClient(client, RetryPolicy(max_retries=settings.llm_max_retries))


def print_response(response: LLMResponse, pricing: Pricing | None = None) -> None:
    """Print a response with its *reported* usage; unknown values stay unknown."""
    print(f"\n--- {response.provider} / {response.model} ---")
    print(response.text)
    print("\n[metadata]")
    print(f"latency:       {response.latency_s * 1000:.0f} ms")
    print(
        f"finish_reason: {response.finish_reason}" + (" (TRUNCATED)" if response.truncated else "")
    )
    print(f"request_id:    {response.request_id}")
    usage = response.usage
    if usage is None:
        print("tokens:        not reported by the provider")
        return
    print(
        f"tokens:        {usage.input_tokens} in, {usage.output_tokens} out "
        f"({usage.total_tokens} total)"
    )
    if pricing is not None:
        cost = estimate_cost(usage, pricing)
        print(f"est. cost:     ${cost:.6f} (from configured prices)")
