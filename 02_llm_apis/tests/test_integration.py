"""Optional integration tests: REAL, BILLED API calls.

They never run in a normal ``pytest`` run:

1. ``pyproject.toml`` deselects the ``integration`` marker by default, and
2. each test is skipped unless the provider's API key *and* model name are configured.

Run them deliberately with ``pytest -m integration 02_llm_apis`` after filling in ``.env``. They
send tiny prompts (``max_tokens`` is small) to keep cost negligible.
"""

import pytest
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.base_client import ChatMessage, ConfigurationError, LLMClient
from llm_apis.config import Settings
from llm_apis.openai_client import OpenAIClient
from llm_apis.structured_output import TicketTriage, get_structured

pytestmark = pytest.mark.integration


def real_client(provider: str) -> LLMClient:
    settings = Settings()  # real environment and repo-root .env, deliberately
    try:
        if provider == "openai":
            return OpenAIClient.from_config(settings.openai_config())
        return AnthropicClient.from_config(settings.anthropic_config())
    except ConfigurationError as exc:
        pytest.skip(str(exc))


@pytest.fixture(params=["openai", "anthropic"])
def client(request: pytest.FixtureRequest) -> LLMClient:
    return real_client(request.param)


def test_real_completion_returns_text_and_reported_usage(client):
    response = client.complete(
        [ChatMessage("user", "Reply with the single word: pong")], max_tokens=50
    )
    assert response.text.strip()
    assert response.usage is not None
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0
    assert response.latency_s > 0
    assert response.request_id


def test_real_structured_output_validates(client):
    result = get_structured(
        client, "I was charged twice for my subscription this month.", TicketTriage, max_tokens=300
    )
    assert result.value.category in {"billing", "technical", "account", "other"}
