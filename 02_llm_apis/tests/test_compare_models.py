"""Tests for examples/compare_models.py and the example entry points (all offline)."""

import json
from decimal import Decimal

import httpx2
import pytest
from llm_apis import base_client as bc
from llm_apis.anthropic_client import AnthropicClient
from llm_apis.config import Settings
from llm_apis.examples import _common, anthropic_chat, compare_models, openai_chat
from llm_apis.openai_client import OpenAIClient
from llm_apis.token_usage import Pricing, TokenUsage

TRIAGE = json.dumps(
    {"category": "billing", "priority": "low", "summary": "s", "needs_human": False}
)


USAGE = TokenUsage(10, 5)


def response(provider, text, *, latency=0.1, usage=USAGE):
    return bc.LLMResponse(provider, f"{provider}-model", text, usage, latency, finish_reason="stop")


# --- measurement and summary -----------------------------------------------------------------


def test_run_comparison_sends_identical_prompts_to_every_client(fake_client):
    a = fake_client(["answer", TRIAGE], provider="alpha")
    b = fake_client(["answer", TRIAGE], provider="beta")
    measurements = compare_models.run_comparison([a, b], prompts=["p"], tickets=["t"])
    assert len(measurements) == 4
    assert [r.messages[0].content for r in a.requests] == ["p", "t"]
    assert [r.messages[0].content for r in b.requests] == ["p", "t"]


def test_runs_repeat_the_whole_set(fake_client):
    client = fake_client(["a", TRIAGE, "a", TRIAGE])
    assert len(compare_models.run_comparison([client], runs=2, prompts=["p"], tickets=["t"])) == 4
    with pytest.raises(ValueError):
        compare_models.run_comparison([client], runs=0)


def test_failures_are_recorded_not_raised(fake_client):
    client = fake_client([bc.TransientError("down"), bc.RateLimitError("429")])
    measurements = compare_models.run_comparison([client], prompts=["p"], tickets=["t"])
    assert [m.ok for m in measurements] == [False, False]
    assert [m.error for m in measurements] == ["TransientError", "RateLimitError"]


def test_invalid_structured_output_counts_as_invalid_but_keeps_billed_usage(fake_client):
    client = fake_client(["definitely not json"])
    measurement = compare_models.measure_triage(client, "ticket", 100)
    assert measurement.valid is False
    assert measurement.ok is False
    assert measurement.usage == TokenUsage(10, 5)  # the failed call still cost tokens


def test_summary_statistics_come_from_the_measurements(fake_client):
    ms = [
        compare_models.Measurement("p", "m", "answer", True, 0.1, TokenUsage(10, 5)),
        compare_models.Measurement("p", "m", "answer", True, 0.3, TokenUsage(20, 5)),
        compare_models.Measurement("p", "m", "answer", True, 0.2, None),
        compare_models.Measurement("p", "m", "triage", True, 0.2, TokenUsage(1, 1), valid=True),
        compare_models.Measurement("p", "m", "triage", False, None, None, error="X", valid=False),
    ]
    [summary] = compare_models.summarize(ms)
    assert summary.calls == 5
    assert summary.successes == 4
    assert summary.latency_min_s == 0.1
    assert summary.latency_median_s == 0.2
    assert summary.latency_max_s == 0.3
    assert summary.usage == TokenUsage(31, 11)  # only what was reported
    assert summary.calls_without_usage == 2
    assert (summary.triage_valid, summary.triage_total) == (1, 2)


def test_summary_without_any_success_has_no_latency():
    [summary] = compare_models.summarize(
        [compare_models.Measurement("p", "m", "answer", False, None, None, error="X")]
    )
    assert summary.latency_median_s is None
    assert summary.usage is None


def test_report_makes_no_winner_claims_and_flags_missing_data():
    ms = [
        compare_models.Measurement("alpha", "am", "answer", True, 0.1, TokenUsage(10, 5)),
        compare_models.Measurement("beta", "bm", "answer", True, 0.2, None),
    ]
    report = compare_models.format_report(
        compare_models.summarize(ms), {"alpha": None, "beta": None}
    )
    lowered = report.lower()
    assert "no winner is declared" in lowered
    for claim in ("better", "best", "faster", "superior", "wins"):
        assert claim not in lowered
    assert "not reported" in lowered
    assert "set *_usd_per_million" in lowered  # cost unknown without prices, never guessed
    assert "alpha / am" in report
    assert "beta / bm" in report


def test_report_cost_uses_configured_prices_only():
    ms = [compare_models.Measurement("alpha", "am", "answer", True, 0.1, TokenUsage(1_000, 500))]
    report = compare_models.format_report(
        compare_models.summarize(ms), {"alpha": Pricing(Decimal("3"), Decimal("15"))}
    )
    assert "$0.010500" in report


# --- example entry points --------------------------------------------------------------------


@pytest.fixture
def isolated_settings(monkeypatch):
    """Examples must never read a developer's real .env."""
    monkeypatch.setattr(_common, "Settings", lambda: Settings(_env_file=None))


def configure(monkeypatch, provider):
    monkeypatch.setenv(f"{provider}_API_KEY", "test-key-not-real")
    monkeypatch.setenv(f"{provider}_MODEL", "cfg-model")


def patch_http(monkeypatch, cls, handler):
    original = cls.from_config.__func__

    def from_config(klass, config, *, http_client=None):
        return original(
            klass, config, http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
        )

    monkeypatch.setattr(cls, "from_config", classmethod(from_config))


@pytest.mark.parametrize("module", [openai_chat, anthropic_chat, compare_models])
def test_examples_exit_cleanly_without_credentials(module, isolated_settings, capsys):
    with pytest.raises(SystemExit) as info:
        module.main([])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_example_reports_invalid_configuration_without_leaking_values(monkeypatch, capsys):
    monkeypatch.setenv("LOG_LEVEL", "LOUD")
    monkeypatch.setattr(_common, "Settings", lambda: Settings(_env_file=None))
    with pytest.raises(SystemExit):
        _common.load_settings()
    err = capsys.readouterr().err
    assert "log_level" in err
    assert "LOUD" not in err


def test_openai_chat_end_to_end_with_mocked_http(
    monkeypatch, isolated_settings, openai_body, capsys
):
    configure(monkeypatch, "OPENAI")
    monkeypatch.setenv("OPENAI_INPUT_USD_PER_MILLION", "3")
    monkeypatch.setenv("OPENAI_OUTPUT_USD_PER_MILLION", "15")
    patch_http(
        monkeypatch,
        OpenAIClient,
        lambda r: httpx2.Response(
            200, json=openai_body("pong", prompt_tokens=1000, completion_tokens=500)
        ),
    )
    assert openai_chat.main(["ping"]) == 0
    out = capsys.readouterr().out
    assert "pong" in out
    assert "1000 in, 500 out" in out
    assert "$0.010500" in out


def test_anthropic_chat_structured_end_to_end_with_mocked_http(
    monkeypatch, isolated_settings, anthropic_body, capsys
):
    configure(monkeypatch, "ANTHROPIC")
    patch_http(
        monkeypatch, AnthropicClient, lambda r: httpx2.Response(200, json=anthropic_body(TRIAGE))
    )
    assert anthropic_chat.main(["--structured", "I was charged twice"]) == 0
    out = capsys.readouterr().out
    assert '"category": "billing"' in out
    assert "attempts: 1" in out


def test_chat_example_reports_provider_errors_cleanly(monkeypatch, isolated_settings, capsys):
    configure(monkeypatch, "OPENAI")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    patch_http(
        monkeypatch,
        OpenAIClient,
        lambda r: httpx2.Response(401, json={"error": {"message": "bad key"}}),
    )
    with pytest.raises(SystemExit) as info:
        openai_chat.main(["ping"])
    assert info.value.code == 2
    assert "AuthenticationError" in capsys.readouterr().err


def test_structured_example_fails_cleanly_on_invalid_model_output(
    monkeypatch, isolated_settings, openai_body, capsys
):
    configure(monkeypatch, "OPENAI")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    patch_http(
        monkeypatch, OpenAIClient, lambda r: httpx2.Response(200, json=openai_body("not json"))
    )
    with pytest.raises(SystemExit) as info:
        openai_chat.main(["--structured", "ticket text"])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "no valid structured output" in err
    assert "problems=" in err


def test_compare_main_with_both_providers_mocked(
    monkeypatch, isolated_settings, openai_body, anthropic_body, capsys
):
    configure(monkeypatch, "OPENAI")
    configure(monkeypatch, "ANTHROPIC")

    def openai_handler(request):
        content = json.loads(request.content)["messages"][-1]["content"]
        text = (
            TRIAGE
            if "charged" in content or "crashes" in content or "email address" in content
            else "an answer"
        )
        return httpx2.Response(200, json=openai_body(text))

    patch_http(monkeypatch, OpenAIClient, openai_handler)
    patch_http(
        monkeypatch,
        AnthropicClient,
        lambda r: httpx2.Response(200, json=anthropic_body("not json")),
    )
    assert compare_models.main(["--show-text"]) == 0
    out = capsys.readouterr().out
    assert "openai / returned-model" in out
    assert "anthropic / returned-model" in out
    assert "triage JSON valid: 3/3" in out  # openai
    assert "triage JSON valid: 0/3" in out  # anthropic (scripted invalid)
    assert "no winner is declared" in out.lower()


def test_compare_main_with_a_single_provider_says_so(
    monkeypatch, isolated_settings, openai_body, capsys
):
    configure(monkeypatch, "OPENAI")
    patch_http(monkeypatch, OpenAIClient, lambda r: httpx2.Response(200, json=openai_body(TRIAGE)))
    assert compare_models.main([]) == 0
    out = capsys.readouterr().out
    assert "only one provider configured" in out
    assert "skipping anthropic" in out
