"""Tests for the offline demo and its clean failure when live providers are not configured."""

import pytest
from llm_apis.base_client import ProviderError
from llm_apis.token_usage import TokenUsage
from rag_helpers import FakeLLM, make_retriever, reply
from rag_pipeline.examples import rag_demo
from rag_pipeline.generation import RagAnswerer


def test_offline_demo_runs_and_cites(capsys: pytest.CaptureFixture[str]) -> None:
    assert rag_demo.main([]) == 0
    out = capsys.readouterr().out
    assert "ingested 6 documents" in out
    assert "hit rate 1.00" in out
    assert "returns.md" in out
    assert "[no_context]" in out


def test_demo_custom_question(capsys: pytest.CaptureFixture[str]) -> None:
    assert rag_demo.main(["How long is the warranty on electronics?"]) == 0
    assert "warranty.md" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["--embedder", "openai"], "OPENAI_EMBEDDING_MODEL"),
        (["--provider", "openai"], "OPENAI_API_KEY"),
        (["--provider", "anthropic"], "ANTHROPIC_API_KEY"),
    ],
)
def test_live_modes_exit_cleanly_when_unconfigured(
    argv: list[str], needle: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        rag_demo.main(argv)
    assert exc.value.code == 2
    assert needle in capsys.readouterr().err


def test_embedder_needs_api_key_after_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "embed-model")
    with pytest.raises(SystemExit):
        rag_demo.main(["--embedder", "openai"])
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_live_builders_construct_real_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_MODEL", "chat-model")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "embed-model")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-model")
    settings = rag_demo.load_settings()
    assert rag_demo.build_embedder("openai", settings).name == "openai-embed-model-default"
    assert rag_demo.build_llm("openai", settings).provider == "openai"
    assert rag_demo.build_llm("anthropic", settings).provider == "anthropic"
    assert rag_demo.build_llm(None, settings).provider == "offline"


def test_show_prints_usage_when_reported(capsys: pytest.CaptureFixture[str]) -> None:
    retriever, _, _ = make_retriever()
    llm = FakeLLM(reply("Within 30 days.", [1]), usage=TokenUsage(10, 2))
    rag_demo.show(RagAnswerer(retriever, llm).answer("How many days to return items?"))
    out = capsys.readouterr().out
    assert "Within 30 days." in out
    assert "tokens: 10 in, 2 out" in out


def test_demo_reports_provider_failures_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(self: object, question: str, **kwargs: object) -> None:
        raise ProviderError("provider is down")

    monkeypatch.setattr(RagAnswerer, "answer", boom)
    with pytest.raises(SystemExit) as exc:
        rag_demo.main(["anything"])
    assert exc.value.code == 2
    assert "provider is down" in capsys.readouterr().err
