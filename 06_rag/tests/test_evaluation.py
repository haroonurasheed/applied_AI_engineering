"""Tests for evaluation.py, including the known-answer fixtures shipped with the sample corpus."""

import json
from pathlib import Path

import pytest
from rag_helpers import DATA_DIR, make_retriever
from rag_pipeline.documents import load_documents
from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.evaluation import EvalCase, EvalReport, evaluate, load_cases
from rag_pipeline.ingestion import ingest
from rag_pipeline.retriever import Retriever
from rag_pipeline.vector_index import VectorIndex


def test_case_validation() -> None:
    assert EvalCase(question="q", expected_source="a.md", must_contain="x").answerable
    assert not EvalCase(question="q").answerable
    with pytest.raises(ValueError, match="together"):
        EvalCase(question="q", expected_source="a.md")
    with pytest.raises(ValueError, match="together"):
        EvalCase(question="q", must_contain="x")
    with pytest.raises(ValueError):
        EvalCase(question="")


def test_metrics_on_a_small_corpus() -> None:
    retriever, _, _ = make_retriever(top_k=3)
    cases = [
        EvalCase(question="How many days to return an item?", expected_source="returns.md",
                 must_contain="30 days"),
        EvalCase(question="Cost of express delivery?", expected_source="shipping.md",
                 must_contain="9.90 euros"),
        EvalCase(question="Cost of express delivery?", expected_source="shipping.md",
                 must_contain="phrase that is not there"),
        EvalCase(question="What is the capital of Australia?"),
        EvalCase(question="express delivery return password"),  # out of scope yet lexically close
    ]  # fmt: skip
    report = evaluate(retriever, cases)
    assert [r.passed for r in report.results[:4]] == [True, True, False, True]
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(2 / 3)
    assert report.results[0].rank == 1
    assert report.results[2].rank is None
    assert report.abstention_rate == pytest.approx(0.5)


def test_empty_report_defaults() -> None:
    report = EvalReport(())
    assert (report.hit_rate, report.mrr, report.abstention_rate) == (1.0, 1.0, 1.0)


def test_load_cases_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot load"):
        load_cases(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="cannot load"):
        load_cases(bad)
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps([{"question": "q", "expected_source": "a.md"}]))
    with pytest.raises(ValueError, match="cannot load"):
        load_cases(invalid)
    not_list = tmp_path / "notlist.json"
    not_list.write_text("5")
    with pytest.raises(ValueError, match="cannot load"):
        load_cases(not_list)


def test_shipped_fixtures_meet_quality_gates() -> None:
    """Known-answer regression test: retrieval quality on the sample corpus must not drop."""
    embedder = HashingEmbedder()
    index = VectorIndex(embedder.name)
    ingest(load_documents(DATA_DIR / "docs"), index=index, embedder=embedder)
    cases = load_cases(DATA_DIR / "eval_cases.json")
    assert len(cases) >= 12
    assert any(not c.answerable for c in cases)
    report = evaluate(Retriever(index, embedder, top_k=3), cases)
    failed = [r.case.question for r in report.results if not r.passed]
    assert report.hit_rate >= 0.9, failed
    assert report.mrr >= 0.85, failed
    assert report.abstention_rate == 1.0, failed
