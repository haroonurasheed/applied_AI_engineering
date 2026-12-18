"""Tests for offline_llm.py: the deterministic stand-in model."""

import json

import pytest
from llm_apis.base_client import ChatMessage
from rag_helpers import make_retriever
from rag_pipeline.generation import AnswerStatus, RagAnswerer, build_prompt
from rag_pipeline.offline_llm import ExtractiveClient
from rag_pipeline.retriever import RetrievedChunk


def ask(question: str, chunks: list[RetrievedChunk]) -> dict[str, object]:
    response = ExtractiveClient().complete([ChatMessage("user", build_prompt(question, chunks))])
    parsed: dict[str, object] = json.loads(response.text)
    return parsed


def test_extracts_the_best_matching_sentence_and_cites_it() -> None:
    retriever, _, _ = make_retriever(top_k=3)
    question = "How many days can items be returned?"
    chunks = retriever.retrieve(question)
    result = ask(question, chunks)
    assert result["answerable"] is True
    assert "30 days" in str(result["answer"])
    assert result["citations"] == [1]


def test_unrelated_context_is_not_answerable() -> None:
    retriever, _, _ = make_retriever(top_k=3, min_score=0.01)
    chunks = retriever.retrieve("return refund days")
    result = ask("zebra giraffe habitat", chunks)
    assert result == {"answer": "", "citations": [], "answerable": False}


def test_missing_blocks_or_question_is_not_answerable() -> None:
    client = ExtractiveClient()
    for text in ("no blocks here", '<context id="1" source="a" section="">\nx y z\n</context>'):
        reply = json.loads(client.complete([ChatMessage("user", text)]).text)
        assert reply["answerable"] is False


def test_metadata_and_html_unescaping() -> None:
    client = ExtractiveClient()
    prompt = (
        '<context id="2" source="a.md" section="">\nTom &amp; Jerry fight daily.\n</context>\n\n'
        "<question>\nDo Tom &amp; Jerry fight?\n</question>"
    )
    response = client.complete([ChatMessage("user", prompt)])
    assert (response.provider, response.model) == ("offline", "extractive-v1")
    reply = json.loads(response.text)
    assert reply["answer"] == "Tom & Jerry fight daily."
    assert reply["citations"] == [2]


def test_end_to_end_with_the_answerer() -> None:
    retriever, _, _ = make_retriever(top_k=3)
    answerer = RagAnswerer(retriever, ExtractiveClient())
    answered = answerer.answer("How long is the password reset link valid?")
    assert answered.status is AnswerStatus.ANSWERED
    assert "60 minutes" in answered.text
    assert answered.citations[0].source == "accounts.md"
    refused = answerer.answer("What is the capital of Australia?")
    assert refused.status is AnswerStatus.NO_CONTEXT


@pytest.mark.parametrize("question", ["", "the of and"])
def test_empty_question_terms_are_not_answerable(question: str) -> None:
    retriever, _, _ = make_retriever(top_k=3)
    chunks = retriever.retrieve("return refund days")
    assert ask(question, chunks)["answerable"] is False
