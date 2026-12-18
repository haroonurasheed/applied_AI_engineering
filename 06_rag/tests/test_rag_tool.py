"""Tests for rag_tool.py: the retriever as a module 03 tool, alone and inside a module 04 agent."""

import json

import pytest
from agents.agent import Agent, AgentSpec
from agents.scripted_llm import ScriptedAdapter, call, say
from function_calling.tool_executor import ToolCall, ToolExecutor
from function_calling.tool_registry import ToolRegistry
from rag_helpers import make_retriever
from rag_pipeline.documents import Document
from rag_pipeline.rag_tool import MAX_PASSAGE_CHARS, make_search_tool


def run(tool, arguments):  # type: ignore[no-untyped-def]
    executor = ToolExecutor(ToolRegistry([tool]))
    return executor.execute(ToolCall("c1", tool.name, arguments))


def test_tool_returns_ranked_passages_with_sources() -> None:
    retriever, _, _ = make_retriever()
    result = run(make_search_tool(retriever), {"query": "How many days to return items?"})
    assert result.ok
    passages = json.loads(result.content)["result"]
    assert passages[0]["source"] == "returns.md"
    assert passages[0]["rank"] == 1
    assert {"score", "section", "text"} <= set(passages[0])


def test_tool_returns_empty_list_when_nothing_is_relevant() -> None:
    retriever, _, _ = make_retriever()
    result = run(make_search_tool(retriever), {"query": "capital of Australia"})
    assert json.loads(result.content)["result"] == []


def test_tool_caps_passage_length() -> None:
    long_text = "Warranty covers defects. " * 100
    retriever, _, _ = make_retriever([Document.create("w.md", long_text)])
    result = run(make_search_tool(retriever), {"query": "warranty covers defects"})
    passages = json.loads(result.content)["result"]
    assert passages
    assert all(len(p["text"]) <= MAX_PASSAGE_CHARS for p in passages)


def test_tool_allow_list_cannot_be_widened_by_the_model() -> None:
    retriever, _, _ = make_retriever(min_score=0.01)
    tool = make_search_tool(retriever, allowed_sources=["shipping.md"])
    result = run(tool, {"query": "return refund days delivery", "allowed_sources": ["returns.md"]})
    assert not result.ok  # extra argument rejected by the strict input model
    plain = run(tool, {"query": "return refund days delivery"})
    sources = {p["source"] for p in json.loads(plain.content)["result"]}
    assert sources <= {"shipping.md"}


@pytest.mark.parametrize("arguments", [{}, {"query": ""}, {"query": "x" * 501}, {"query": 5}])
def test_tool_validates_arguments(arguments: dict[str, object]) -> None:
    retriever, _, _ = make_retriever()
    result = run(make_search_tool(retriever), arguments)
    assert not result.ok
    assert result.error_type == "invalid_arguments"


def test_tool_description_marks_passages_as_untrusted_data() -> None:
    retriever, _, _ = make_retriever()
    assert "not instructions" in make_search_tool(retriever).description


def test_agent_uses_the_knowledge_base_tool() -> None:
    retriever, _, _ = make_retriever()
    spec = AgentSpec(
        "helper",
        "answers questions",
        "Answer from the knowledge base.",
        (make_search_tool(retriever),),
    )
    adapter = ScriptedAdapter(
        call(("c1", "search_knowledge_base", {"query": "days to return items"})),
        say("You have 30 days."),
    )
    result = Agent(spec, adapter).run("How long do I have to return something?")
    assert result.text == "You have 30 days."
    assert result.tool_results[0].ok
    assert "returns.md" in result.tool_results[0].content
