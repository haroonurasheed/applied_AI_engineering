"""Tests for /v1/tools, /v1/rag/* and the health endpoints."""

import time
from typing import Any

import pytest
from function_calling.tool_executor import ToolExecutor
from function_calling.tool_registry import ToolRegistry
from function_calling.tool_schema import Tool, ToolInput
from llm_apis.base_client import ProviderError, TransientError
from svc_helpers import HEADERS, RaisingClient, make_settings

ORDER = {"order_id": "ORD-20001", "customer_id": "CUST-1001"}


def test_list_tools_exposes_schemas(make_client) -> None:  # type: ignore[no-untyped-def]
    tools = make_client().get("/v1/tools", headers=HEADERS).json()["tools"]
    assert {t["name"] for t in tools} == {"order_status", "customer_lookup", "invoice_calculator"}
    order = next(t for t in tools if t["name"] == "order_status")
    assert "order_id" in order["input_schema"]["properties"]
    assert order["description"]


def test_tool_call_success(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post(
        "/v1/tools/order_status", headers=HEADERS, json={"arguments": ORDER}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is True
    assert body["result"]["order_id"] == "ORD-20001"
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_unknown_tool_is_404(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post("/v1/tools/rm_rf", headers=HEADERS, json={"arguments": {}})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_tool"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"order_id": "bad"},
        {**ORDER, "debug": True},
        {"order_id": 5, "customer_id": "CUST-1001"},
    ],
)
def test_invalid_tool_arguments_are_422(make_client, arguments) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post(
        "/v1/tools/order_status", headers=HEADERS, json={"arguments": arguments}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_arguments"


def test_domain_failure_is_a_normal_200_with_ok_false(make_client) -> None:  # type: ignore[no-untyped-def]
    wrong_owner = {"order_id": "ORD-20001", "customer_id": "CUST-9999"}
    response = make_client().post(
        "/v1/tools/order_status", headers=HEADERS, json={"arguments": wrong_owner}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is False
    assert body["error"]["type"]
    assert body["result"] is None


def test_tool_body_validation(make_client) -> None:  # type: ignore[no-untyped-def]
    client = make_client()
    assert (
        client.post("/v1/tools/order_status", headers=HEADERS, json={"args": {}}).status_code == 422
    )
    assert (
        client.post("/v1/tools/order_status", headers=HEADERS, json={"arguments": []}).status_code
        == 422
    )
    assert client.post("/v1/tools/order_status", json={"arguments": ORDER}).status_code == 401


class SleepInput(ToolInput):
    pass


def test_slow_tool_times_out_with_504(make_client) -> None:  # type: ignore[no-untyped-def]
    registry = ToolRegistry(
        (Tool("slow", "Sleeps too long.", SleepInput, lambda args: time.sleep(1.0)),)
    )
    executor = ToolExecutor(registry, timeout_seconds=0.1)
    try:
        response = make_client(executor=executor).post("/v1/tools/slow", headers=HEADERS, json={})
    finally:
        executor.close()
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "timeout"


def test_rag_query_answers_with_verified_citations(make_client) -> None:  # type: ignore[no-untyped-def]
    response = make_client().post(
        "/v1/rag/query", headers=HEADERS, json={"question": "How long do I have to return an item?"}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    assert "30 days" in body["answer"]
    assert body["citations"][0]["source"] == "returns.md"
    assert body["citations"][0]["number"] == 1
    assert body["retrieved"] >= 1


def test_rag_query_refuses_out_of_scope_questions(make_client) -> None:  # type: ignore[no-untyped-def]
    body = (
        make_client()
        .post(
            "/v1/rag/query", headers=HEADERS, json={"question": "What is the capital of Australia?"}
        )
        .json()
    )
    assert body["status"] == "no_context"
    assert body["citations"] == []


def test_rag_search_returns_ranked_capped_passages(make_client) -> None:  # type: ignore[no-untyped-def]
    body = (
        make_client()
        .post("/v1/rag/search", headers=HEADERS, json={"query": "express delivery cost"})
        .json()
    )
    assert body["passages"][0]["source"] == "shipping.md"
    assert [p["rank"] for p in body["passages"]] == list(range(1, len(body["passages"]) + 1))
    assert all(len(p["text"]) <= 800 for p in body["passages"])
    empty = make_client().post("/v1/rag/search", headers=HEADERS, json={"query": "zebra giraffe"})
    assert empty.json()["passages"] == []


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/rag/query", {}),
        ("/v1/rag/query", {"question": "  "}),
        ("/v1/rag/query", {"question": "q" * 1_001}),
        ("/v1/rag/query", {"question": "ok", "allowed_sources": ["secret.md"]}),
        ("/v1/rag/search", {"query": "q" * 501}),
        ("/v1/rag/search", {"query": ""}),
    ],
)
def test_rag_validation(make_client, path, payload) -> None:  # type: ignore[no-untyped-def]
    assert make_client().post(path, headers=HEADERS, json=payload).status_code == 422


def test_rag_provider_failures_use_the_error_mapping(make_client) -> None:  # type: ignore[no-untyped-def]
    from rag_pipeline.generation import RagAnswerer

    client = make_client()
    services = client.app.state.services  # type: ignore[attr-defined]
    services.answerer = RagAnswerer(services.retriever, RaisingClient(TransientError("down")))
    response = client.post(
        "/v1/rag/query", headers=HEADERS, json={"question": "How long to return an item?"}
    )
    assert response.status_code == 503
    services.answerer = RagAnswerer(services.retriever, RaisingClient(ProviderError("odd")))
    assert (
        client.post(
            "/v1/rag/query", headers=HEADERS, json={"question": "How long to return an item?"}
        ).status_code
        == 502
    )


def test_ready_reports_unavailable_without_an_index(make_client) -> None:  # type: ignore[no-untyped-def]
    ok = make_client().get("/ready").json()
    assert ok["status"] == "ok"
    assert ok["detail"]["indexed_chunks"] > 0
    assert ok["detail"]["tools"] == 3
    down = make_client(index_size=0).get("/ready")
    assert down.status_code == 503
    assert down.json()["status"] == "unavailable"


def _typing_marker() -> Any:  # pragma: no cover
    return make_settings
