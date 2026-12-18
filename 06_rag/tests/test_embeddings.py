"""Tests for embeddings.py: tokenizer, hashing embedder, OpenAI embedder on a mocked transport."""

import json
from collections.abc import Callable

import httpx2
import numpy as np
import pytest
from llm_apis.base_client import (
    AuthenticationError,
    EmptyResponseError,
    InvalidRequestError,
    RateLimitError,
)
from llm_apis.retry_handler import RetryPolicy
from rag_helpers import embeddings_body, openai_client
from rag_pipeline.embeddings import HashingEmbedder, OpenAIEmbedder, normalise, tokenize

Handler = Callable[[httpx2.Request], httpx2.Response]


def test_tokenize_lowercases_drops_stopwords_and_stems() -> None:
    assert tokenize("How are Refunds issued? The returns, 30 days!") == [
        "refund",
        "issu",
        "return",
        "30",
        "day",
    ]
    assert tokenize("the of and") == []
    assert tokenize("ies") == ["ies"]  # too short to stem


def test_normalise_unit_rows_and_zero_rows_stay_zero() -> None:
    result = normalise(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(result[0], [0.6, 0.8])
    assert np.all(result[1] == 0)


def test_hashing_is_deterministic_unit_length_and_lexical() -> None:
    embedder = HashingEmbedder()
    a, b, c = embedder.embed(
        ["refund within 5 business days", "refund within 5 business days", "express delivery"]
    )
    assert np.array_equal(a, b)
    assert float(np.linalg.norm(a)) == pytest.approx(1.0, abs=1e-5)
    related = embedder.embed(["when is my refund issued"])[0]
    assert float(a @ related) > float(a @ c)
    assert embedder.name == "hashing-2048"


def test_hashing_empty_and_stopword_texts_are_zero_vectors() -> None:
    matrix = HashingEmbedder(64).embed(["", "the of and"])
    assert matrix.shape == (2, 64)
    assert not matrix.any()
    assert HashingEmbedder(64).embed([]).shape == (0, 64)


def test_hashing_rejects_tiny_dimension() -> None:
    with pytest.raises(ValueError, match="dimension"):
        HashingEmbedder(8)


def _echo_handler(seen: list[dict[str, object]]) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body)
        vectors = [[float(len(t)), 1.0, 0.0] for t in body["input"]]
        return httpx2.Response(200, json=embeddings_body(vectors, tokens=len(vectors)))

    return handler


def test_openai_embedder_batches_normalises_and_counts_tokens() -> None:
    seen: list[dict[str, object]] = []
    embedder = OpenAIEmbedder(openai_client(_echo_handler(seen)), "embed-test", batch_size=2)
    matrix = embedder.embed(["a", "bb", "ccc"])
    assert matrix.shape == (3, 3)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert [len(call["input"]) for call in seen] == [2, 1]  # type: ignore[arg-type]
    assert seen[0]["model"] == "embed-test"
    assert "dimensions" not in seen[0]
    assert embedder.input_tokens == 3
    assert embedder.name == "openai-embed-test-default"


def test_openai_embedder_sends_dimensions_when_configured() -> None:
    seen: list[dict[str, object]] = []
    embedder = OpenAIEmbedder(openai_client(_echo_handler(seen)), "m", dimensions=3)
    embedder.embed(["x"])
    assert seen[0]["dimensions"] == 3
    assert embedder.name == "openai-m-3"


def test_openai_embedder_empty_input_makes_no_request() -> None:
    seen: list[dict[str, object]] = []
    assert OpenAIEmbedder(openai_client(_echo_handler(seen)), "m").embed([]).shape[0] == 0
    assert seen == []


def test_openai_embedder_restores_order_by_index() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = embeddings_body([[1.0, 0.0], [0.0, 1.0]])
        body["data"].reverse()
        return httpx2.Response(200, json=body)

    matrix = OpenAIEmbedder(openai_client(handler), "m").embed(["first", "second"])
    assert np.allclose(matrix, [[1, 0], [0, 1]])


def test_openai_embedder_validation() -> None:
    client = openai_client(_echo_handler([]))
    with pytest.raises(ValueError, match="model"):
        OpenAIEmbedder(client, " ")
    with pytest.raises(ValueError, match="positive"):
        OpenAIEmbedder(client, "m", batch_size=0)
    with pytest.raises(ValueError, match="positive"):
        OpenAIEmbedder(client, "m", dimensions=0)
    with pytest.raises(ValueError, match="blank"):
        OpenAIEmbedder(client, "m").embed(["ok", "  "])


def test_openai_embedder_wrong_count_is_an_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=embeddings_body([[1.0, 0.0]]))

    with pytest.raises(EmptyResponseError):
        OpenAIEmbedder(openai_client(handler), "m").embed(["a", "b"])


def test_openai_embedder_non_finite_or_ragged_vectors_are_errors() -> None:
    def ragged(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=embeddings_body([[1.0, 0.0], [1.0]]))

    with pytest.raises(EmptyResponseError, match="malformed"):
        OpenAIEmbedder(openai_client(ragged), "m").embed(["a", "b"])

    def huge(request: httpx2.Request) -> httpx2.Response:
        text = json.dumps(embeddings_body([[0.0, 0.0]])).replace("0.0, 0.0", "NaN, 1.0")
        return httpx2.Response(
            200, content=text.encode(), headers={"content-type": "application/json"}
        )

    with pytest.raises(EmptyResponseError, match="malformed"):
        OpenAIEmbedder(openai_client(huge), "m").embed(["a"])


def test_openai_embedder_translates_errors_without_retry() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": {"message": "bad key", "type": "x"}})

    with pytest.raises(AuthenticationError):
        OpenAIEmbedder(openai_client(handler), "m").embed(["a"])


def test_openai_embedder_retries_transient_errors_then_succeeds() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx2.Response(429, json={"error": {"message": "slow", "type": "x"}})
        return httpx2.Response(200, json=embeddings_body([[1.0, 0.0]]))

    embedder = OpenAIEmbedder(
        openai_client(handler), "m", retry_policy=RetryPolicy(max_retries=3), sleep=sleeps.append
    )
    assert embedder.embed(["a"]).shape == (1, 2)
    assert calls["n"] == 3
    assert len(sleeps) == 2


def test_openai_embedder_gives_up_after_max_retries() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, json={"error": {"message": "slow", "type": "x"}})

    embedder = OpenAIEmbedder(
        openai_client(handler), "m", retry_policy=RetryPolicy(max_retries=1), sleep=lambda s: None
    )
    with pytest.raises(RateLimitError):
        embedder.embed(["a"])


def test_openai_embedder_bad_request_is_an_invalid_request_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"message": "nope", "type": "x"}})

    with pytest.raises(InvalidRequestError):
        OpenAIEmbedder(openai_client(handler), "m").embed(["a"])
