"""Tests for 09_logging.py."""

import io
import json
import logging

import pytest


@pytest.fixture
def lg(load_example):
    return load_example("09_logging.py")


@pytest.fixture
def captured(lg):
    """Yield ``(logger, read)`` where ``read()`` returns the emitted output."""
    stream = io.StringIO()
    logger = logging.getLogger("test.logging.example")
    logger.handlers.clear()
    logger.propagate = False  # keep test output out of other handlers
    logger.setLevel(logging.DEBUG)
    handler = lg.build_handler("DEBUG", stream=stream)
    logger.addHandler(handler)
    yield logger, stream.getvalue
    logger.removeHandler(handler)


def last_json(read):
    return json.loads(read().strip().splitlines()[-1])


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("key is sk-" + "a" * 20, "a" * 20),
        ("Authorization: Bearer abc.def-123", "abc.def-123"),
        ("api_key=hunter2hunter2", "hunter2hunter2"),
        ('{"api_key": "hunter2hunter2"}', "hunter2hunter2"),
    ],
)
def test_redact_masks_secrets(lg, raw, secret):
    cleaned = lg.redact(raw)
    assert secret not in cleaned
    assert "REDACTED" in cleaned


def test_redact_bearer_token_is_masked_exactly_once(lg):
    assert lg.redact("Bearer sk-" + "a" * 20) == "Bearer ***REDACTED***"


def test_redact_leaves_normal_text_alone(lg):
    assert lg.redact("model=example-model tokens=120") == "model=example-model tokens=120"


def test_json_output_has_standard_fields_and_extras(lg, captured):
    logger, read = captured
    logger.info("hello %s", "world", extra={"model": "example-model"})
    record = last_json(read)
    assert record["message"] == "hello world"
    assert record["level"] == "INFO"
    assert record["logger"] == "test.logging.example"
    assert record["model"] == "example-model"
    assert record["timestamp"].endswith("+00:00")


def test_secrets_are_redacted_in_message_and_extras(lg, captured):
    logger, read = captured
    secret = "sk-" + "z" * 24
    logger.warning("token %s", secret, extra={"header": f"Bearer {secret}"})
    output = read()
    assert secret not in output
    assert last_json(read)["message"] == "token sk-***REDACTED***"


def test_exception_is_included_and_redacted(lg, captured):
    logger, read = captured
    try:
        raise ValueError("failed with api_key=topsecretvalue1")
    except ValueError:
        logger.exception("boom")
    record = last_json(read)
    assert "ValueError" in record["exception"]
    assert "topsecretvalue1" not in record["exception"]


def test_request_context_sets_and_restores_request_id(lg, captured):
    logger, read = captured
    logger.info("outside")
    assert last_json(read)["request_id"] == "-"
    with lg.request_context("req-42") as request_id:
        assert request_id == "req-42"
        logger.info("inside")
        assert last_json(read)["request_id"] == "req-42"
    logger.info("after")
    assert last_json(read)["request_id"] == "-"


def test_request_context_generates_id_and_restores_after_error(lg):
    with pytest.raises(RuntimeError), lg.request_context() as generated:
        assert len(generated) == 8
        raise RuntimeError
    assert lg.request_id_var.get() == "-"


def test_log_llm_call_emits_metrics_not_prompts(lg, captured):
    logger, read = captured
    lg.log_llm_call(
        logger, model="example-model", prompt_tokens=100, completion_tokens=20, latency_s=0.8123
    )
    record = last_json(read)
    assert record["total_tokens"] == 120
    assert record["latency_ms"] == 812.3


def test_handler_level_filters_messages(lg):
    stream = io.StringIO()
    logger = logging.getLogger("test.logging.levels")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.addHandler(lg.build_handler("WARNING", stream=stream))
    logger.info("hidden")
    logger.error("shown")
    assert "hidden" not in stream.getvalue()
    assert "shown" in stream.getvalue()


def test_plain_format_includes_request_id(lg):
    stream = io.StringIO()
    logger = logging.getLogger("test.logging.plain")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(lg.build_handler("INFO", json_output=False, stream=stream))
    with lg.request_context("req-7"):
        logger.info("hello")
    assert "[req-7]" in stream.getvalue()


def test_configure_logging_is_idempotent(lg):
    root = logging.getLogger()
    saved = list(root.handlers)
    saved_level = root.level
    try:
        lg.configure_logging("INFO")
        lg.configure_logging("DEBUG")
        ours = [h for h in root.handlers if h.get_name() == lg.HANDLER_NAME]
        assert len(ours) == 1
    finally:
        root.handlers = saved
        root.setLevel(saved_level)
