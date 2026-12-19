"""Tests for structured_logging.py."""

import io
import json
import logging

import pytest
from rel_helpers import FAKE_BEARER, FAKE_KEY
from reliability.structured_logging import JsonFormatter, configure_logging, log_context, timed


def make_logger(stream: io.StringIO, **kwargs: object) -> logging.Logger:
    logger = logging.getLogger(f"test.{id(stream)}")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter(**kwargs))  # type: ignore[arg-type]
    logger.addHandler(handler)
    return logger


def lines(stream: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_one_json_object_per_line_with_standard_fields() -> None:
    stream = io.StringIO()
    make_logger(stream).info("order %s shipped", "ORD-1", extra={"duration_ms": 12.5, "ok": True})
    (record,) = lines(stream)
    assert record["message"] == "order ORD-1 shipped"
    assert record["level"] == "INFO"
    assert record["duration_ms"] == 12.5
    assert record["ok"] is True
    assert str(record["ts"]).endswith("+00:00")
    assert record["logger"].startswith("test.")  # type: ignore[union-attr]


def test_secrets_in_message_and_extras_are_masked() -> None:
    stream = io.StringIO()
    make_logger(stream).warning(
        f"failed with {FAKE_KEY}",
        extra={"api_key": FAKE_KEY, "headers": {"Authorization": FAKE_BEARER}, "note": FAKE_BEARER},
    )
    text = stream.getvalue()
    assert FAKE_KEY not in text
    assert FAKE_BEARER.split()[1] not in text
    (record,) = lines(stream)
    assert record["api_key"] == "[REDACTED]"
    assert record["headers"] == {"Authorization": "[REDACTED]"}


def test_long_values_are_truncated_and_emails_optionally_masked() -> None:
    stream = io.StringIO()
    make_logger(stream, max_value_chars=50, redact_emails=True).info(
        "mail ada@example.com", extra={"prompt": "p" * 500}
    )
    (record,) = lines(stream)
    assert "ada@example.com" not in stream.getvalue()
    assert len(str(record["prompt"])) < 100


def test_log_context_adds_fields_and_nests() -> None:
    stream = io.StringIO()
    logger = make_logger(stream)
    with log_context(request_id="r1"):
        logger.info("outer")
        with log_context(user="u1", password="secret-value"):
            logger.info("inner")
        logger.info("after")
    logger.info("outside")
    outer, inner, after, outside = lines(stream)
    assert outer["request_id"] == "r1"
    assert (inner["request_id"], inner["user"], inner["password"]) == ("r1", "u1", "[REDACTED]")
    assert "user" not in after
    assert "request_id" not in outside


def test_reserved_fields_cannot_be_overridden_by_extras_or_context() -> None:
    stream = io.StringIO()
    logger = make_logger(stream)
    with log_context(level="FAKE", message="spoofed"):
        logger.info("real", extra={"ts": "yesterday"})
    (record,) = lines(stream)
    assert (record["level"], record["message"]) == ("INFO", "real")
    assert record["ts"] != "yesterday"


def test_exceptions_are_included_and_redacted() -> None:
    stream = io.StringIO()
    logger = make_logger(stream)
    try:
        raise RuntimeError(f"connect failed with {FAKE_KEY}")
    except RuntimeError:
        logger.exception("boom")
    (record,) = lines(stream)
    assert record["exception"]["type"] == "RuntimeError"  # type: ignore[index]
    assert FAKE_KEY not in stream.getvalue()
    assert "Traceback" in record["exception"]["traceback"]  # type: ignore[index]


def test_formatter_never_raises() -> None:
    class Bad:
        def __str__(self) -> str:
            raise RuntimeError("cannot stringify")

    stream = io.StringIO()
    make_logger(stream).info("still logged", extra={"weird": Bad()})
    (record,) = lines(stream)
    assert record["message"] in {"still logged", "[REDACTED]"}


def test_configure_logging_is_idempotent_and_validates_level(restore_root_logger: None) -> None:
    first = io.StringIO()
    configure_logging("DEBUG", stream=first)
    second = io.StringIO()
    configure_logging("warning", stream=second)
    owned = [
        h for h in logging.getLogger().handlers if getattr(h, "_ai_engineering_handler", False)
    ]
    assert len(owned) == 1
    logging.getLogger("x").warning("hello")
    assert first.getvalue() == ""
    assert json.loads(second.getvalue())["message"] == "hello"
    assert logging.getLogger().level == logging.WARNING
    for bad in ("loud", "NOTSET", "warn"):
        with pytest.raises(ValueError, match="log level"):
            configure_logging(bad)


def test_plain_format_option(restore_root_logger: None) -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream, json_format=False)
    logging.getLogger("plain").info("readable")
    assert "readable" in stream.getvalue()
    assert not stream.getvalue().startswith("{")


def test_timed_logs_duration_and_outcome() -> None:
    stream = io.StringIO()
    logger = make_logger(stream)
    with timed(logger, "fast"):
        pass
    with pytest.raises(ValueError), timed(logger, "broken"):
        raise ValueError("x")
    ok, failed = lines(stream)
    assert (ok["operation"], ok["outcome"]) == ("fast", "ok")
    assert (failed["operation"], failed["outcome"]) == ("broken", "error")
    assert float(ok["duration_ms"]) >= 0  # type: ignore[arg-type]
