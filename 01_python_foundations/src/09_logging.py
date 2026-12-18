"""Logging: structured, contextual, secret-safe application logs.

What it does:
    Configures the standard ``logging`` module with a JSON formatter, a request-id context
    (``contextvars``), a redaction filter for secrets and a helper that logs LLM calls with
    model, token counts and latency.

Why it matters in AI engineering:
    LLM behaviour is non-deterministic, so logs are how you debug it: which model, how many
    tokens, how long, which request. Logs are also a classic place to leak API keys and user
    data, so redaction is a requirement, not a nicety (see ``CLAUDE.md``).

Practical example:
    ``log_llm_call`` emits one JSON line per call with ``model``, ``total_tokens`` and
    ``latency_ms`` that a log platform can aggregate into cost and latency dashboards.

PHP comparison:
    * ``logging`` ~ Monolog (PSR-3): loggers, handlers, formatters, processors.
    * ``logging.Filter`` ~ a Monolog *processor*; ``extra={...}`` ~ the PSR-3 ``$context``.
    * ``logging.getLogger(__name__)`` gives a hierarchical logger per module; configure
      handlers once at the application entry point, never inside libraries.
    * ``contextvars`` ~ per-request state that stays correct under async concurrency
      (PHP-FPM gets this for free from its process-per-request model).
    * Use ``%s`` lazy formatting (``logger.info("x=%s", x)``), not f-strings, so disabled
      levels cost nothing.

Interview explanation:
    "Libraries only create loggers; the application configures handlers once. I emit JSON
    with a request id for correlation, log metadata (model, tokens, latency) rather than
    full prompts, and redact secrets with a filter as defence in depth."

Run:
    python 01_python_foundations/src/09_logging.py
"""

import contextvars
import json
import logging
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import IO, Any

logger = logging.getLogger(__name__)

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

HANDLER_NAME = "applied-ai-handler"

# Attributes every LogRecord has; anything else came from ``extra=`` and is user context.
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"), "Bearer ***REDACTED***"),  # first: see tests
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "sk-***REDACTED***"),
    (re.compile(r"(?i)(api[_-]?key['\"]?\s*[=:]\s*['\"]?)[^\s,'\"]+"), r"\1***REDACTED***"),
)


def redact(text: str) -> str:
    """Mask API-key-like substrings in ``text``."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RequestIdFilter(logging.Filter):
    """Attach the current request id to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Add ``request_id`` to ``record`` and keep it."""
        record.request_id = request_id_var.get()
        return True


class RedactingFilter(logging.Filter):
    """Mask secrets in the message and in string ``extra`` fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact ``record`` in place and keep it."""
        record.msg = redact(record.getMessage())
        record.args = None
        for key, value in list(record.__dict__.items()):
            if key not in _RESERVED and isinstance(value, str):
                setattr(record, key, redact(value))
        return True


class JsonFormatter(logging.Formatter):
    """Render each record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Return ``record`` as a JSON string, including ``extra`` fields and exceptions."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _RESERVED})
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def build_handler(
    level: str | int = "INFO", *, json_output: bool = True, stream: IO[str] | None = None
) -> logging.Handler:
    """Create a handler with request-id and redaction filters attached.

    Args:
        level: Minimum level to emit.
        json_output: JSON lines if true, else a human-readable format.
        stream: Output stream (defaults to ``sys.stderr``).

    Returns:
        A configured handler (not yet attached to any logger).
    """
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.set_name(HANDLER_NAME)
    handler.setLevel(level)
    handler.addFilter(RequestIdFilter())
    handler.addFilter(RedactingFilter())
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s")
        )
    return handler


def configure_logging(level: str | int = "INFO", *, json_output: bool = True) -> None:
    """Attach the application handler to the root logger (safe to call repeatedly).

    Call this once, at the application entry point.
    """
    root = logging.getLogger()
    root.handlers = [h for h in root.handlers if h.get_name() != HANDLER_NAME]
    root.addHandler(build_handler(level, json_output=json_output))
    root.setLevel(logging.DEBUG)  # handlers decide what is actually emitted


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    """Bind a request id to all logs emitted inside the ``with`` block.

    Args:
        request_id: Id to use; a random one is generated if omitted.

    Yields:
        The active request id.
    """
    token = request_id_var.set(request_id or uuid.uuid4().hex[:8])
    try:
        yield request_id_var.get()
    finally:
        request_id_var.reset(token)


def log_llm_call(
    log: logging.Logger,
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_s: float,
) -> None:
    """Log one LLM call as structured metadata (never the prompt text itself)."""
    log.info(
        "llm_call completed",
        extra={
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_ms": round(latency_s * 1000, 1),
        },
    )


def main() -> None:
    """Run a short demo: JSON logs, then human-readable logs."""
    configure_logging("DEBUG", json_output=True)
    with request_context("req-1234"):
        logger.info("Starting request")
        log_llm_call(
            logger, model="example-model", prompt_tokens=120, completion_tokens=30, latency_s=0.82
        )
        fake_key = "sk-" + "x" * 24  # built at runtime: not a real credential
        logger.warning("Auth header was Bearer %s and api_key=%s", fake_key, fake_key)
        try:
            1 / 0  # noqa: B018
        except ZeroDivisionError:
            logger.exception("Tool crashed")

    configure_logging("INFO", json_output=False)
    with request_context():
        logger.info("Same logger, human-readable format")


if __name__ == "__main__":
    main()
