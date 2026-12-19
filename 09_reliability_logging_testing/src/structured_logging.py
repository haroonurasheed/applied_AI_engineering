"""Structured (JSON) logging with request context and automatic redaction.

What it is:
    One JSON object per line (``{"ts":…,"level":…,"logger":…,"message":…,…}``) instead of free
    text, so a log platform can filter and aggregate by field (``request_id``, ``error``,
    ``duration_ms``) rather than regex over sentences.

How it works:
    * :class:`JsonFormatter` turns a ``LogRecord`` into one JSON line. Everything passed through
      ``logger.info("msg", extra={...})`` becomes a field, every value goes through
      :mod:`~.redaction` (secret keys/values masked, long text truncated), and exception details are
      redacted too. It **never raises**: a formatting bug must not take down the request.
    * :func:`log_context` attaches fields (e.g. ``request_id``) to every record emitted inside the
      ``with`` block, using ``contextvars`` (safe for async tasks; **not** inherited by plain worker
      threads, so pass ids explicitly across thread pools).
    * :func:`configure_logging` installs one stream handler on the root logger, idempotently.
    * :func:`timed` logs how long a block took.

Conventions kept across the repository: module-level ``logger = logging.getLogger(__name__)``,
fixed message text with data in ``extra`` (never f-strings with user data), counts and ids at INFO,
no prompts or answers.

Interview explanation:
    "Machine-parseable lines with context ids, secrets masked by key and by pattern, bounded size,
    and a formatter that can never crash the caller."
"""

import contextvars
import json
import logging
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from types import MappingProxyType
from typing import IO, Any

from .redaction import REDACTED, redact_text, redact_value

_CONTEXT: contextvars.ContextVar[Mapping[str, Any]] = contextvars.ContextVar(
    "log_context", default=MappingProxyType({})
)
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys()
    | {"message", "asctime", "taskName"}
)
_HANDLER_MARK = "_ai_engineering_handler"
MAX_TRACEBACK_CHARS = 4_000


@contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Add ``fields`` to every log record emitted inside the block (nested blocks merge)."""
    token = _CONTEXT.set({**_CONTEXT.get(), **fields})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


class JsonFormatter(logging.Formatter):
    """Format records as single-line JSON with redaction (see the module docstring)."""

    def __init__(self, *, redact_emails: bool = False, max_value_chars: int = 500) -> None:
        """Create the formatter.

        Args:
            redact_emails: Also mask e-mail addresses.
            max_value_chars: Longest string value kept per field.
        """
        super().__init__()
        self._emails = redact_emails
        self._max = max_value_chars

    def _clean(self, value: object, key: str | None = None) -> Any:
        return redact_value(value, key=key, redact_emails=self._emails, max_chars=self._max)

    def format(self, record: logging.LogRecord) -> str:
        """Render ``record`` as JSON; falls back to a minimal line if anything goes wrong."""
        try:
            payload: dict[str, Any] = {
                key: self._clean(value, key)
                for key, value in record.__dict__.items()
                if key not in _STANDARD_ATTRS
            }
            payload.update({k: self._clean(v, k) for k, v in _CONTEXT.get().items()})
            payload.update(
                ts=datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                level=record.levelname,
                logger=record.name,
                message=redact_text(
                    record.getMessage(), redact_emails=self._emails, max_chars=self._max
                ),
            )
            if record.exc_info and record.exc_info[0] is not None:
                error = record.exc_info[1]
                payload["exception"] = {
                    "type": record.exc_info[0].__name__,
                    "message": self._clean(str(error)),
                    "traceback": redact_text(
                        self.formatException(record.exc_info), max_chars=MAX_TRACEBACK_CHARS
                    ),
                }
            return json.dumps(payload, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 - logging must never raise into the application
            return json.dumps(
                {"level": record.levelname, "logger": record.name, "message": REDACTED}
            )


def configure_logging(
    level: str = "INFO",
    *,
    stream: IO[str] | None = None,
    json_format: bool = True,
    redact_emails: bool = False,
) -> logging.Handler:
    """Install one handler on the root logger (replacing a previous one from this function).

    Args:
        level: ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR`` or ``CRITICAL``.
        stream: Output stream (default ``stderr``).
        json_format: JSON lines (default) or a plain readable format.
        redact_emails: Also mask e-mail addresses in JSON output.

    Returns:
        The installed handler.

    Raises:
        ValueError: On an unknown level name.
    """
    numeric = logging.getLevelNamesMapping().get(level.upper())
    if numeric is None or level.upper() in {"NOTSET", "WARN", "FATAL"}:
        raise ValueError(f"unknown log level {level!r}")
    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, _HANDLER_MARK, False):
            root.removeHandler(existing)
    handler = logging.StreamHandler(stream or sys.stderr)
    setattr(handler, _HANDLER_MARK, True)
    handler.setFormatter(
        JsonFormatter(redact_emails=redact_emails)
        if json_format
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(numeric)
    return handler


@contextmanager
def timed(logger: logging.Logger, operation: str) -> Iterator[None]:
    """Log ``operation`` with its duration (and outcome) when the block ends."""
    started = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except BaseException:
        outcome = "error"
        raise
    finally:
        logger.info(
            "operation finished",
            extra={
                "operation": operation,
                "outcome": outcome,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
