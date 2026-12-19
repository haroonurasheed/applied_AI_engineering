"""Tests for redaction.py."""

import pytest
from rel_helpers import FAKE_BEARER, FAKE_JWT, FAKE_KEY
from reliability.redaction import REDACTED, is_sensitive_key, redact_text, redact_value


@pytest.mark.parametrize(
    "name",
    [
        "password",
        "Password",
        "api_key",
        "API-KEY",
        "access_token",
        "Authorization",
        "cookie",
        "db_secret",
        "private_key",
    ],
)
def test_sensitive_key_names(name: str) -> None:
    assert is_sensitive_key(name)


@pytest.mark.parametrize("name", ["request_id", "duration_ms", "user", "path", "status"])
def test_ordinary_key_names(name: str) -> None:
    assert not is_sensitive_key(name)


def test_secret_shapes_in_text_are_masked() -> None:
    text = f"key {FAKE_KEY} header {FAKE_BEARER} jwt {FAKE_JWT} api_key=hunter2hunter2 ok"
    cleaned = redact_text(text)
    for secret in (FAKE_KEY, FAKE_BEARER.split()[1], FAKE_JWT, "hunter2hunter2"):
        assert secret not in cleaned
    assert cleaned.count(REDACTED) == 4
    assert "api_key=" in cleaned  # the field name stays, the value goes
    assert cleaned.endswith(" ok")


def test_plain_text_is_untouched() -> None:
    assert redact_text("order ORD-20001 shipped, 3 items") == "order ORD-20001 shipped, 3 items"


def test_emails_are_masked_only_on_request() -> None:
    assert "ada@example.com" in redact_text("mail ada@example.com")
    assert "ada@example.com" not in redact_text("mail ada@example.com", redact_emails=True)


def test_long_text_is_truncated_with_a_marker() -> None:
    cleaned = redact_text("x" * 600, max_chars=100)
    assert cleaned.startswith("x" * 100)
    assert "truncated 500 chars" in cleaned
    assert redact_text("x" * 600, max_chars=None) == "x" * 600


def test_values_are_redacted_by_key_regardless_of_content() -> None:
    assert redact_value("harmless", key="password") == REDACTED
    assert redact_value({"x": 1}, key="auth_token") == REDACTED


def test_containers_are_walked_recursively() -> None:
    value = {
        "user": "ada",
        "headers": {"Authorization": "whatever", "Accept": "json"},
        "items": [f"note {FAKE_KEY}", 3, None, True, 1.5],
        "tags": ("a", "b"),
    }
    cleaned = redact_value(value)
    assert cleaned["headers"] == {"Authorization": REDACTED, "Accept": "json"}
    assert FAKE_KEY not in str(cleaned)
    assert cleaned["items"][1:] == [3, None, True, 1.5]
    assert cleaned["tags"] == ["a", "b"]
    assert cleaned["user"] == "ada"


def test_deep_nesting_is_bounded_and_unknown_objects_are_stringified() -> None:
    deep: dict[str, object] = {}
    node = deep
    for _ in range(20):
        child: dict[str, object] = {}
        node["n"] = child
        node = child
    assert "[max depth]" in str(redact_value(deep))

    class Thing:
        def __str__(self) -> str:
            return f"Thing with {FAKE_KEY}"

    cleaned = redact_value(Thing())
    assert isinstance(cleaned, str)
    assert FAKE_KEY not in cleaned
