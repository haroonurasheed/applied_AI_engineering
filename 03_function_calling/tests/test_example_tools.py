"""Tests for the three practical tools and the offline demos (fictional data only)."""

import json
from collections.abc import Iterator

import pytest
from function_calling.examples import customer_lookup, invoice_calculator, order_status
from function_calling.examples._common import default_registry
from function_calling.tool_executor import ToolCall, ToolExecutor, ToolResult


@pytest.fixture
def executor() -> Iterator[ToolExecutor]:
    with ToolExecutor(default_registry(), timeout_seconds=2) as ex:
        yield ex


def call(executor: ToolExecutor, name: str, arguments: object) -> ToolResult:
    return executor.execute(ToolCall("c", name, arguments))  # type: ignore[arg-type]


def result_of(result: ToolResult) -> dict[str, object]:
    decoded = json.loads(result.content)
    assert result.ok, result.content
    return decoded["result"]  # type: ignore[no-any-return]


def test_default_registry_has_three_tools() -> None:
    assert default_registry().names() == ("customer_lookup", "order_status", "invoice_calculator")


# --- customer lookup ---------------------------------------------------------------------------


def test_customer_found_with_masked_email(executor: ToolExecutor) -> None:
    data = result_of(call(executor, "customer_lookup", {"customer_id": "CUST-1001"}))
    assert data["name"] == "Ada Example"
    assert data["email_masked"] == "a***@example.com"
    assert "ada@example.com" not in json.dumps(data)


def test_customer_not_found(executor: ToolExecutor) -> None:
    assert call(executor, "customer_lookup", {"customer_id": "CUST-9999"}).error_type == (
        "tool_failure"
    )


@pytest.mark.parametrize(
    "bad", ["CUST-1001 OR 1=1", "cust-1001", "CUST-12", "'; DROP TABLE customers;--", "", "../x"]
)
def test_customer_id_injection_attempts_rejected_before_lookup(
    executor: ToolExecutor, bad: str
) -> None:
    assert call(executor, "customer_lookup", {"customer_id": bad}).error_type == "invalid_arguments"


# --- order status ------------------------------------------------------------------------------


def test_order_status_for_owner(executor: ToolExecutor) -> None:
    data = result_of(
        call(executor, "order_status", {"order_id": "ORD-20001", "customer_id": "CUST-1001"})
    )
    assert data["status"] == "shipped"
    assert data["items"] == ["Notebook (A5)", "Desk lamp"]


def test_order_status_hides_other_customers_orders(executor: ToolExecutor) -> None:
    wrong_owner = call(
        executor, "order_status", {"order_id": "ORD-20002", "customer_id": "CUST-1001"}
    )
    missing = call(executor, "order_status", {"order_id": "ORD-99999", "customer_id": "CUST-1001"})
    assert wrong_owner.error_type == missing.error_type == "tool_failure"
    assert wrong_owner.content == missing.content  # no way to tell "exists" from "not yours"


def test_order_status_requires_customer_id(executor: ToolExecutor) -> None:
    result = call(executor, "order_status", {"order_id": "ORD-20001"})
    assert result.error_type == "invalid_arguments"


def test_order_with_null_carrier(executor: ToolExecutor) -> None:
    data = result_of(
        call(executor, "order_status", {"order_id": "ORD-20002", "customer_id": "CUST-1002"})
    )
    assert data["carrier"] is None


# --- invoice calculator -----------------------------------------------------------------------


def invoice(executor: ToolExecutor, **overrides: object) -> ToolResult:
    args: dict[str, object] = {
        "items": [
            {"description": "Chair", "quantity": 3, "unit_price": "49.99"},
            {"description": "Desk", "quantity": 1, "unit_price": "199.00"},
        ],
        "tax_rate_percent": "8.25",
    }
    args.update(overrides)
    return call(executor, "invoice_calculator", args)


def test_invoice_math_is_exact(executor: ToolExecutor) -> None:
    data = result_of(invoice(executor))
    # 3 x 49.99 + 199.00 = 348.97; tax 8.25% = 28.7900... -> 28.79; total 377.76
    assert (data["subtotal"], data["tax"], data["total"]) == ("348.97", "28.79", "377.76")
    assert data["currency"] == "USD"


def test_invoice_rounds_half_up(executor: ToolExecutor) -> None:
    data = result_of(
        invoice(
            executor,
            items=[{"description": "x", "quantity": 1, "unit_price": "0.50"}],
            tax_rate_percent="1",
        )
    )
    assert data["tax"] == "0.01"  # 0.005 rounds half up, not to even


def test_invoice_float_inputs_from_json_do_not_drift(executor: ToolExecutor) -> None:
    data = result_of(
        invoice(
            executor,
            items=[{"description": "x", "quantity": 3, "unit_price": 0.1}],
            tax_rate_percent=0,
        )
    )
    assert data["total"] == "0.30"


@pytest.mark.parametrize(
    "overrides",
    [
        {"items": []},
        {"items": [{"description": "x", "quantity": 0, "unit_price": 1}]},
        {"items": [{"description": "x", "quantity": -2, "unit_price": 1}]},
        {"items": [{"description": "x", "quantity": 1, "unit_price": -1}]},
        {"items": [{"description": "x", "quantity": 1, "unit_price": "1.234"}]},
        {"items": [{"description": "x", "quantity": 10**9, "unit_price": 1}]},
        {"items": [{"description": "x", "quantity": 1, "unit_price": 1}] * 51},
        {"tax_rate_percent": 150},
        {"tax_rate_percent": -1},
        {"currency": "BTC"},
        {"tax_rate_percent": "NaN"},
    ],
)
def test_invoice_rejects_out_of_range_input(
    executor: ToolExecutor, overrides: dict[str, object]
) -> None:
    assert invoice(executor, **overrides).error_type == "invalid_arguments"


# --- demos -------------------------------------------------------------------------------------


@pytest.mark.parametrize("module", [customer_lookup, order_status, invoice_calculator])
def test_offline_demo_runs_without_credentials(
    module: object, capsys: pytest.CaptureFixture[str]
) -> None:
    assert module.main([]) == 0  # type: ignore[attr-defined]
    out = capsys.readouterr().out
    assert "Offline demo" in out
    assert "ok=True" in out


def test_live_demo_without_key_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        customer_lookup.main(["--provider", "openai"])
    assert info.value.code != 0
    assert "OPENAI_API_KEY" in capsys.readouterr().err


# --- live path (provider mocked at the HTTP layer) ---------------------------------------------


def test_live_demo_runs_the_loop_against_a_mocked_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], make_openai: object
) -> None:
    from fc_helpers import Script, fn_call_item, message_item, responses_body
    from llm_apis.openai_client import OpenAIClient

    script = Script(
        responses_body(fn_call_item("call_1", "customer_lookup", '{"customer_id": "CUST-1002"}')),
        responses_body(message_item("Ben Sample is a silver customer.")),
    )
    client = make_openai(script)  # type: ignore[operator]
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(OpenAIClient, "from_config", classmethod(lambda cls, config: client))
    assert customer_lookup.main(["--provider", "openai"]) == 0
    out = capsys.readouterr().out
    assert "customer_lookup" in out
    assert "Ben Sample is a silver customer." in out
    assert "test-key-not-real" not in out


def test_live_demo_reports_loop_limits_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], make_openai: object
) -> None:
    from fc_helpers import Script, fn_call_item, responses_body
    from llm_apis.openai_client import OpenAIClient

    call = fn_call_item("c", "customer_lookup", '{"customer_id": "CUST-1002"}')
    client = make_openai(Script(*[responses_body(call)] * 3))  # type: ignore[operator]
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setattr(OpenAIClient, "from_config", classmethod(lambda cls, config: client))
    with pytest.raises(SystemExit) as info:
        customer_lookup.main(["--provider", "openai", "--max-iterations", "2"])
    assert info.value.code != 0
    assert "MaxIterationsError" in capsys.readouterr().err
