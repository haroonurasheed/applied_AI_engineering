"""Tests for the offline demo and the toolkit's own safety properties."""

import pytest
from reliability.examples import reliability_demo


def test_demo_runs_offline_and_masks_secrets(
    capsys: pytest.CaptureFixture[str], restore_root_logger: None
) -> None:
    assert reliability_demo.main() == 0
    out = capsys.readouterr().out
    assert "waited [2.0, 2.0]" in out
    assert "state after 2 failures = open" in out
    assert "call rejected immediately" in out
    assert '"api_key": "[REDACTED]"' in out
    assert "xxxxxxxx" not in out
    assert "regressions vs baseline: ['refund-time']" in out
