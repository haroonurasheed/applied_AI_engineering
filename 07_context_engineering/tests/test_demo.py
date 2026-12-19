"""Tests for the offline demo."""

import pytest
from context_eng.examples import context_demo


def test_demo_runs_and_shows_the_strategies(capsys: pytest.CaptureFixture[str]) -> None:
    assert context_demo.main() == 0
    out = capsys.readouterr().out
    assert "no management" in out
    assert "truncation only" in out
    assert "summary + truncation" in out
    assert "changed parts: ['system']" in out
    assert "cache breakpoint set: True" in out
