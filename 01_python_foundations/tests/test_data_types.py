"""Tests for 01_variables_and_data_types.py."""

import math
from decimal import Decimal

import pytest


@pytest.fixture
def dt(load_example):
    return load_example("01_variables_and_data_types.py")


def test_cosine_similarity_known_values(dt):
    assert dt.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert dt.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert dt.cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert dt.cosine_similarity([3, 4], [6, 8]) == pytest.approx(1.0)  # magnitude-invariant


def test_cosine_similarity_rejects_bad_input(dt):
    with pytest.raises(ValueError, match="mismatch"):
        dt.cosine_similarity([1, 2], [1])
    with pytest.raises(ValueError, match="zero"):
        dt.cosine_similarity([0, 0], [1, 1])


def test_estimate_cost_is_exact_decimal(dt):
    cost = dt.estimate_cost_usd(
        1_000, 500, input_usd_per_million=Decimal("3"), output_usd_per_million=Decimal("15")
    )
    assert cost == Decimal("0.0105")


def test_estimate_cost_zero_and_negative(dt):
    price = Decimal("1")
    assert (
        dt.estimate_cost_usd(0, 0, input_usd_per_million=price, output_usd_per_million=price) == 0
    )
    with pytest.raises(ValueError):
        dt.estimate_cost_usd(-1, 0, input_usd_per_million=price, output_usd_per_million=price)


def test_python_semantics_documented_in_the_example():
    assert 0.1 + 0.2 != 0.3
    assert math.isclose(0.1 + 0.2, 0.3)
    assert -7 // 2 == -4  # floors; PHP intdiv(-7, 2) is -3
    assert bool("0") is True  # truthy in Python, falsy in PHP
    assert bool([]) is False
    assert isinstance(True, int)
