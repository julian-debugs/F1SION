"""Pure, deterministic tests for app/ml/predictor.py."""
from __future__ import annotations

import math

import pytest

from app.ml.predictor import (
    F1_POINTS,
    _percentile,
    _points_for,
    _ranks,
    monte_carlo,
)

EXPECTED = {n: float(n) for n in range(1, 21)}  # 20 drivers, expected P1..P20


# --- _ranks ---------------------------------------------------------------
def test_ranks_empty():
    assert _ranks({}) == {}


def test_ranks_single_driver():
    assert _ranks({44: 3.2}) == {44: 0.0}


def test_ranks_best_zero_worst_one():
    r = _ranks({1: 10.0, 2: 5.0, 3: 7.5})
    assert r == {2: 0.0, 3: 0.5, 1: 1.0}


# --- _percentile ----------------------------------------------------------
def test_percentile_empty_and_single():
    assert _percentile([], 50) is None
    assert _percentile([7], 90) == 7.0


def test_percentile_interpolates():
    vals = [1, 2, 3, 4, 5]
    assert _percentile(vals, 0) == 1
    assert _percentile(vals, 50) == 3
    assert _percentile(vals, 100) == 5
    assert _percentile([1, 2], 50) == pytest.approx(1.5)


# --- _points_for ----------------------------------------------------------
def test_points_for():
    assert _points_for(1) == F1_POINTS[0] == 25
    assert _points_for(10) == F1_POINTS[9]
    assert _points_for(11) == 0
    assert _points_for(0) == 0
    assert _points_for(-3) == 0


# --- monte_carlo ----------------------------------------------------------
@pytest.fixture(scope="module")
def mc():
    return monte_carlo(EXPECTED, rain=False, runs=1000)


def test_monte_carlo_deterministic():
    a = monte_carlo(EXPECTED, rain=False, runs=300)
    b = monte_carlo(EXPECTED, rain=False, runs=300)
    assert a == b


def test_monte_carlo_probabilities_in_range(mc):
    for r in mc.values():
        for k in ("p_win", "p_podium", "p_points", "p_dnf"):
            assert 0.0 <= r[k] <= 1.0
        assert r["expected_points"] >= 0.0


def test_monte_carlo_aggregate_sums(mc):
    n_dnf = sum(r["p_dnf"] for r in mc.values())
    # Every race has exactly one winner unless all drivers DNF (practically never).
    assert sum(r["p_win"] for r in mc.values()) == pytest.approx(1.0, abs=1e-9)
    assert sum(r["p_podium"] for r in mc.values()) == pytest.approx(3.0, abs=1e-9)
    # Points: ~10 scoring places minus DNFs of drivers who would have scored.
    pts = sum(r["p_points"] for r in mc.values())
    assert 8.0 < pts <= 10.0
    assert 0.0 < n_dnf < len(mc)


def test_monte_carlo_histogram_sums_to_one_minus_dnf(mc):
    for r in mc.values():
        h = r["position_histogram"]
        assert len(h) == len(EXPECTED)
        assert math.isclose(sum(h), 1.0 - r["p_dnf"], abs_tol=1e-9)
        assert all(x >= 0 for x in h)


def test_monte_carlo_percentiles_monotonic(mc):
    for r in mc.values():
        p = r["position_percentiles"]
        vals = [p[k] for k in ("p10", "p25", "p50", "p75", "p90")]
        assert None not in vals
        assert vals == sorted(vals)


def test_monte_carlo_favourite_beats_backmarker(mc):
    assert mc[1]["p_win"] > mc[20]["p_win"]
    assert mc[1]["expected_points"] > mc[20]["expected_points"]


def test_monte_carlo_custom_dnf_rate_all_dnf():
    res = monte_carlo({1: 1.0, 2: 2.0}, rain=True, runs=200, dnf_rates={1: 1.0, 2: 1.0})
    for r in res.values():
        assert r["p_dnf"] == 1.0
        assert r["position_percentiles"]["p50"] is None
        assert sum(r["position_histogram"]) == 0.0


def test_monte_carlo_histogram_sized_to_field_larger_than_20():
    field = {n: float(n) for n in range(1, 23)}  # 22-car grid (2026+)
    res = monte_carlo(field, rain=False, runs=500, dnf_rates={n: 0.1 for n in field})
    for r in res.values():
        assert len(r["position_histogram"]) == 22
        assert sum(r["position_histogram"]) == pytest.approx(1.0 - r["p_dnf"], abs=1e-9)
    assert any(r["position_histogram"][21] > 0 for r in res.values())  # P22 is represented
