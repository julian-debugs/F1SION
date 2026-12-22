"""Offline tests for the season backtest helpers (scripts/season_review.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from season_review import build_race, official_result, ranks, summarise  # noqa: E402


def test_official_result_never_places_a_retirement() -> None:
    assert official_result({"position": 3, "number_of_laps": 50}) == {"position": 3, "status": "classified", "laps": 50}
    assert official_result({"position": None, "number_of_laps": 12}) == {"position": None, "status": "not_classified", "laps": 12}
    assert official_result({"position": None, "dns": True})["status"] == "dns"
    assert official_result({"position": 5, "dsq": True})["status"] == "dsq"
    assert official_result(None)["status"] == "no_result"


def test_ranks_break_ties_by_driver_number() -> None:
    assert ranks({7: 2.0, 3: 2.0, 9: 1.0}) == {9: 1, 3: 2, 7: 3}


def _payload(n: int, ml: float, base: float) -> dict:
    return {"explanation": {"ml_position": ml, "raw_baseline_position": base}, "p_win": 0.1, "p_podium": 0.2, "p_points": 0.3}


def _race(results: list[dict]) -> dict:
    drivers = [{"driver_number": n, "name_acronym": f"D{n}", "full_name": None, "team_name": "T", "team_colour": "#000000", "grid_position": n} for n in (1, 2, 3)]
    return {"round": 1, "circuit": "X", "date": "2026-01-01", "context": {"country": "Y"}, "drivers": drivers, "results": results}


METRICS = {m: {"spearman_classified": 0.5, "mae_rank_classified": 1.0, "top3_classified": 1.0} for m in ("blend", "baseline", "naive")}


def test_build_race_keeps_official_results_apart_from_predictions() -> None:
    payloads = {1: _payload(1, 1, 1), 2: _payload(2, 2, 2), 3: _payload(3, 3, 3)}
    race = build_race(
        _race([{"driver_number": 1, "position": 1}, {"driver_number": 2, "position": None, "number_of_laps": 4}, {"driver_number": 3, "position": 2}]),
        payloads, payloads, METRICS,
    )
    by_acronym = {d["name_acronym"]: d for d in race["drivers"]}
    assert by_acronym["D2"]["actual"] == {"position": None, "status": "not_classified", "laps": 4}
    assert by_acronym["D3"]["predicted_rank"] == 3 and by_acronym["D3"]["actual"]["position"] == 2
    assert race["metrics"]["blend"]["spearman"] == 0.5


def test_build_race_refuses_a_classified_driver_without_prediction() -> None:
    payloads = {1: _payload(1, 1, 1), 2: _payload(2, 2, 2)}
    with pytest.raises(SystemExit):
        build_race(_race([{"driver_number": 3, "position": 1}]), payloads, payloads, METRICS)


def test_summary_compares_with_the_order_among_classified_drivers() -> None:
    payloads = {1: _payload(1, 1, 1), 2: _payload(2, 2, 2), 3: _payload(3, 3, 3)}
    # D1 retires: D2 and D3 move up, which must not count as outperforming the model
    race = build_race(
        _race([{"driver_number": 1, "position": None}, {"driver_number": 2, "position": 1}, {"driver_number": 3, "position": 2}]),
        payloads, payloads, METRICS,
    )
    summary = summarise([race])
    assert summary["winner_races"] == 1
    assert summary["winner_hits"] == {"blend": 0, "baseline": 0, "grid_p1": 0}
    assert {m["name_acronym"]: m["error"] for m in summary["biggest_misses"]} == {"D2": 0, "D3": 0}
    assert summary["drivers"] == []  # fewer than five classified races
