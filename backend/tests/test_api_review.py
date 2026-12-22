"""Offline tests for GET /api/review/season."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml import review

METRICS = {"spearman": 0.7, "mae_rank": 3.0, "top3": 0.66}


def _driver(n: int, acronym: str, rank: int, actual: dict[str, Any]) -> dict[str, Any]:
    return {
        "driver_number": n, "name_acronym": acronym, "full_name": None, "team_name": "T",
        "team_colour": "#112233", "grid_position": rank, "predicted_rank": rank, "baseline_rank": rank,
        "p_win": 0.5, "p_podium": 0.8, "p_points": 0.9, "actual": actual,
    }


def _artifact() -> dict[str, Any]:
    drivers = [
        _driver(1, "AAA", 1, {"position": 1, "status": "classified", "laps": 50}),
        _driver(2, "BBB", 2, {"position": None, "status": "not_classified", "laps": 12}),
    ]
    return {
        "year": 2026, "generated_at": "2026-12-22T10:00:00+00:00", "data_fetched_at": "2026-12-09T10:00:00+00:00",
        "protocol": {"trained_on": [2023, 2024, 2025], "feature_set": "no_rain", "blend": {"model": 0.7, "baseline": 0.3},
                     "simulations": 4000, "grid": "official starting grid", "reproduces_eval_report": True},
        "skipped": [{"circuit": "Sakhir", "date": "2026-04-12T15:00:00+00:00", "reason": "cancelled"}],
        "summary": {"races": 1, "winner_races": 1, "metrics": {"blend": METRICS}, "winner_hits": {"blend": 1, "baseline": 1, "grid_p1": 1},
                    "biggest_misses": [], "drivers": []},
        "races": [{"round": 1, "circuit": "Melbourne", "country": "Australia", "date": "2026-03-08T04:00:00+00:00",
                   "rain": False, "grid_source": "starting_grid", "grid_provisional": False,
                   "metrics": {"blend": METRICS, "baseline": METRICS, "naive": METRICS}, "drivers": drivers}],
    }


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(review, "ARTIFACT_DIR", tmp_path)
    return tmp_path


def test_missing_artifact_is_404_and_names_the_script(artifact_dir: Path) -> None:
    res = TestClient(app).get("/api/review/season?year=2026")
    assert res.status_code == 404
    assert "scripts/season_review.py --year 2026" in res.json()["detail"]


def test_review_keeps_retirements_unclassified(artifact_dir: Path) -> None:
    (artifact_dir / "season_review_2026.json").write_text(json.dumps(_artifact()))
    body = TestClient(app).get("/api/review/season?year=2026").json()
    unclassified = body["races"][0]["drivers"][1]["actual"]
    assert unclassified == {"position": None, "status": "not_classified", "laps": 12}
    assert body["skipped"][0]["reason"] == "cancelled"


def test_year_is_validated_before_it_reaches_the_file_name(artifact_dir: Path) -> None:
    assert TestClient(app).get("/api/review/season?year=../../etc").status_code == 422
