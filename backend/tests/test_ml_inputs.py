"""Offline tests for ``explanation.ml_inputs``: per-driver lineage of exactly
what the XGBoost model saw, with imputation made visible. No network, no
pickle: ``load_model`` is monkeypatched with an in-memory stub bundle."""
from __future__ import annotations

from typing import Any, Optional

import pytest

from app.ml import predictor
from app.ml.predictor import FEATURE_MEDIANS, ML_FEATURES, _ml_row, predict_race

FEATURES_USED = [f for f in ML_FEATURES if f != "rain"]  # shipped subset: no rain


class _StubModel:
    """Returns one float per row (otherwise ml_scores reports unusable)."""

    def predict(self, rows: list[list[float]]) -> list[float]:
        return [float(i + 1) for i in range(len(rows))]


def _bundle(medians: Optional[dict[str, Any]], feature_names: list[str] = FEATURES_USED) -> dict[str, Any]:
    bundle: dict[str, Any] = {"model": _StubModel(), "feature_names": list(feature_names)}
    if medians is not None:
        bundle["feature_medians"] = medians
    return bundle


def _drivers() -> list[dict[str, Any]]:
    return [
        {  # pole sitter: quali_delta 0.0 and track_races 0 are real values
            "driver_number": 1, "grid_position": 1, "quali_delta": 0.0, "practice_delta": 0.1,
            "long_run_delta": 0.0, "track_races": 0, "track_avg_finish": None, "track_best": None,
            "form_avg_finish": 2.0,
        },
        {  # rookie with missing pace and history
            "driver_number": 44, "grid_position": 2, "quali_delta": None, "practice_delta": 0.3,
            "long_run_delta": None, "track_races": 2, "track_avg_finish": 4.5, "track_best": 3,
            "form_avg_finish": None,
        },
    ]


def _features(rain: bool = False) -> dict[str, Any]:
    return {"context": {"rain": rain}, "drivers": _drivers()}


async def _predict(monkeypatch: pytest.MonkeyPatch, bundle: Optional[dict[str, Any]], rain: bool = False) -> dict[str, Any]:
    monkeypatch.setattr(predictor, "load_model", lambda: bundle)
    return await predict_race(_features(rain))


def _inputs(result: dict[str, Any], driver: int) -> dict[str, dict[str, Any]]:
    pred = next(p for p in result["predictions"] if p["driver_number"] == driver)
    entries = pred["explanation"]["ml_inputs"]
    assert [e["feature"] for e in entries] == ML_FEATURES
    return {e["feature"]: e for e in entries}


MEDIANS = {"quali_delta": 0.42, "long_run_delta": 0.55, "form_avg_finish": 9.5,
           "track_avg_finish": 10.5, "track_best": 7.0}


async def test_missing_value_imputed_with_training_median(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS))
    assert result["context"]["engine"]["ml_used"] is True
    q = _inputs(result, 44)["quali_delta"]
    assert q["value"] is None
    assert q["model_input"] == 0.42
    assert q["imputed"] is True and q["fill"] == "training_median"
    assert q["label"] == "Qualifying pace"
    assert q["source"] == predictor.ML_FEATURE_SOURCES["quali_delta"]


async def test_bundle_without_medians_uses_fallback_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(None))
    assert result["context"]["engine"]["ml_used"] is True
    q = _inputs(result, 44)["quali_delta"]
    assert q["imputed"] is True and q["fill"] == "fallback_constant"
    assert q["model_input"] == FEATURE_MEDIANS["quali_delta"]


async def test_median_key_with_none_value_is_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle({"quali_delta": None}))
    q = _inputs(result, 44)["quali_delta"]
    assert q["fill"] == "fallback_constant"
    assert q["model_input"] == FEATURE_MEDIANS["quali_delta"]


async def test_present_values_not_imputed_including_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS))
    pole = _inputs(result, 1)
    for name in ("quali_delta", "track_races", "grid_position", "form_avg_finish"):
        assert pole[name]["imputed"] is False and pole[name]["fill"] is None
        assert pole[name]["value"] == pole[name]["model_input"]
    assert pole["quali_delta"]["value"] == 0.0
    assert pole["track_races"]["value"] == 0.0


@pytest.mark.parametrize("rain", [False, True])
async def test_rain_never_imputed(monkeypatch: pytest.MonkeyPatch, rain: bool) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS, ML_FEATURES), rain=rain)
    for driver in (1, 44):
        r = _inputs(result, driver)["rain"]
        flag = 1.0 if rain else 0.0
        assert r["value"] == flag and r["model_input"] == flag
        assert r["imputed"] is False and r["fill"] is None
        assert r["used_by_model"] is True


async def test_feature_outside_bundle_not_used_by_model(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS, ["grid_position", "quali_delta"]))
    entries = _inputs(result, 1)
    assert entries["grid_position"]["used_by_model"] is True
    assert entries["quali_delta"]["used_by_model"] is True
    assert entries["rain"]["used_by_model"] is False
    assert entries["track_best"]["used_by_model"] is False


async def test_no_model_means_no_ml_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, None)
    assert result["context"]["engine"]["ml_used"] is False
    assert all(p["explanation"]["ml_inputs"] is None for p in result["predictions"])


async def test_unusable_model_means_no_ml_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS, ["grid_position", "car_mass"]))
    assert result["context"]["engine"]["ml_used"] is False
    assert all(p["explanation"]["ml_inputs"] is None for p in result["predictions"])


@pytest.mark.parametrize("medians", [MEDIANS, None])
@pytest.mark.parametrize("rain", [False, True])
async def test_model_input_matches_ml_row(monkeypatch: pytest.MonkeyPatch, medians: Optional[dict], rain: bool) -> None:
    result = await _predict(monkeypatch, _bundle(medians), rain=rain)
    for d in _drivers():
        entries = next(p for p in result["predictions"] if p["driver_number"] == d["driver_number"])[
            "explanation"
        ]["ml_inputs"]
        assert [e["model_input"] for e in entries] == _ml_row(d, rain, medians)


async def test_lineage_does_not_change_prediction_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    result = await _predict(monkeypatch, _bundle(MEDIANS))
    for p in result["predictions"]:
        exp = p["explanation"]
        blended = 0.7 * exp["ml_position"] + 0.3 * exp["raw_baseline_position"]
        assert p["predicted_position"] == round(blended, 1)
    assert result["context"]["engine"]["seed"] == predictor.MONTE_CARLO_SEED
    assert result["context"]["engine"]["blend"] == {"ml": 0.7, "baseline": 0.3}


def test_labels_and_sources_cover_every_feature() -> None:
    assert set(predictor.ML_FEATURE_LABELS) == set(ML_FEATURES)
    assert set(predictor.ML_FEATURE_SOURCES) == set(ML_FEATURES)
    assert "never the race" in predictor.ML_FEATURE_SOURCES["rain"]
