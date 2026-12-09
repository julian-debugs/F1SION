"""Offline end-to-end checks of ``predict_race`` on real cached feature bundles.

Uses the gitignored model artifact (``app/ml/artifacts/race_model.pkl``) and the
cached ML dataset (``cache/ml/races_<year>.json``). Both are local-only, so every
test skips cleanly on a fresh clone. Nothing is written to disk and no network
is used (the autouse conftest fixture blocks httpx).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.ml import predictor
from app.models.schemas import RacePredictionResponse

BACKEND = Path(__file__).resolve().parent.parent
ML_CACHE = BACKEND / "cache" / "ml"
ARTIFACT = predictor.ARTIFACT_PATH  # captured at import, before any monkeypatching
SEASONS = (2025, 2026)
SAMPLE_SIZE = 10


def _load_bundles() -> list[dict[str, Any]]:
    bundles: list[dict[str, Any]] = []
    for year in SEASONS:
        path = ML_CACHE / f"races_{year}.json"
        if not path.exists():
            continue
        try:
            bundles.extend(json.loads(path.read_text())["races"])
        except (OSError, ValueError, KeyError):
            continue
    return [b for b in bundles if b.get("drivers") and b.get("context")]


def _sample(bundles: list[dict[str, Any]], n: int = SAMPLE_SIZE) -> list[dict[str, Any]]:
    """Deterministic, evenly spaced sample across the available races."""
    if len(bundles) <= n:
        return bundles
    idx = np.linspace(0, len(bundles) - 1, n).round().astype(int)
    return [bundles[i] for i in sorted(set(idx.tolist()))]


@pytest.fixture(scope="module")
def bundles() -> list[dict[str, Any]]:
    data = _load_bundles()
    if not data:
        pytest.skip("cached ML dataset (backend/cache/ml/races_*.json) not available")
    return data


@pytest.fixture
def need_artifact() -> None:
    if not ARTIFACT.exists():
        pytest.skip("local model artifact race_model.pkl not available")
    if predictor.load_model() is None:
        pytest.skip("race_model.pkl present but rejected by load_model (version mismatch?)")


def _features(bundle: dict[str, Any]) -> dict[str, Any]:
    # Only what the live pipeline hands to predict_race (no actual results).
    return {"context": dict(bundle["context"]), "drivers": [dict(d) for d in bundle["drivers"]]}


def _walk_finite(obj: Any, where: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"non-finite float at {where}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_finite(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk_finite(v, f"{where}[{i}]")


def _rank(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = arr.argsort(kind="mergesort")
    ranks = np.empty(len(arr))
    ranks[order] = np.arange(len(arr), dtype=float)
    for v in np.unique(arr):  # average ranks for ties
        mask = arr == v
        ranks[mask] = ranks[mask].mean()
    return ranks


def _spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def _validate(resp: RacePredictionResponse, *, ml_expected: bool) -> None:
    ctx = resp.context
    engine = ctx.engine or {}
    assert engine["ml_used"] is ml_expected
    if ml_expected:
        assert ctx.model_source == "xgboost + baseline blend"
        assert engine["model_source"] == "xgboost + baseline blend"
        assert engine["blend"] == {"ml": 0.7, "baseline": 0.3}
        assert engine["blend"]["ml"] == predictor.BLEND_ML_WEIGHT
    else:
        assert ctx.model_source == "deterministic baseline"
        assert engine["blend"] is None
    assert ctx.grid_provisional is not None
    # grid_source is None only when no grid is known at all
    assert ctx.grid_source is None or isinstance(ctx.grid_source, str)

    preds = resp.predictions
    n = len(preds)
    assert n > 0
    tol = 1e-9  # Monte-Carlo tallies are exact counts / runs, so sums are exact
    # Sums are only exactly 1/3/10 when enough drivers finish in every run.
    sum_win = sum(p["p_win"] for p in preds)
    sum_pod = sum(p["p_podium"] for p in preds)
    sum_pts = sum(p["p_points"] for p in preds)
    # Each run classifies >= 1 / 3 / 10 drivers unless nearly everyone DNFs
    # (negligible); allow a DNF-aware slack of a handful of runs.
    slack = 5.0 / predictor.MONTE_CARLO_RUNS
    assert abs(sum_win - 1.0) <= slack + tol, f"sum p_win={sum_win}"
    assert abs(sum_pod - min(3, n)) <= 3 * slack + tol, f"sum p_podium={sum_pod}"
    assert abs(sum_pts - min(10, n)) <= 10 * slack + tol, f"sum p_points={sum_pts}"

    positions = [p["predicted_position"] for p in preds]
    assert positions == sorted(positions), "predictions not ordered by expected finish"

    for p in preds:
        for key in ("p_win", "p_podium", "p_points", "dnf_risk"):
            assert 0.0 <= p[key] <= 1.0, (p["driver_number"], key, p[key])
        assert p["p_win"] <= p["p_podium"] + tol <= p["p_points"] + 2 * tol
        sim = p["explanation"]["sim"]
        assert 0.0 <= sim["p_dnf"] <= 1.0
        hist = sim["histogram"]
        assert all(0.0 <= h <= 1.0 for h in hist)
        # One bin per grid slot of this field (P1..Pn, 22 cars from 2026), so
        # the classified share plus the DNF share is exactly 1 for every n.
        assert len(hist) == n
        assert sum(hist) == pytest.approx(1.0 - sim["p_dnf"], abs=1e-9)
        pct = [sim["percentiles"][k] for k in ("p10", "p25", "p50", "p75", "p90")]
        if all(v is not None for v in pct):
            assert pct == sorted(pct), f"percentiles not monotonic: {pct}"
            assert 1.0 <= pct[0] and pct[-1] <= n
        assert p["explanation"]["basis"] == ("blend" if ml_expected else "baseline")
        assert (p["explanation"]["ml_position"] is not None) is ml_expected

    _walk_finite(resp.model_dump())
    # JSON-serialisable with strict float handling (no NaN/inf literals).
    json.dumps(resp.model_dump(), allow_nan=False)


async def _run(bundle: dict[str, Any]) -> RacePredictionResponse:
    return RacePredictionResponse(**await predictor.predict_race(_features(bundle)))


async def test_ml_blend_valid_on_real_bundles(bundles: list[dict[str, Any]], need_artifact: None) -> None:
    for b in _sample(bundles):
        resp = await _run(b)
        _validate(resp, ml_expected=True)


async def test_ml_blend_is_deterministic(bundles: list[dict[str, Any]], need_artifact: None) -> None:
    for b in _sample(bundles, 3):
        a = (await _run(b)).model_dump()
        c = (await _run(b)).model_dump()
        assert a == c


async def test_ml_blend_correlates_with_grid(bundles: list[dict[str, Any]], need_artifact: None) -> None:
    rhos = []
    for b in _sample(bundles):
        resp = await _run(b)
        pairs = [
            (p["predicted_position"], p["grid_position"])
            for p in resp.predictions
            if p.get("grid_position") is not None
        ]
        if len(pairs) < 10:
            continue
        rhos.append(_spearman([a for a, _ in pairs], [g for _, g in pairs]))
    assert rhos, "no race with a usable grid in the sample"
    assert float(np.mean(rhos)) > 0.3, f"mean Spearman {np.mean(rhos):.3f}, per race {rhos}"
    assert min(rhos) > 0.0, f"a race anti-correlates with the grid: {rhos}"


async def test_baseline_fallback_when_artifact_hidden(
    bundles: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", tmp_path / "missing" / "race_model.pkl")
    assert predictor.load_model() is None
    for b in _sample(bundles):
        resp = await _run(b)
        _validate(resp, ml_expected=False)
    # deterministic too
    b = _sample(bundles, 1)[0]
    assert (await _run(b)).model_dump() == (await _run(b)).model_dump()


async def test_baseline_fallback_when_load_model_returns_none(
    bundles: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(predictor, "load_model", lambda: None)
    resp = await _run(_sample(bundles, 1)[0])
    _validate(resp, ml_expected=False)


async def test_corrupt_artifact_falls_back_to_baseline(
    bundles: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad = tmp_path / "race_model.pkl"
    bad.write_bytes(b"not a pickle")
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", bad)
    resp = await _run(_sample(bundles, 1)[0])
    _validate(resp, ml_expected=False)
