"""Offline tests for the ML pipeline: point-in-time weather, grid lineage,
training targets (DNF/DNS/DSQ), single-source imputation, evaluation
metrics and the artifact bundle round-trip. No network access."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest

from app.ml import predictor
from app.ml.features import FEATURE_SCHEMA_VERSION, build_weekend_features, driver_identity, select_grid_source
from app.ml.predictor import FEATURE_MEDIANS, ML_FEATURES, _ml_row, impute_value, load_model, ml_scores
from app.ml.training import (
    average_ranks,
    brier,
    finishing_targets,
    fit_model,
    make_bundle,
    model_matrix,
    race_examples,
    excluded_counts,
    race_metrics,
    reliability,
    ship_decision,
    spearman,
    top_k_overlap,
    training_medians,
)
from tests.test_features import FakeOpenF1Client, _laps, _normal_weekend, _results

DRY = [{"air_temperature": 20.0, "track_temperature": 30.0, "rainfall": 0}] * 4
WET = [{"air_temperature": 14.0, "track_temperature": 16.0, "rainfall": 1}] * 4


def _weekend_client(weather: dict[int, list[dict]], **kw: Any) -> tuple[FakeOpenF1Client, list[dict]]:
    sessions = _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
    client = FakeOpenF1Client(
        sessions,
        results={103: _results([1, 4, 16])},
        laps={103: _laps({1: 80.0, 4: 80.2, 16: 80.4})},
        weather=weather,
        **kw,
    )
    return client, sessions


# --------------------------------------------------------------------------
# Rain / weather is pre-race only
# --------------------------------------------------------------------------

async def test_rain_ignores_wet_race_session_weather() -> None:
    client, sessions = _weekend_client({100: DRY, 101: DRY, 102: DRY, 103: DRY, 104: WET})

    bundle = await build_weekend_features(client, sessions[4])

    ctx = bundle["context"]
    assert ctx["rain"] is False
    assert ("weather", 104) not in client.calls
    assert ctx["weather_sessions"] == ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]
    assert ctx["weather_samples"] == 16
    assert ctx["air_temp"] == 20.0  # race-day temperatures are not mixed in


async def test_rain_true_when_pre_race_session_wet() -> None:
    client, sessions = _weekend_client({100: DRY, 101: DRY, 102: DRY, 103: WET, 104: DRY})

    bundle = await build_weekend_features(client, sessions[4])

    assert bundle["context"]["rain"] is True


# --------------------------------------------------------------------------
# Grid lineage: official starting grid preferred, then quali classification
# --------------------------------------------------------------------------

class GridClient(FakeOpenF1Client):
    def __init__(self, *args: Any, grid: list[dict], **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.grid = grid

    async def get(self, endpoint: str, params: dict | None = None) -> list[dict]:
        self.calls.append((endpoint, (params or {}).get("session_key")))
        return self.grid if endpoint == "starting_grid" else []


async def test_grid_uses_full_starting_grid_with_penalties() -> None:
    sessions = _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
    # VER qualified P1 but takes a grid drop to P3.
    client = GridClient(
        sessions,
        results={103: _results([1, 4, 16])},
        laps={103: _laps({1: 80.0, 4: 80.2, 16: 80.4})},
        grid=[{"driver_number": 4, "position": 1}, {"driver_number": 16, "position": 2}, {"driver_number": 1, "position": 3}],
    )

    bundle = await build_weekend_features(client, sessions[4])
    by_n = {d["driver_number"]: d for d in bundle["drivers"]}

    assert ("starting_grid", 103) in client.calls  # keyed by the Qualifying session
    assert {n: d["grid_position"] for n, d in by_n.items()} == {4: 1, 16: 2, 1: 3}
    assert {d["data_quality"]["grid_source"] for d in by_n.values()} == {"starting_grid"}
    assert bundle["context"]["grid_source"] == "starting_grid"
    assert bundle["context"]["grid_provisional"] is False


async def test_partial_starting_grid_is_not_mixed_with_quali() -> None:
    """A grid missing a driver falls back as a WHOLE (no position collisions)."""
    sessions = _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
    client = GridClient(
        sessions,
        results={103: _results([1, 4, 16])},
        laps={103: _laps({1: 80.0, 4: 80.2, 16: 80.4})},
        grid=[{"driver_number": 4, "position": 1}, {"driver_number": 1, "position": 3}],
    )

    bundle = await build_weekend_features(client, sessions[4])
    grid = {d["driver_number"]: d["grid_position"] for d in bundle["drivers"]}

    assert grid == {1: 1, 4: 2, 16: 3}
    assert len(set(grid.values())) == len(grid)
    assert bundle["context"]["grid_source"] == "qualifying_result"
    assert bundle["context"]["grid_provisional"] is True


def test_select_grid_source_prefers_full_coverage_then_largest() -> None:
    field = {1, 4, 16}
    assert select_grid_source([("a", {1: 1, 4: 2}), ("b", {1: 2, 4: 1, 16: 3})], field) == ({1: 2, 4: 1, 16: 3}, "b")
    assert select_grid_source([("a", {1: 1}), ("b", {1: 1, 4: 2})], field) == ({1: 1, 4: 2}, "b")
    assert select_grid_source([("a", {})], field) == ({}, None)


async def test_grid_falls_back_without_generic_get() -> None:
    client, sessions = _weekend_client({})
    bundle = await build_weekend_features(client, sessions[4])
    by_n = {d["driver_number"]: d for d in bundle["drivers"]}
    assert by_n[1]["grid_position"] == 1
    assert by_n[1]["data_quality"]["grid_source"] == "qualifying_result"
    assert bundle["context"]["grid_provisional"] is True


# --------------------------------------------------------------------------
# Driver identity: numbers are reassigned between seasons
# --------------------------------------------------------------------------

class SeasonDriversClient(FakeOpenF1Client):
    """Fake whose drivers list depends on the session (numbers reassigned)."""

    def __init__(self, *args: Any, drivers_by_session: dict[int, list[dict]], **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.drivers_by_session = drivers_by_session

    async def get_drivers(self, session_key: int) -> list[dict[str, Any]]:
        self.calls.append(("drivers", session_key))
        return [dict(d) for d in self.drivers_by_session.get(session_key, [])]


def _drv(n: int, acr: str) -> dict[str, Any]:
    return {"driver_number": n, "name_acronym": acr, "full_name": acr, "team_name": "T", "team_colour": "FFFFFF"}


async def test_track_history_follows_identity_not_number() -> None:
    """#1 was VER (2025) and is NOR (2026); VER races as #3 in 2026."""
    sessions = _normal_weekend(2500, 10, 2025, "2025-03", "Melbourne") + _normal_weekend(2600, 20, 2026, "2026-03", "Melbourne")
    client = SeasonDriversClient(
        sessions,
        results={14: _results([1, 4, 16]), 23: _results([3, 1, 16])},  # 2025 race: #1 (VER) wins
        drivers_by_session={
            14: [_drv(1, "VER"), _drv(4, "NOR"), _drv(16, "LEC")],
            23: [_drv(1, "NOR"), _drv(3, "VER"), _drv(16, "LEC")],
        },
    )

    by_acr = {d["name_acronym"]: d for d in (await build_weekend_features(client, sessions[-1]))["drivers"]}

    assert by_acr["VER"]["driver_number"] == 3
    assert by_acr["VER"]["track_avg_finish"] == 1.0   # VER's own 2025 win
    assert by_acr["NOR"]["track_avg_finish"] == 2.0   # NOR's 2025 P2, not VER's win
    assert by_acr["LEC"]["track_avg_finish"] == 3.0


async def test_form_follows_identity_and_drops_unresolvable_numbers() -> None:
    sessions = _normal_weekend(2601, 30, 2026, "2026-03", "Melbourne") + _normal_weekend(2602, 40, 2026, "2026-04", "Suzuka")
    client = SeasonDriversClient(
        sessions,
        # #99 has no drivers-list entry for that session -> dropped, not guessed.
        results={34: _results([99, 1, 3], dnf=(3,)), 43: _results([1, 3, 16])},
        drivers_by_session={
            34: [_drv(1, "NOR"), _drv(3, "VER")],
            43: [_drv(1, "NOR"), _drv(3, "VER"), _drv(16, "LEC")],
        },
    )

    by_acr = {d["name_acronym"]: d for d in (await build_weekend_features(client, sessions[-1]))["drivers"]}

    assert by_acr["NOR"]["form_avg_finish"] == 2.0
    assert by_acr["VER"]["form_avg_finish"] is None
    assert by_acr["VER"]["dnf_rate"] == 1.0
    assert by_acr["LEC"]["form_avg_finish"] is None and by_acr["LEC"]["dnf_races"] == 0


# --------------------------------------------------------------------------
# Targets: every starter, DNF ordered last, DSQ excluded
# --------------------------------------------------------------------------

def test_finishing_targets_orders_non_classified_last() -> None:
    results = [
        {"driver_number": 1, "position": 1, "number_of_laps": 57},
        {"driver_number": 4, "position": 2, "number_of_laps": 57},
        {"driver_number": 55, "position": 3, "number_of_laps": 55, "dnf": True},  # classified DNF
        {"driver_number": 16, "position": None, "number_of_laps": 10, "dnf": True},
        {"driver_number": 44, "position": None, "number_of_laps": 40, "dnf": True},
        {"driver_number": 23, "position": None, "number_of_laps": 30},  # no flags, not classified
        {"driver_number": 18, "position": None, "number_of_laps": 0, "dns": True},
        {"driver_number": 81, "position": None, "number_of_laps": None, "dsq": True},
    ]

    t = finishing_targets(results)

    assert {n: v["target"] for n, v in t.items()} == {1: 1, 4: 2, 55: 3, 44: 4, 23: 5, 16: 6, 18: 7}
    assert 81 not in t  # DSQ excluded
    assert t[55]["classified"] is True
    assert [t[n]["classified"] for n in (44, 23, 16, 18)] == [False] * 4
    assert t[18]["status"] == "dns"


def test_race_examples_drop_drivers_without_target() -> None:
    race = {
        "context": {"rain": False},
        "drivers": [{"driver_number": 1}, {"driver_number": 4}, {"driver_number": 99}],
        "results": [
            {"driver_number": 1, "position": None, "number_of_laps": 3, "dnf": True},
            {"driver_number": 4, "position": 1},
        ],
    }
    ex = {e["driver_number"]: e for e in race_examples(race)}
    assert set(ex) == {1, 4}
    assert ex[1]["target"] == 2 and ex[1]["classified"] is False


# --------------------------------------------------------------------------
# Imputation: single source, training medians preferred, None preserved
# --------------------------------------------------------------------------

def test_imputation_single_source_and_bundle_medians() -> None:
    d = {name: None for name in ML_FEATURES}
    row = dict(zip(ML_FEATURES, _ml_row(d, rain=True)))
    for name, value in FEATURE_MEDIANS.items():
        assert row[name] == value
    assert row["rain"] == 1.0
    assert set(FEATURE_MEDIANS) == set(ML_FEATURES) - {"rain"}

    row2 = dict(zip(ML_FEATURES, _ml_row(d, rain=False, medians={"quali_delta": 0.42})))
    assert row2["quali_delta"] == 0.42
    assert row2["practice_delta"] == FEATURE_MEDIANS["practice_delta"]
    assert impute_value("unknown_feature") == predictor.DEFAULT_FILL
    assert d["quali_delta"] is None  # source dict untouched


class _RecordingModel:
    def __init__(self) -> None:
        self.rows: list[list[float]] = []

    def predict(self, rows: list[list[float]]) -> list[float]:
        self.rows = [list(r) for r in rows]
        return [float(i) for i in range(len(rows))]


def test_ml_scores_imputes_with_bundle_medians_and_respects_feature_order() -> None:
    model = _RecordingModel()
    bundle = {"model": model, "feature_names": ["quali_delta", "grid_position"], "feature_medians": {"quali_delta": 0.33}}
    drivers = [{"driver_number": 7, "grid_position": 5, "quali_delta": None}]

    scores, usable = ml_scores(bundle, drivers, rain=False)

    assert usable and set(scores) == {7}
    assert model.rows == [[0.33, 5.0]]  # bundle order, bundle median
    assert drivers[0]["quali_delta"] is None


def test_ml_scores_unknown_feature_is_unusable() -> None:
    bundle = {"model": _RecordingModel(), "feature_names": ["grid_position", "car_mass"]}
    assert ml_scores(bundle, [{"driver_number": 7, "grid_position": 1}], rain=False) == ({}, False)


def test_dns_rows_excluded_from_training_examples() -> None:
    race = {
        "context": {"rain": False},
        "drivers": [{"driver_number": 1}, {"driver_number": 4}, {"driver_number": 18}],
        "results": [
            {"driver_number": 1, "position": 1},
            {"driver_number": 4, "position": None, "number_of_laps": 3, "dnf": True},
            {"driver_number": 18, "position": None, "number_of_laps": 0, "dns": True},
        ],
    }
    assert [e["driver_number"] for e in race_examples(race)] == [1, 4]
    assert [e["status"] for e in race_examples(race, include_dns=True)][-1] == "dns"
    assert model_matrix([race], training_medians(race["drivers"]))[1] == [1.0, 2.0]
    assert excluded_counts(race["results"]) == {"dns": 1, "dsq": 0}


def test_training_medians_and_model_matrix_share_row_builder() -> None:
    drivers = [
        {"driver_number": 1, "quali_delta": 0.0, "grid_position": 1},
        {"driver_number": 2, "quali_delta": 1.0, "grid_position": 2},
        {"driver_number": 3, "quali_delta": None, "grid_position": 3},
    ]
    med = training_medians(drivers)
    assert med["quali_delta"] == 0.5
    assert med["form_avg_finish"] == FEATURE_MEDIANS["form_avg_finish"]  # never observed

    race = {"context": {"rain": True}, "drivers": drivers, "results": _results([1, 2, 3])}
    X, y = model_matrix([race], med)
    assert y == [1.0, 2.0, 3.0]
    assert X[2] == _ml_row(drivers[2], True, med)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def test_spearman_and_ranks() -> None:
    assert average_ranks([10, 20, 20, 30]) == [1.0, 2.5, 2.5, 4.0]
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    assert spearman([1], [1]) is None


def test_top_k_overlap() -> None:
    assert top_k_overlap([1, 2, 3, 4], [1, 2, 3, 4], 3) == 1.0
    assert top_k_overlap([4, 3, 2, 1], [1, 2, 3, 4], 3) == pytest.approx(2 / 3)
    assert top_k_overlap([1, 2], [1, 2], 3) is None


def test_brier_and_reliability() -> None:
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == 0.25
    assert brier([], []) is None
    table = reliability([0.01, 0.01, 0.6, 0.6], [0, 0, 1, 0])
    filled = [b for b in table if b["n"]]
    assert [(b["n"], b["mean_p"], b["observed"]) for b in filled] == [(2, 0.01, 0.0), (2, 0.6, 0.5)]


def test_race_metrics_all_vs_classified() -> None:
    examples = [
        {"driver_number": 1, "target": 1, "classified": True},
        {"driver_number": 2, "target": 2, "classified": True},
        {"driver_number": 3, "target": 3, "classified": True},
        {"driver_number": 4, "target": 4, "classified": False},
    ]
    perfect = race_metrics({1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}, examples)
    assert perfect["spearman_all"] == pytest.approx(1.0)
    assert perfect["mae_rank_all"] == 0.0
    assert perfect["n_all"] == 4 and perfect["n_classified"] == 3
    # The DNF driver predicted to win: hurts "all", not "classified".
    m = race_metrics({4: 0.5, 1: 1.0, 2: 2.0, 3: 3.0}, examples)
    assert m["spearman_classified"] == pytest.approx(1.0)
    assert m["spearman_all"] < 0.5
    assert m["top3_all"] == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# Artifact bundle round-trip
# --------------------------------------------------------------------------

SHIPPED = {
    "feature_schema_version": FEATURE_SCHEMA_VERSION,
    "cv_report": {"headline": {"verdict": "ship"}},
    "trained_at": "2026-12-09T00:00:00+00:00",
    "seasons": [2099],
}


def _shipped(**bundle: Any) -> dict[str, Any]:
    """Minimal bundle that passes load_model's provenance gate (test fixture)."""
    return {**SHIPPED, **bundle}


def test_bundle_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drivers = [
        {"driver_number": n, "grid_position": n, "quali_delta": 0.1 * n, "practice_delta": None,
         "long_run_delta": 0.05 * n, "track_races": 0, "track_avg_finish": None, "track_best": None,
         "form_avg_finish": float(n)}
        for n in range(1, 11)
    ]
    race = {"context": {"rain": False}, "drivers": drivers, "results": _results(list(range(1, 11)))}
    med = training_medians(drivers)
    X, y = model_matrix([race] * 3, med)
    params = {"max_depth": 2, "n_estimators": 5, "learning_rate": 0.3, "min_child_weight": 1}
    bundle = make_bundle(fit_model(X, y, params), med, params, extra=SHIPPED)

    path = tmp_path / "race_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)

    loaded = load_model()
    assert loaded is not None
    assert loaded["feature_names"] == ML_FEATURES
    assert loaded["feature_medians"] == med
    assert loaded["seasons"] == [2099]
    assert "xgboost" in loaded["versions"]
    scores, usable = ml_scores(loaded, drivers, rain=False)
    assert usable and len(scores) == 10
    assert scores[1] < scores[10]


def test_load_model_rejects_incomplete_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "race_model.pkl"
    with open(path, "wb") as f:
        pickle.dump({"model": None}, f)
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)
    assert load_model() is None
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", tmp_path / "missing.pkl")
    assert load_model() is None


def test_load_model_rejects_truncated_and_non_dict_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "race_model.pkl"
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)
    path.write_bytes(pickle.dumps({"model": 1, "feature_names": ["grid_position"]})[:10])
    with caplog.at_level("WARNING"):
        assert load_model() is None
    assert "corrupt" in caplog.text

    path.write_bytes(pickle.dumps(["not", "a", "dict"]))
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert load_model() is None
    assert "expected dict" in caplog.text

    path.write_bytes(pickle.dumps({"model": 1, "feature_names": ["car_mass"]}))
    assert load_model() is None
    path.write_bytes(pickle.dumps(_shipped(model=1, feature_names=["grid_position"], versions={"xgboost": "0.9"})))
    assert load_model() is None


def test_load_model_caches_by_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    path = tmp_path / "race_model.pkl"
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)
    path.write_bytes(pickle.dumps(_shipped(model="a", feature_names=["grid_position"])))
    first = load_model()
    assert first is load_model()  # cached object, no re-unpickling
    path.write_bytes(pickle.dumps(_shipped(model="b", feature_names=["grid_position"])))
    os.utime(path, ns=(10**18, 10**18))
    assert load_model()["model"] == "b"


# --------------------------------------------------------------------------
# Ship criterion v2
# --------------------------------------------------------------------------

def _season(blend_sp: float, base_sp: float, blend_mae: float, base_mae: float) -> dict:
    return {
        "blend": {"spearman_all": blend_sp, "mae_rank_all": blend_mae},
        "baseline": {"spearman_all": base_sp, "mae_rank_all": base_mae},
    }


GOOD_BRIER = {"blend": {"brier_win": 0.030, "brier_podium": 0.065}, "baseline": {"brier_win": 0.034, "brier_podium": 0.074}}


def test_ship_decision_requires_loso_majority_and_forward() -> None:
    loso = {2023: _season(0.70, 0.69, 3.1, 3.2), 2024: _season(0.75, 0.71, 2.9, 3.0),
            2025: _season(0.69, 0.70, 3.1, 3.2), 2026: _season(0.70, 0.69, 3.3, 3.4)}
    fwd = _season(0.70, 0.69, 3.1, 3.2)
    ok = ship_decision(loso, GOOD_BRIER, fwd, GOOD_BRIER)
    assert ok["ship"] is True and ok["loso_seasons_better_on_both"] == 3

    # Forward chaining worse on rank-MAE -> no ship even with a LOSO majority.
    assert ship_decision(loso, GOOD_BRIER, _season(0.70, 0.69, 3.3, 3.2), GOOD_BRIER)["ship"] is False
    # 2 of 4 seasons is not a strict majority.
    loso2 = {**loso, 2023: _season(0.60, 0.69, 3.1, 3.2)}
    assert ship_decision(loso2, GOOD_BRIER, fwd, GOOD_BRIER)["conditions"]["loso_majority_both_metrics"] is False
    # Missing forward results fail closed.
    assert ship_decision(loso, GOOD_BRIER, None, None)["ship"] is False


def test_ship_decision_brier_tolerance_and_none_means() -> None:
    loso = {2023: _season(0.70, 0.69, 3.1, 3.2)}
    fwd = _season(0.70, 0.69, 3.1, 3.2)
    within = {"blend": {"brier_win": 0.0346, "brier_podium": 0.0754}, "baseline": {"brier_win": 0.034, "brier_podium": 0.074}}
    beyond = {"blend": {"brier_win": 0.0348, "brier_podium": 0.074}, "baseline": {"brier_win": 0.034, "brier_podium": 0.074}}
    assert ship_decision(loso, within, fwd, within)["ship"] is True       # +1.8% / +1.9%
    assert ship_decision(loso, beyond, fwd, within)["ship"] is False      # win +2.35% in LOSO
    fwd_podium_bad = {"blend": {"brier_win": 0.1, "brier_podium": 0.0760}, "baseline": {"brier_win": 0.034, "brier_podium": 0.074}}
    assert ship_decision(loso, within, fwd, fwd_podium_bad)["conditions"]["forward_brier_podium_within_tolerance"] is False
    # Forward gate uses only P(podium) Brier, so a bad forward P(win) alone does not block.
    fwd_win_bad = {"blend": {"brier_win": 0.1, "brier_podium": 0.074}, "baseline": {"brier_win": 0.034, "brier_podium": 0.074}}
    assert ship_decision(loso, within, fwd, fwd_win_bad)["ship"] is True
    none_season = {2023: {"blend": {"spearman_all": None, "mae_rank_all": 3.0}, "baseline": {"spearman_all": 0.5, "mae_rank_all": 3.2}}}
    assert ship_decision(none_season, within, fwd, within)["ship"] is False


# --------------------------------------------------------------------------
# Fold hygiene: a poisoned held-out season never reaches training medians
# --------------------------------------------------------------------------

def _synthetic_race(season: int, rnd: int, offset: float) -> dict:
    drivers = [
        {"driver_number": n, "name_acronym": f"D{n}", "grid_position": n, "quali_delta": offset + 0.1 * n,
         "practice_delta": offset + 0.1 * n, "long_run_delta": None, "track_races": 0, "track_avg_finish": None,
         "track_best": None, "form_avg_finish": offset + n, "dnf_rate": 0.0, "dnf_races": 3, "data_quality": {}}
        for n in range(1, 9)
    ]
    return {"season": season, "round": rnd, "circuit": f"C{rnd}", "date": f"{season}-0{rnd}-01",
            "context": {"rain": False}, "drivers": drivers, "results": _results(list(range(1, 9)))}


async def test_poisoned_held_out_season_does_not_move_training_medians(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate_model.py"
    spec = importlib.util.spec_from_file_location("f1sion_evaluate_model", path)
    evaluate_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate_model)
    import app.ml.training as training

    monkeypatch.setattr(training, "PARAM_GRID", [{"max_depth": 2, "n_estimators": 5, "learning_rate": 0.3, "min_child_weight": 1}])
    train = {2023: [_synthetic_race(2023, 1, 0.0), _synthetic_race(2023, 2, 0.0)],
             2024: [_synthetic_race(2024, 1, 0.0)]}

    _, clean, _ = await evaluate_model._fold(train, [_synthetic_race(2025, 1, 0.0)])
    _, poisoned, _ = await evaluate_model._fold(train, [_synthetic_race(2025, 1, 1e6)])

    assert clean["feature_medians"] == poisoned["feature_medians"]
    assert poisoned["feature_medians"]["quali_delta"] < 1.0


# --------------------------------------------------------------------------
# Collector: 404 allow-list and swallowed-error counting
# --------------------------------------------------------------------------

def _load_ml_dataset():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "ml_dataset.py"
    spec = importlib.util.spec_from_file_location("f1sion_ml_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_collector_404_allow_list_and_error_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from app.data.openf1 import OpenF1Client

    ml_dataset = _load_ml_dataset()
    monkeypatch.setattr(ml_dataset, "MIN_INTERVAL_S", 0.0)

    async def fake_get(self: Any, endpoint: str, params: dict | None = None) -> list:
        request = httpx.Request("GET", f"https://example.invalid/{endpoint}")
        raise httpx.HTTPStatusError("404", request=request, response=httpx.Response(404, request=request))

    monkeypatch.setattr(OpenF1Client, "get", fake_get)
    client = ml_dataset.ThrottledOpenF1Client()
    key = {"session_key": -424242}  # never on disk

    assert await client.get("starting_grid", key) == []
    assert await client.get("sessions", {"year": -1}) == []
    assert client.errors == []
    with pytest.raises(httpx.HTTPStatusError):
        await client.get("laps", key)
    assert len(client.errors) == 1 and client.errors[0].startswith("laps")


def test_non_numeric_quali_position_is_skipped() -> None:
    from app.ml.features import _positions

    assert _positions([{"driver_number": 6, "position": "RT"}, {"driver_number": 3, "position": 1}]) == {3: 1}


# --------------------------------------------------------------------------
# Round 3: provenance gate, identity fallback, numeric guard, collector
# thresholds, train_model refusals, forward-chaining splits
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bundle, reason",
    [
        ({"model": 1, "feature_names": ["grid_position"]}, "feature_schema_version"),
        (_shipped(model=1, feature_names=["grid_position"], feature_schema_version=FEATURE_SCHEMA_VERSION - 1),
         "feature_schema_version"),
        (_shipped(model=1, feature_names=["grid_position"], cv_report={"headline": {"verdict": "do_not_ship"}}),
         "not 'ship'"),
        (_shipped(model=1, feature_names=["grid_position"], cv_report=None), "not 'ship'"),
    ],
)
def test_load_model_rejects_stale_or_unshipped_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bundle: dict, reason: str
) -> None:
    path = tmp_path / "race_model.pkl"
    path.write_bytes(pickle.dumps(bundle))
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)
    with caplog.at_level("WARNING"):
        assert load_model() is None
    assert reason in caplog.text


def test_load_model_logs_provenance_at_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "race_model.pkl"
    path.write_bytes(pickle.dumps(_shipped(model=1, feature_names=["grid_position"])))
    monkeypatch.setattr(predictor, "ARTIFACT_PATH", path)
    with caplog.at_level("INFO", logger="app.ml.predictor"):
        assert load_model() is not None
    assert "trained_at=2026-12-09" in caplog.text and "2099" in caplog.text


def test_driver_identity_fallbacks() -> None:
    assert driver_identity({"name_acronym": " ver ", "full_name": "Max VERSTAPPEN"}) == "VER"
    assert driver_identity({"name_acronym": None, "full_name": "Max  Verstappen"}) == "MAX VERSTAPPEN"
    assert driver_identity({"name_acronym": "", "full_name": ""}) is None
    assert driver_identity({"driver_number": 1}) is None


async def test_track_history_skips_non_numeric_positions() -> None:
    sessions = _normal_weekend(2500, 10, 2025, "2025-03", "Melbourne") + _normal_weekend(2600, 20, 2026, "2026-03", "Melbourne")
    past = [{"driver_number": 1, "position": "RT"}, {"driver_number": 4, "position": 1}, {"driver_number": 16, "position": 2}]
    client = SeasonDriversClient(
        sessions,
        results={14: past},
        drivers_by_session={14: [_drv(1, "VER"), _drv(4, "NOR"), _drv(16, "LEC")], 23: [_drv(1, "VER"), _drv(4, "NOR"), _drv(16, "LEC")]},
    )
    by_acr = {d["name_acronym"]: d for d in (await build_weekend_features(client, sessions[-1]))["drivers"]}
    assert by_acr["VER"]["track_avg_finish"] is None and by_acr["VER"]["track_races"] == 0
    assert by_acr["NOR"]["track_avg_finish"] == 1.0


def test_collector_refuses_seasons_with_too_many_unexpected_skips() -> None:
    ml_dataset = _load_ml_dataset()
    expected = [{"circuit": "X", "reason": "cancelled"}, {"circuit": "Y", "reason": "not yet run (future)"}] * 3
    unexpected = [{"circuit": f"U{i}", "reason": "no race results published"} for i in range(ml_dataset.MAX_UNEXPECTED_SKIPS + 1)]

    assert ml_dataset.season_problem({"races": [], "skipped": expected}) is None
    assert ml_dataset.season_problem({"races": [], "skipped": expected + unexpected[:-1]}) is None
    assert "unexpectedly skipped" in ml_dataset.season_problem({"races": [], "skipped": expected + unexpected})
    errors = [{"client_errors": ["e"] * (ml_dataset.MAX_SWALLOWED_ERRORS + 1)}]
    assert "swallowed client errors" in ml_dataset.season_problem({"races": errors, "skipped": []})


def _load_script(name: str):
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"f1sion_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(**over: Any) -> dict[str, Any]:
    base = {
        "candidate_features": list(ML_FEATURES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "verdict": {"ship": True},
        "data_fetched_at": {"2025": "t1"},
    }
    return {**base, **over}


DATA = [{"season": 2025, "fetched_at": "t1", "feature_schema_version": FEATURE_SCHEMA_VERSION}]


def test_train_model_refusal_paths() -> None:
    train_model = _load_script("train_model")
    refuse = train_model.refusal_reason

    assert refuse(_report(), DATA, artifact_exists=False) is None
    assert "DO NOT SHIP" in refuse(_report(verdict={"ship": False}), DATA, artifact_exists=False)
    assert "remove it" in refuse(_report(verdict={"ship": False}), DATA, artifact_exists=True)
    assert "feature list" in refuse(_report(candidate_features=["grid_position"]), DATA, False)
    assert "report feature_schema_version" in refuse(_report(feature_schema_version=1), DATA, False)
    stale_data = [dict(DATA[0], feature_schema_version=1)]
    assert "dataset feature_schema_version" in refuse(_report(), stale_data, False)
    assert "fetched_at" in refuse(_report(data_fetched_at={"2025": "t0"}), DATA, False)


def test_train_model_writes_artifact_atomically(tmp_path: Path) -> None:
    train_model = _load_script("train_model")
    target = tmp_path / "race_model.pkl"
    target.write_bytes(b"old")
    train_model.write_artifact_atomically({"model": 1}, target)
    assert pickle.loads(target.read_bytes()) == {"model": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["race_model.pkl"]  # no temp leftovers


def test_forward_chaining_trains_only_on_earlier_seasons() -> None:
    evaluate_model = _load_script("evaluate_model")
    splits = evaluate_model.forward_splits([2026, 2023, 2025, 2024])
    assert splits == [([2023], 2024), ([2023, 2024], 2025), ([2023, 2024, 2025], 2026)]
    assert all(max(train) < held for train, held in splits)


def test_evaluate_refuses_dataset_with_other_schema_version() -> None:
    evaluate_model = _load_script("evaluate_model")
    assert evaluate_model.dataset_schema_version([{"feature_schema_version": FEATURE_SCHEMA_VERSION}]) == FEATURE_SCHEMA_VERSION
    with pytest.raises(SystemExit):
        evaluate_model.dataset_schema_version([{"season": 2025}])


async def test_collector_treats_stale_cache_file_as_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A drivers file written before its session ended goes through the throttled network path."""
    import json
    import os
    from datetime import datetime, timedelta, timezone

    import httpx

    from app.data import openf1
    from app.data.openf1 import OpenF1Client, SESSION_END_BUFFER

    ml_dataset = _load_ml_dataset()
    monkeypatch.setattr(ml_dataset, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(openf1, "CACHE_DIR", tmp_path)
    start = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
    end = start + timedelta(hours=1)
    monkeypatch.setattr(OpenF1Client, "_now", staticmethod(lambda: end + timedelta(days=3)))
    (tmp_path / "sessions_year=2026.json").write_text(
        json.dumps([{"session_key": 11432, "date_start": start.isoformat(), "date_end": end.isoformat(), "year": 2026}])
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=[{"driver_number": 51, "name_acronym": "CAM"}])

    def write(name: str, data: list, when: datetime) -> None:
        path = tmp_path / name
        path.write_text(json.dumps(data))
        os.utime(path, (when.timestamp(), when.timestamp()))

    client = ml_dataset.ThrottledOpenF1Client()
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # Provisional roster frozen before the session ended -> stale -> refetched.
    write("drivers_session_key=11432.json", [{"driver_number": 31, "name_acronym": "OCO"}], start - timedelta(days=1))
    assert await client.get_drivers(11432) == [{"driver_number": 51, "name_acronym": "CAM"}]
    assert client.network_calls == 1 and len(calls) == 1

    # A file written after the session end (+buffer) is a real hit: no network.
    write("laps_session_key=11432.json", [{"lap_number": 1}], end + SESSION_END_BUFFER + timedelta(minutes=5))
    assert await client.get_laps(11432) == [{"lap_number": 1}]
    assert client.network_calls == 1 and len(calls) == 1
