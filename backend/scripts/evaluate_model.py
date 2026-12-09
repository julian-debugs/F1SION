"""Time-ordered evaluation of the F1SION race model (offline, from the dataset).

Methods compared on every held-out race:

* ``baseline`` - ``predict_race`` without an artifact (deterministic pace-index),
* ``blend``    - ``predict_race`` with the fold's XGBoost bundle (0.7 ML + 0.3
  baseline, exactly as served), incl. the fixed-seed Monte-Carlo,
* ``xgb``      - the raw XGBoost expected positions,
* ``naive``    - finish = grid position.

Splits (both with nested selection of feature set + hyper-parameters, see
``app.ml.training.select_model``; medians from each fold's training rows):

* leave-one-season-out (LOSO),
* forward chaining (train on strictly earlier seasons only).

Also reported: the ``rain`` feature ablation (fixed feature sets), and a
serving stress test that re-scores the LOSO held-out races with the
qualifying-classification grid instead of the official starting grid (what
a Saturday-night prediction may see). The ship decision applies the
pre-declared ``SHIP_CRITERION`` v2 to unrounded values.

Usage::

    cd backend && .venv/bin/python scripts/ml_dataset.py      # once (network)
    cd backend && .venv/bin/python scripts/evaluate_model.py  # offline

Writes ``app/ml/artifacts/eval_report.json`` (gitignored).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ml import predictor  # noqa: E402
from app.ml.features import _positions  # noqa: E402
from app.ml.features import FEATURE_SCHEMA_VERSION  # noqa: E402
from app.ml.predictor import ARTIFACT_PATH, BLEND_BASELINE_WEIGHT, BLEND_ML_WEIGHT, ML_FEATURES  # noqa: E402
from app.ml.training import (  # noqa: E402
    FEATURE_SETS,
    PARAM_GRID,
    SHIP_CRITERION,
    brier,
    excluded_counts,
    fit_bundle,
    library_versions,
    mean_metric,
    race_examples,
    race_metrics,
    reliability,
    select_model,
    ship_decision,
    xgb_positions,
)
from ml_dataset import DEFAULT_YEARS, load_dataset  # noqa: E402

REPORT_PATH = ARTIFACT_PATH.parent / "eval_report.json"
METHODS = ("blend", "baseline", "xgb", "naive")
METRIC_KEYS = [
    f"{m}_{scope}"
    for scope in ("all", "classified", "with_dns")
    for m in ("spearman", "mae_rank", "mae_raw", "top3", "top10")
]
BOOTSTRAP_SEED = 20261209


# ---------------------------------------------------------------------------
# Scoring one race
# ---------------------------------------------------------------------------

def _naive_positions(race: dict[str, Any]) -> dict[int, float]:
    drivers = [d for d in race["drivers"] if d.get("driver_number") is not None]
    known = [d["grid_position"] for d in drivers if d.get("grid_position") is not None]
    tail = (max(known) if known else len(drivers)) + 1
    return {
        d["driver_number"]: float(d["grid_position"]) if d.get("grid_position") is not None else float(tail)
        for d in drivers
    }


async def _served(race: dict[str, Any], bundle: Optional[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Runs the real predict_race with the given bundle (None = baseline only)."""
    original = predictor.load_model
    predictor.load_model = lambda: bundle  # type: ignore[assignment]
    try:
        payload = await predictor.predict_race({"context": race["context"], "drivers": race["drivers"]})
    finally:
        predictor.load_model = original  # type: ignore[assignment]
    if (bundle is not None) != bool(payload["context"]["engine"]["ml_used"]):
        raise RuntimeError(f"bundle usage mismatch for {race['season']} {race['circuit']}")
    return {p["driver_number"]: p for p in payload["predictions"]}


async def _evaluate_race(race: dict[str, Any], bundle: dict[str, Any], with_calibration: bool = True) -> dict[str, Any]:
    examples = race_examples(race, include_dns=True)
    base = await _served(race, None)
    blend = await _served(race, bundle)
    preds = {
        # Unrounded served values (predicted_position is rounded to 0.1).
        "baseline": {n: p["explanation"]["raw_baseline_position"] for n, p in base.items()},
        "blend": {
            n: BLEND_ML_WEIGHT * p["explanation"]["ml_position"]
            + BLEND_BASELINE_WEIGHT * p["explanation"]["raw_baseline_position"]
            for n, p in blend.items()
        },
        "xgb": xgb_positions(bundle, race),
        "naive": _naive_positions(race),
    }
    out = {
        "season": race["season"],
        "round": race["round"],
        "circuit": race["circuit"],
        "rain": bool(race["context"].get("rain")),
        "n_targets": sum(1 for e in examples if e["status"] != "dns"),
        "n_unclassified": sum(1 for e in examples if e["status"] == "not_classified"),
        "metrics": {m: race_metrics(p, examples) for m, p in preds.items()},
    }
    if with_calibration:
        by_n = {e["driver_number"]: e for e in examples if e["status"] != "dns"}
        calib = {}
        for name, served in (("baseline", base), ("blend", blend)):
            rows = [(served[n], by_n[n]) for n in served if n in by_n]
            calib[name] = {
                "p_win": [p["p_win"] for p, _ in rows],
                "win": [int(e["classified"] and e["target"] == 1) for _, e in rows],
                "p_podium": [p["p_podium"] for p, _ in rows],
                "podium": [int(e["classified"] and e["target"] <= 3) for _, e in rows],
            }
        out["calibration"] = calib
    return out


def _with_quali_grid(race: dict[str, Any]) -> dict[str, Any]:
    """Copy of the race whose grid is the qualifying classification only."""
    stressed = copy.deepcopy(race)
    quali = _positions(race.get("quali_results") or [])
    for d in stressed["drivers"]:
        d["grid_position"] = quali.get(d.get("driver_number"))
    return stressed


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _means(evals: list[dict[str, Any]], methods: tuple[str, ...] = METHODS) -> dict[str, dict[str, Optional[float]]]:
    """Unrounded per-race means per method and metric."""
    return {m: {k: mean_metric((r["metrics"][m] for r in evals), k) for k in METRIC_KEYS} for m in methods}


def _sd(evals: list[dict[str, Any]], method: str, key: str) -> Optional[float]:
    vals = [r["metrics"][method][key] for r in evals if r["metrics"][method].get(key) is not None]
    return statistics.stdev(vals) if len(vals) > 1 else None


def _brier(evals: list[dict[str, Any]]) -> dict[str, dict[str, Optional[float]]]:
    out: dict[str, dict[str, Optional[float]]] = {}
    for method in ("blend", "baseline"):
        c = [r["calibration"][method] for r in evals]
        out[method] = {
            "brier_win": brier(sum((x["p_win"] for x in c), []), sum((x["win"] for x in c), [])),
            "brier_podium": brier(sum((x["p_podium"] for x in c), []), sum((x["podium"] for x in c), [])),
        }
    return out


def _r(v: Any, nd: int = 4) -> Any:
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, dict):
        return {k: _r(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [_r(x, nd) for x in v]
    return v


def _season_summary(evals: list[dict[str, Any]]) -> dict[str, Any]:
    means = _means(evals)
    out: dict[str, Any] = {"races": len(evals)}
    for m in METHODS:
        out[m] = {k: {"mean": _r(means[m][k]), "sd": _r(_sd(evals, m, k))} for k in METRIC_KEYS}
    if evals and "calibration" in evals[0]:
        for m, b in _brier(evals).items():
            out[m].update(_r(b, 5))
    return out


def _sign_test(diffs: list[float]) -> dict[str, Any]:
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n if n else 1.0
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)) if diffs else []
    return {
        "races": len(diffs),
        "candidate_better": wins,
        "candidate_worse": losses,
        "two_sided_p": round(min(1.0, 2 * tail), 4),
        "mean_diff": round(statistics.fmean(diffs), 4) if diffs else None,
        "bootstrap_95ci": [round(means[49], 4), round(means[1949], 4)] if means else None,
    }


def _paired(evals: list[dict[str, Any]]) -> dict[str, Any]:
    def diffs(metric: str, sign: int) -> list[float]:
        return [
            sign * (r["metrics"]["blend"][metric] - r["metrics"]["baseline"][metric])
            for r in evals
            if r["metrics"]["blend"].get(metric) is not None and r["metrics"]["baseline"].get(metric) is not None
        ]

    return {"spearman_all": _sign_test(diffs("spearman_all", +1)), "mae_rank_all": _sign_test(diffs("mae_rank_all", -1))}


def _calibration_detail(evals: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in ("baseline", "blend"):
        c = [r["calibration"][method] for r in evals]
        pw, w = sum((x["p_win"] for x in c), []), sum((x["win"] for x in c), [])
        pp, p = sum((x["p_podium"] for x in c), []), sum((x["podium"] for x in c), [])
        out[method] = {
            "brier_win": round(brier(pw, w), 5),
            "brier_podium": round(brier(pp, p), 5),
            "reliability_win": reliability(pw, w),
            "reliability_podium": reliability(pp, p),
        }
    n_drivers = statistics.fmean(len(r["calibration"]["baseline"]["win"]) for r in evals)
    c = [r["calibration"]["baseline"] for r in evals]
    w, p = sum((x["win"] for x in c), []), sum((x["podium"] for x in c), [])
    out["climatology"] = {
        "brier_win": round(brier([1 / n_drivers] * len(w), w), 5),
        "brier_podium": round(brier([3 / n_drivers] * len(p), p), 5),
    }
    return out


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def _coverage(season: dict[str, Any]) -> dict[str, Any]:
    races = season["races"]
    excl = [excluded_counts(r["results"]) for r in races]
    return {
        "usable_races": len(races),
        "skipped": season["skipped"],
        "rows_with_target_excl_dns": sum(len(race_examples(r)) for r in races),
        "unclassified_rows": sum(1 for r in races for e in race_examples(r) if not e["classified"]),
        "excluded_dns_rows": sum(e["dns"] for e in excl),
        "excluded_dsq_rows": sum(e["dsq"] for e in excl),
        "drivers_without_result_row": sum(
            1 for r in races for d in r["drivers"]
            if d.get("driver_number") not in {x.get("driver_number") for x in r["results"]}
        ),
        "pre_race_wet_flag_races": sum(1 for r in races if r["context"].get("rain")),
        "grid_source_by_race": _count(r["context"].get("grid_source") for r in races),
        "missing_feature_counts": {
            f: sum(1 for r in races for d in r["drivers"] if d.get(f) is None) for f in ML_FEATURES if f != "rain"
        },
        "swallowed_client_errors": sum(len(r.get("client_errors") or []) for r in races),
        "races_with_client_errors": [
            {"circuit": r["circuit"], "errors": r["client_errors"]} for r in races if r.get("client_errors")
        ],
        "fetched_at": season["fetched_at"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def _fold(train: dict[int, list[dict[str, Any]]], held_races: list[dict[str, Any]],
                feature_sets: Optional[dict[str, list[str]]] = None) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    sel = select_model(train, feature_sets)
    bundle = fit_bundle([r for rs in train.values() for r in rs], sel["params"], sel["features"])
    evals = [await _evaluate_race(r, bundle) for r in held_races]
    return sel, bundle, evals


def forward_splits(seasons: list[int]) -> list[tuple[list[int], int]]:
    """(training seasons, held-out season): train only on strictly earlier seasons."""
    ordered = sorted(seasons)
    return [(ordered[:i], held) for i, held in enumerate(ordered) if i > 0]


def dataset_schema_version(seasons: list[dict[str, Any]]) -> int:
    """The single FEATURE_SCHEMA_VERSION of the dataset; refuses stale/mixed data."""
    versions = {s.get("feature_schema_version") for s in seasons}
    if versions != {FEATURE_SCHEMA_VERSION}:
        raise SystemExit(
            f"Dataset feature_schema_version {sorted(map(str, versions))} != code {FEATURE_SCHEMA_VERSION}; "
            "re-run scripts/ml_dataset.py."
        )
    return FEATURE_SCHEMA_VERSION


async def run(years: list[int]) -> dict[str, Any]:
    seasons = load_dataset(years)
    schema_version = dataset_schema_version(seasons)
    by_season = {s["season"]: s["races"] for s in seasons if s["races"]}
    usable = sorted(by_season)

    # --- LOSO (nested selection incl. rain ablation) ---------------------
    loso: dict[str, Any] = {}
    loso_evals: dict[int, list[dict[str, Any]]] = {}
    stressed: list[dict[str, Any]] = []
    for held in usable:
        train = {s: by_season[s] for s in usable if s != held}
        sel, bundle, evals = await _fold(train, by_season[held])
        loso_evals[held] = evals
        stressed += [await _evaluate_race(_with_quali_grid(r), bundle, with_calibration=False) for r in by_season[held]]
        loso[str(held)] = {
            "train_seasons": sorted(train),
            "selected": {k: v for k, v in sel.items() if k != "grid"},
            "summary": _season_summary(evals),
        }
        print(f"LOSO {held}: {sel['feature_set']} {sel['params']['max_depth']}/{sel['params']['n_estimators']} "
              f"blend sp={loso[str(held)]['summary']['blend']['spearman_all']['mean']} "
              f"base sp={loso[str(held)]['summary']['baseline']['spearman_all']['mean']}", flush=True)
    loso_all = [r for s in usable for r in loso_evals[s]]

    # --- Forward chaining --------------------------------------------------
    forward: dict[str, Any] = {}
    forward_all: list[dict[str, Any]] = []
    for train_seasons, held in forward_splits(usable):
        train = {s: by_season[s] for s in train_seasons}
        sel, _, evals = await _fold(train, by_season[held])
        forward_all += evals
        forward[str(held)] = {
            "train_seasons": sorted(train),
            "selected": {k: v for k, v in sel.items() if k != "grid"},
            "summary": _season_summary(evals),
        }
        print(f"FWD {held}: {sel['feature_set']} blend sp={forward[str(held)]['summary']['blend']['spearman_all']['mean']}", flush=True)

    # --- Rain ablation: outer LOSO with each fixed feature set ------------
    ablation: dict[str, Any] = {}
    for set_name, feats in FEATURE_SETS.items():
        evals_all = []
        for held in usable:
            train = {s: by_season[s] for s in usable if s != held}
            _, _, evals = await _fold(train, by_season[held], {set_name: feats})
            evals_all += evals
        m = _means(evals_all, ("blend", "xgb"))
        ablation[set_name] = {
            "loso_pooled": {meth: {k: _r(m[meth][k]) for k in ("spearman_all", "mae_rank_all")} for meth in m},
            "loso_brier": _r(_brier(evals_all), 5),
        }

    # --- Final model selection (all seasons) -------------------------------
    final_sel = select_model(by_season)

    # --- Decision ------------------------------------------------------------
    loso_season_means = {s: _means(loso_evals[s], ("blend", "baseline")) for s in usable}
    loso_brier = _brier(loso_all)
    fwd_means = _means(forward_all, ("blend", "baseline")) if forward_all else None
    fwd_brier = _brier(forward_all) if forward_all else None
    decision = ship_decision(loso_season_means, loso_brier, fwd_means, fwd_brier)

    loso_pooled = _means(loso_all)
    stress_pooled = _means(stressed, ("blend", "xgb", "naive"))
    stress = {
        "description": "LOSO held-out races re-scored with the qualifying-classification grid instead of starting_grid",
        "pooled_starting_grid": {m: {k: _r(loso_pooled[m][k]) for k in ("spearman_all", "mae_rank_all")} for m in ("blend", "xgb", "naive")},
        "pooled_quali_grid": {m: {k: _r(stress_pooled[m][k]) for k in ("spearman_all", "mae_rank_all")} for m in ("blend", "xgb", "naive")},
        "delta_quali_minus_starting": {
            m: {k: _r(stress_pooled[m][k] - loso_pooled[m][k]) for k in ("spearman_all", "mae_rank_all")}
            for m in ("blend", "xgb", "naive")
        },
        "races_where_grids_differ": sum(
            1 for s in usable for r in by_season[s]
            if any(d.get("grid_position") != e.get("grid_position")
                   for d, e in zip(r["drivers"], _with_quali_grid(r)["drivers"]))
        ),
    }

    headline = {
        "verdict": "ship" if decision["ship"] else "do_not_ship",
        "criterion_conditions": decision["conditions"],
        "loso_per_season_gate": [
            {**p, **{f"{m}_{k}": _r(loso_season_means[p["season"]][m][k]) for m in ("blend", "baseline")
                     for k in ("spearman_all", "mae_rank_all")}}
            for p in decision["per_season"]
        ],
        "races_per_season": {str(s): len(by_season[s]) for s in usable},
        "loso_pooled_per_race_means": {
            m: {k: _r(loso_pooled[m][k]) for k in (
                "spearman_all", "mae_rank_all", "mae_raw_all", "top3_all", "top10_all",
                "spearman_classified", "mae_rank_classified", "spearman_with_dns", "mae_rank_with_dns")}
            for m in METHODS
        },
        "loso_brier": _r(loso_brier, 5),
        "forward_pooled": {m: {k: _r(fwd_means[m][k]) for k in ("spearman_all", "mae_rank_all")} for m in fwd_means} if fwd_means else None,
        "forward_brier": _r(fwd_brier, 5),
        "paired_tests_blend_vs_baseline_loso": _paired(loso_all),
        "paired_tests_blend_vs_baseline_forward": _paired(forward_all) if forward_all else None,
        "rain_ablation": ablation,
        "serving_stress_test": stress,
        "final_model": {k: v for k, v in final_sel.items() if k != "grid"},
    }
    return {
        "headline": headline,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seasons": usable,
        "feature_schema_version": schema_version,
        "candidate_features": ML_FEATURES,
        "feature_sets": FEATURE_SETS,
        "param_grid": PARAM_GRID,
        "versions": library_versions(),
        "ship_criterion": SHIP_CRITERION,
        "verdict": decision,
        "data_fetched_at": {str(s["season"]): s["fetched_at"] for s in seasons},
        "coverage": {str(s["season"]): _coverage(s) for s in seasons},
        "loso": loso,
        "loso_calibration": _calibration_detail(loso_all),
        "forward_chaining": forward,
        "forward_calibration": _calibration_detail(forward_all) if forward_all else None,
        "final_model_grid": final_sel["grid"],
        "per_race": [
            {
                "season": r["season"], "round": r["round"], "circuit": r["circuit"], "rain": r["rain"],
                "n": r["n_targets"], "unclassified": r["n_unclassified"],
                **{
                    f"{m}_{k}": _r(r["metrics"][m].get(k), 3)
                    for m in METHODS
                    for k in ("spearman_all", "mae_rank_all")
                },
            }
            for r in loso_all
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-ordered evaluation of the F1SION race model")
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    args = parser.parse_args()
    report = asyncio.run(run(args.years))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=1))
    v = report["verdict"]
    print(f"\nVerdict: {'SHIP' if v['ship'] else 'DO NOT SHIP'} {v['conditions']}")
    print(f"Report: {REPORT_PATH}")
    if not v["ship"] and ARTIFACT_PATH.exists():
        bar = "!" * 78
        print(
            f"\n{bar}\nWARNING: verdict is DO NOT SHIP but a model artifact exists and would be served:\n"
            f"    {ARTIFACT_PATH}\nRemove it (not deleted automatically) so the API serves the baseline.\n{bar}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
