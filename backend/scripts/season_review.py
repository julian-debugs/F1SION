"""Backtest of one finished season for the Season Review tab (offline).

Replays every Grand Prix of ``--year`` with a model that was trained on
strictly earlier seasons only (nested selection as in ``evaluate_model.py``)
and stores, per race and driver, the predicted order, the simulated win and
podium probabilities and the official result. The output is a backtest, not
what F1SION showed before each race.

Before anything is written, the run is checked against ``eval_report.json``
(same selected configuration, same per-race metrics, same dataset fetch). If
they differ the script stops.

Usage::

    cd backend && .venv/bin/python scripts/season_review.py --year 2026

Writes ``app/ml/artifacts/season_review_<year>.json`` (gitignored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ml.review import ARTIFACT_DIR, review_path  # noqa: E402
from app.ml.predictor import BLEND_BASELINE_WEIGHT, BLEND_ML_WEIGHT  # noqa: E402
from app.ml.training import fit_bundle, select_model  # noqa: E402
from evaluate_model import REPORT_PATH, _evaluate_race, _served  # noqa: E402
from ml_dataset import DEFAULT_YEARS, load_dataset  # noqa: E402

TOLERANCE = 0.0006  # report values are rounded to 3 decimals
METHODS = ("blend", "baseline", "naive")


def official_result(row: dict[str, Any] | None) -> dict[str, Any]:
    """The official classification of one driver.

    Never the training label: that one orders non-classified drivers by laps.
    """
    if row is None:
        return {"position": None, "status": "no_result", "laps": None}
    if row.get("dsq"):
        status = "dsq"
    elif row.get("position") is not None:
        status = "classified"
    elif row.get("dns"):
        status = "dns"
    else:
        status = "not_classified"
    return {
        "position": row.get("position") if status == "classified" else None,
        "status": status,
        "laps": row.get("number_of_laps"),
    }


def ranks(values: dict[int, float]) -> dict[int, int]:
    """1-based ranks, lowest expected position first, ties by driver number."""
    order = sorted(values, key=lambda n: (values[n], n))
    return {n: i + 1 for i, n in enumerate(order)}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_race(race: dict[str, Any], base: dict[int, Any], blend: dict[int, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """One race entry: context, metrics per method and one row per driver."""
    results = {r["driver_number"]: r for r in race["results"] if r.get("driver_number") is not None}
    blend_pos = {
        n: BLEND_ML_WEIGHT * p["explanation"]["ml_position"] + BLEND_BASELINE_WEIGHT * p["explanation"]["raw_baseline_position"]
        for n, p in blend.items()
    }
    base_pos = {n: p["explanation"]["raw_baseline_position"] for n, p in base.items()}
    blend_rank, base_rank = ranks(blend_pos), ranks(base_pos)
    drivers = []
    for n, p in blend.items():
        drv = next(d for d in race["drivers"] if d.get("driver_number") == n)
        drivers.append(
            {
                "driver_number": n,
                "name_acronym": drv.get("name_acronym"),
                "full_name": drv.get("full_name"),
                "team_name": drv.get("team_name"),
                "team_colour": drv.get("team_colour"),
                "grid_position": drv.get("grid_position"),
                "predicted_rank": blend_rank[n],
                "baseline_rank": base_rank[n],
                "p_win": p["p_win"],
                "p_podium": p["p_podium"],
                "p_points": p["p_points"],
                "actual": official_result(results.get(n)),
            }
        )
    drivers.sort(key=lambda d: d["predicted_rank"])
    missing = [n for n, r in results.items() if r.get("position") is not None and n not in blend]
    if missing:
        raise SystemExit(f"Round {race['round']}: classified drivers without a prediction: {missing}")
    ctx = race["context"]
    return {
        "round": race["round"],
        "circuit": race["circuit"],
        "country": ctx.get("country"),
        "date": race["date"],
        "rain": bool(ctx.get("rain")),
        "grid_source": ctx.get("grid_source"),
        "grid_provisional": bool(ctx.get("grid_provisional")),
        "metrics": {
            # Classified scope: scored against the official finishing order of the
            # classified drivers only (the evaluation's _all scope also ranks
            # retirements by laps, which is a training label)
            m: {k: metrics[m].get(f"{k}_classified") for k in ("spearman", "mae_rank", "top3")} for m in METHODS
        },
        "drivers": drivers,
    }


def summarise(races: list[dict[str, Any]]) -> dict[str, Any]:
    """Season aggregates: metric means, winner hits, surprises, driver errors."""
    metrics = {
        m: {
            k: _mean([r["metrics"][m][k] for r in races if r["metrics"][m][k] is not None])
            for k in ("spearman", "mae_rank", "top3")
        }
        for m in METHODS
    }

    winner_races = sum(1 for r in races if any(d["actual"]["position"] == 1 for d in r["drivers"]))

    def winner_hits(rank_key: str | None) -> int:
        hits = 0
        for r in races:
            winner = next((d for d in r["drivers"] if d["actual"]["position"] == 1), None)
            if winner is None:
                continue
            if rank_key is None:  # winner started from P1 on the grid
                hits += winner["grid_position"] == 1
            else:
                hits += winner[rank_key] == 1
        return hits

    misses, by_driver = [], defaultdict(list)
    for r in races:
        classified = sorted(
            (d for d in r["drivers"] if d["actual"]["position"] is not None),
            key=lambda d: d["predicted_rank"],
        )
        # Retirements shift everyone behind them forward, so compare the result
        # with the predicted order among the drivers who were classified.
        for expected, d in enumerate(classified, start=1):
            error = d["actual"]["position"] - expected
            by_driver[d["name_acronym"]].append(error)
            misses.append(
                {
                    "round": r["round"], "circuit": r["circuit"], "name_acronym": d["name_acronym"],
                    "team_colour": d["team_colour"], "predicted_rank": d["predicted_rank"], "expected_rank": expected,
                    "actual_position": d["actual"]["position"], "error": error,
                }
            )
    misses.sort(key=lambda m: -abs(m["error"]))
    drivers = [
        {
            "name_acronym": a, "races": len(e),
            "mean_abs_error": sum(abs(x) for x in e) / len(e),
            "mean_error": sum(e) / len(e),
        }
        for a, e in by_driver.items() if len(e) >= 5
    ]
    return {
        "races": len(races),
        "winner_races": winner_races,
        "metrics": metrics,
        "winner_hits": {"blend": winner_hits("predicted_rank"), "baseline": winner_hits("baseline_rank"), "grid_p1": winner_hits(None)},
        "biggest_misses": misses[:8],
        "drivers": sorted(drivers, key=lambda d: d["mean_error"]),
    }


def check_against_report(year: int, sel: dict[str, Any], evals: list[dict[str, Any]], fetched_at: str) -> list[str]:
    """Differences to eval_report.json; empty when the run reproduces it."""
    report = json.loads(REPORT_PATH.read_text())
    problems: list[str] = []
    fold = report["loso"][str(year)]
    train = sorted(s for s in report["seasons"] if s < year)
    if fold["train_seasons"] != train:
        problems.append(f"report fold trained on {fold['train_seasons']}, expected strictly earlier seasons {train}")
    for key in ("feature_set", "params"):
        if fold["selected"].get(key) != sel.get(key):
            problems.append(f"selected {key}: report {fold['selected'].get(key)} vs now {sel.get(key)}")
    if report["data_fetched_at"][str(year)] != fetched_at:
        problems.append("dataset was refetched after the report was written")
    rows = {r["round"]: r for r in report["per_race"] if r["season"] == year}
    for e in evals:
        row = rows.get(e["round"])
        if row is None:
            problems.append(f"round {e['round']} missing in report")
            continue
        for m in METHODS:
            for k in ("spearman_all", "mae_rank_all"):
                got, want = e["metrics"][m].get(k), row.get(f"{m}_{k}")
                if got is None or want is None or abs(round(got, 3) - want) > TOLERANCE:
                    problems.append(f"round {e['round']} {m} {k}: report {want} vs now {got}")
    return problems


async def run(year: int, years: list[int]) -> dict[str, Any]:
    seasons = load_dataset(years)
    by_season = {s["season"]: s["races"] for s in seasons if s["races"]}
    held = by_season.get(year)
    if not held:
        raise SystemExit(f"No collected races for {year}; run scripts/ml_dataset.py first.")
    train = {s: r for s, r in by_season.items() if s < year}
    if not train:
        raise SystemExit(f"No earlier seasons to train on for {year}.")

    sel = select_model(train)
    bundle = fit_bundle([r for rs in train.values() for r in rs], sel["params"], sel["features"])
    evals, races = [], []
    for race in held:
        evals.append(await _evaluate_race(race, bundle, with_calibration=False))
        races.append(build_race(race, await _served(race, None), await _served(race, bundle), evals[-1]["metrics"]))

    season = next(s for s in seasons if s["season"] == year)
    problems = check_against_report(year, sel, evals, season["fetched_at"])
    if problems:
        print("The run does not reproduce eval_report.json:", *problems[:10], sep="\n  ", file=sys.stderr)
        raise SystemExit(1)

    return {
        "year": year,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "trained_on": sorted(train),
            "feature_set": sel["feature_set"],
            "params": sel["params"],
            "blend": {"model": BLEND_ML_WEIGHT, "baseline": BLEND_BASELINE_WEIGHT},
            "simulations": 4000,
            "grid": "official starting grid (includes penalties; may be published after a Saturday-night prediction)",
            "reproduces_eval_report": True,
        },
        "data_fetched_at": season["fetched_at"],
        "skipped": season.get("skipped", []),
        "summary": summarise(races),
        "races": races,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest one finished season for the Season Review tab")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    args = parser.parse_args()
    review = asyncio.run(run(args.year, args.years))
    path = review_path(args.year)
    path.write_text(json.dumps(review, indent=1))
    s = review["summary"]
    print(f"{s['races']} races -> {path}")
    print("winner hits:", s["winner_hits"], "of", s["winner_races"],
          "| spearman:", {m: None if v["spearman"] is None else round(v["spearman"], 3) for m, v in s["metrics"].items()})


if __name__ == "__main__":
    main()
