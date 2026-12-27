"""Validation of the race-strategy simulator on a finished season (offline).

Reads cached OpenF1 files only and stops when one is missing. Per race it
reports whether the race can be simulated, whether unchanged strategies
reproduce the official order, whether the real strategies pass the rule table,
and how well the tyre model predicts a driver it has never seen.

Hold-out check: the model, including the decision which compounds are usable, is
fitted without one driver. That driver's clean
laps are then predicted up to a constant level (the median residual, granted to
every model alike), so only the evolution within and across stints counts.
References without tyre terms:

* ``same_trend``: the lap trend of the tyre model with the tyre terms removed.
* ``refit_trend``: lap trend fitted without tyre terms. This is the harder one
  and decides the verdict.

There is no ground truth for a strategy nobody drove. The check covers the tyre
model, not the simulated finishing order.

Usage::

    cd backend && .venv/bin/python scripts/evaluate_strategy.py --year 2026

Writes ``app/ml/artifacts/strategy_eval_<year>.json`` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.data.openf1 import CACHE_DIR  # noqa: E402
from app.ml.strategy import (  # noqa: E402
    DRY_COMPOUNDS,
    NEUTRAL_LOSS_RATIO,
    PASS_RANGE_S,
    PASS_RATE,
    CleanLaps,
    MIN_COMPOUND_LAPS,
    RaceModel,
    StrategyError,
    analyse_race,
    check_rules,
    design_matrix,
    fit_huber,
    fit_tyres,
    simulate_strategy,
)

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "app" / "ml" / "artifacts"
MIN_HOLDOUT_LAPS = 10
NAMES = ("model", "same_trend", "refit_trend")
ADVANTAGE_BINS = (-9.0, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.8, 9.0)


def read(name: str) -> list[dict[str, Any]]:
    """One cached OpenF1 response. Never goes to the network."""
    path = CACHE_DIR / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"Missing cache file {path}. Fetch the race data first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_race(session: dict[str, Any], sessions: list[dict[str, Any]]) -> RaceModel:
    """Analyses one race from cache."""
    key = session["session_key"]
    data = {e: read(f"{e}_session_key={key}") for e in ("laps", "stints", "pit", "race_control", "session_result", "drivers")}
    sprint = any(s["meeting_key"] == session["meeting_key"] and s["session_name"] == "Sprint" for s in sessions)
    return analyse_race(
        laps=data["laps"], stints=data["stints"], pit=data["pit"], race_control=data["race_control"],
        results=data["session_result"], drivers=data["drivers"], is_sprint_weekend=sprint,
        circuit=session.get("circuit_short_name"),
    )


def real_changes(model: RaceModel) -> list[dict[str, Any]]:
    """The real strategy of every editable driver, submitted as a change."""
    return [
        {
            "driver_number": d["driver_number"],
            "start_compound": d["stints"][0]["compound"],
            "stops": [{"lap": s["lap"], "compound": s["compound"]} for s in d["stops"]],
        }
        for d in model.public["drivers"]
        if d["editable"]
    ]


def identity(model: RaceModel) -> bool:
    """Real strategies, submitted and omitted, must give the official order."""
    return all(
        r["new_position"] == r["real_position"] and r["position_p10"] == r["position_p90"] and r["laps_completed"] == r["real_laps_completed"]
        for changes in ([], real_changes(model))
        for r in simulate_strategy(model, changes)["result"]
    )


def rule_breaks(model: RaceModel) -> list[str]:
    """Real strategies the rule table would refuse."""
    out = []
    for car in model.cars:
        if car.running and car.tyre_issue is None:
            try:
                check_rules(car.acronym or str(car.number), car.stints, model.is_sprint, model.circuit)
            except StrategyError as exc:
                out.append(str(exc))
    return out


@dataclass
class Score:
    """Collects hold-out errors of one race."""

    total: dict[str, list[float]] = field(default_factory=lambda: {n: [] for n in NAMES})
    within: dict[str, list[float]] = field(default_factory=lambda: {n: [] for n in NAMES})
    steps: dict[str, list[float]] = field(default_factory=lambda: {n: [] for n in NAMES})
    by_compound: dict[str, list[float]] = field(default_factory=dict)
    better: int = 0
    tested: int = 0
    skipped: int = 0

    def add(self, residuals: dict[str, np.ndarray], stints: np.ndarray, compounds: np.ndarray) -> None:
        """Adds one driver. Every model gets that driver's level for free."""
        error = {}
        for name, raw in residuals.items():
            res = raw - np.median(raw)
            error[name] = float(np.abs(res).mean())
            self.total[name] += np.abs(res).tolist()
            if name == "model":
                for c in np.unique(compounds):
                    self.by_compound.setdefault(str(c), []).extend(np.abs(res[compounds == c]).tolist())
            groups = [res[stints == s] for s in np.unique(stints)]
            for part in groups:
                self.within[name] += np.abs(part - np.median(part)).tolist()
            levels = [float(np.median(part)) for part in groups if len(part) >= 3]
            self.steps[name] += np.abs(np.diff(levels)).tolist()
        self.tested += 1
        self.better += error["model"] < error["refit_trend"]

    def summary(self) -> Optional[dict[str, Any]]:
        """Race averages, None when no driver could be tested."""
        if not self.tested:
            return None

        def mean(values: dict[str, list[float]]) -> dict[str, Optional[float]]:
            return {n: round(float(np.mean(v)), 3) if v else None for n, v in values.items()}

        return {
            "drivers_tested": self.tested, "drivers_skipped": self.skipped, "drivers_better_than_refit_trend": self.better,
            "laps": len(self.total["model"]),
            "mae_s_per_lap": mean(self.total), "within_stint_mae": mean(self.within), "stint_step_mae": mean(self.steps),
            "model_mae_by_compound": {c: round(float(np.mean(v)), 3) for c, v in self.by_compound.items()},
            "beats_reference": bool(np.mean(self.total["model"]) < np.mean(self.total["refit_trend"])),
        }


def holdout(model: RaceModel) -> dict[str, Any]:
    """Mean absolute errors (s/lap) on drivers left out of the fit.

    ``in_scope`` scores laps on compounds the fit without that driver calls
    usable, because the simulator refuses all others. ``every_lap`` ignores the
    usability rule and scores everything, including what is never simulated.
    """
    data = model.clean
    if len(data.lap) < MIN_COMPOUND_LAPS:
        return {"in_scope": None, "every_lap": None}
    drivers = sorted(set(data.driver.tolist()))
    compounds = [c for c in DRY_COMPOUNDS if np.any(data.compound == c)]
    ages = {c: v["max_observed_age"] for c, v in model.compounds.items()}
    y = data.seconds.astype(float)
    full, plain = design_matrix(data, drivers, compounds), design_matrix(data, drivers, compounds, tyres=False)
    scores = {"in_scope": Score(), "every_lap": Score()}
    for d in drivers:
        rest = data.driver != d
        train = CleanLaps(*(getattr(data, f.name)[rest] for f in fields(CleanLaps)))
        seen = set(train.compound.tolist())
        summary = fit_tyres(train, model.cars, {c: ages.get(c, 0) for c in DRY_COMPOUNDS})[0]
        usable = [c for c, v in summary.items() if v["usable"]]
        beta = fit_huber(full[rest], y[rest], np.ones(rest.sum()))
        beta_plain = fit_huber(plain[rest], y[rest], np.ones(rest.sum()))
        for scope, allowed in (("in_scope", usable), ("every_lap", sorted(seen))):
            test = ~rest & np.isin(data.compound, allowed)
            if scope == "every_lap" and test.sum() < np.sum(~rest):
                test[:] = False  # a compound nobody else used has no estimate
            if test.sum() < MIN_HOLDOUT_LAPS:
                scores[scope].skipped += 1
                continue
            trend = len(drivers)
            scores[scope].add(
                {
                    "model": y[test] - full[test] @ beta,
                    "same_trend": y[test] - data.lap[test] * beta[trend],
                    "refit_trend": y[test] - data.lap[test] * beta_plain[trend],
                },
                data.stint[test],
                data.compound[test],
            )
    return {k: v.summary() for k, v in scores.items()}


def passes(model: RaceModel) -> tuple[list[float], list[bool]]:
    """Real chances to pass: modelled pace advantage and whether it happened.

    A chance is a green lap started less than ``PASS_RANGE_S`` behind a car, neither of
    them pitting, the car ahead not in trouble.
    """
    cross = model.crossing
    pace = np.full(cross.shape, np.nan)
    pit = model.pit
    for i, car in enumerate(model.cars):
        if car.tyre_issue is None:
            for s in car.stints:
                if s.compound in model.params:
                    off, deg = (v[0] for v in model.params[s.compound])
                    for n in range(s.lap_start, s.lap_end + 1):
                        pace[i, n] = model.pace[0, i] + off + deg * s.age(n)
    advantage, happened = [], []
    for n in range(3, cross.shape[1]):
        with np.errstate(invalid="ignore"):
            gap = cross[:, None, n - 1] - cross[None, :, n - 1]
            ok = (gap > 0) & (gap < PASS_RANGE_S)
        for d, c in np.argwhere(ok):
            faster = pace[c, n] - pace[d, n]
            if pit[d, n] or pit[c, n] or model.neutral[d, n] or model.trouble[c, n]:
                continue
            if np.isfinite(faster) and np.isfinite(cross[d, n] - cross[c, n]):
                advantage.append(float(faster))
                happened.append(bool(cross[d, n] < cross[c, n]))
    return advantage, happened


def pooled(rows: list[dict[str, Any]], scope: str) -> dict[str, Any]:
    """Averages over races, weighted by scored laps."""
    scored = [r["holdout"][scope] for r in rows if r["holdout"][scope]]
    if not scored:
        return {"races": 0}
    out: dict[str, Any] = {}
    for key in ("mae_s_per_lap", "within_stint_mae", "stint_step_mae"):
        part = [r for r in scored if r[key]["model"] is not None]
        weights = [r["laps"] for r in part]
        out[key] = {n: round(float(np.average([r[key][n] for r in part], weights=weights)), 3) for n in NAMES}
    return out | {
        "races": len(scored),
        "races_better": sum(r["beats_reference"] for r in scored),
        "drivers_tested": sum(r["drivers_tested"] for r in scored),
        "drivers_better": sum(r["drivers_better_than_refit_trend"] for r in scored),
    }


def pass_table(advantage: np.ndarray, happened: np.ndarray) -> list[dict[str, Any]]:
    """Pass rate per bin of modelled pace advantage."""
    table = []
    for lo, hi in zip(ADVANTAGE_BINS, ADVANTAGE_BINS[1:]):
        hit = (advantage >= lo) & (advantage < hi)
        table.append(
            {
                "from": lo, "to": hi, "chances": int(hit.sum()), "passes": int(happened[hit].sum()),
                "mean_advantage": round(float(advantage[hit].mean()), 2) if hit.any() else None,
                "pass_rate": round(float(happened[hit].mean()), 3) if hit.any() else None,
            }
        )
    return table


def curve(table: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """Table as a non-decreasing curve (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [rate, weight, bins]
    used = [b for b in table if b["chances"]]
    for b in used:
        blocks.append([b["pass_rate"], b["chances"], 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            rate, weight, bins = blocks.pop()
            last = blocks[-1]
            blocks[-1] = [(last[0] * last[1] + rate * weight) / (last[1] + weight), last[1] + weight, last[2] + bins]
    return [b["mean_advantage"] for b in used], [b[0] for b in blocks for _ in range(int(b[2]))]


def check_passes(chances: dict[str, tuple[list[float], list[bool]]]) -> dict[str, Any]:
    """Pass-rate table, its stored copy and its leave-one-race-out stability.

    Every race is also predicted by the table of the other races. ``log_loss``
    compares that with the plain pass rate of those other races.
    """
    data = {k: (np.array(a, dtype=float), np.array(h, dtype=bool)) for k, (a, h) in chances.items()}
    everything = [np.concatenate([v[i] for v in data.values()]) for i in range(2)]
    table = pass_table(*everything)
    x, rate = curve(table)
    folds, losses, plain = [], [], []
    per_race = []
    for name, (adv, hap) in data.items():
        rest = [np.concatenate([v[i] for k, v in data.items() if k != name]) for i in range(2)]
        fold = pass_table(*rest)
        folds.append(fold)
        p = np.clip(np.interp(adv, *curve(fold)), 1e-3, 1 - 1e-3)
        base = float(rest[1].mean())
        losses += (-np.where(hap, np.log(p), np.log(1 - p))).tolist()
        plain += (-np.where(hap, np.log(base), np.log(1 - base))).tolist()
        per_race.append({"circuit": name, "chances": len(adv), "passes": int(hap.sum()), "predicted_passes": round(float(p.sum()), 1)})
    for k, row in enumerate(table):
        rates = [f[k]["pass_rate"] for f in folds if f[k]["pass_rate"] is not None]
        row["leave_one_race_out_min"], row["leave_one_race_out_max"] = min(rates), max(rates)
    stored = [tuple(p) for p in PASS_RATE]
    measured = [(a, round(r, 3)) for a, r in zip(x, rate)]
    return {
        "bins": table, "stored_table_is_current": stored == measured, "measured_table": measured,
        "log_loss": round(float(np.mean(losses)), 4), "log_loss_constant_rate": round(float(np.mean(plain)), 4),
        "left_out_races": per_race,
    }


def verdict(rows: list[dict[str, Any]], overall: dict[str, Any]) -> str:
    """Pass or STOP on the scored scope, plus what the wider scope shows."""
    scope, wide = overall["supported_in_scope"], overall["supported_every_lap"]
    ok = scope["races"] > 0 and scope["mae_s_per_lap"]["model"] < scope["mae_s_per_lap"]["refit_trend"] and all(r["identity"] for r in rows)
    text = (
        f"PASS on compounds the simulator allows ({scope['mae_s_per_lap']['model']} against {scope['mae_s_per_lap']['refit_trend']} s/lap)."
        if ok else "STOP: the tyre model does not beat the reference or identity fails."
    )
    if not wide["races"] or wide["mae_s_per_lap"]["model"] <= wide["mae_s_per_lap"]["refit_trend"]:
        return text
    text += f" Scored on every clean lap the pooled model LOSES ({wide['mae_s_per_lap']['model']} against {wide['mae_s_per_lap']['refit_trend']} s/lap)."
    # Name a cause only if removing that race really turns the result.
    worst = max((r for r in rows if r["holdout"]["every_lap"]), key=lambda r: r["holdout"]["every_lap"]["mae_s_per_lap"]["model"])
    errors = worst["holdout"]["every_lap"]["model_mae_by_compound"]
    refused = [c["compound"] for c in worst["compounds"] if not c["usable"] and c["compound"] in errors]
    rest = pooled([r for r in rows if r is not worst], "every_lap")
    if refused and rest["mae_s_per_lap"]["model"] < rest["mae_s_per_lap"]["refit_trend"]:
        text += (
            f" The cause is one compound the simulator refuses: {', '.join(refused)} at {worst['circuit']}. Without that race every lap"
            f" scores {rest['mae_s_per_lap']['model']} against {rest['mae_s_per_lap']['refit_trend']} s/lap."
        )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    year = parser.parse_args().year
    begin = time.time()
    sessions = read(f"sessions_year={year}")
    races = [s for s in sessions if s["session_name"] == "Race" and not s.get("is_cancelled")]
    rows, chances, ratios = [], {}, []
    for s in sorted(races, key=lambda r: r["date_start"]):
        model = load_race(s, sessions)
        row = {
            "session_key": s["session_key"], "circuit": s["circuit_short_name"], "supported": model.supported, "reason": model.reason,
            "identity": identity(model) if model.supported else None,
            "editable_drivers": sum(d["editable"] for d in model.public["drivers"]),
            "rule_breaks": rule_breaks(model), "holdout": holdout(model),
            "compounds": [{k: v for k, v in c.items() if k != "curve"} for c in model.public["compounds"]],
            "pit_loss": model.pit_loss,
        }
        rows.append(row)
        if model.supported:
            chances[row["circuit"]] = passes(model)
            if model.pit_loss["neutral_source"] == "measured":
                ratios.append(model.pit_loss["neutral_s"] / model.pit_loss["green_s"])
        print(f"{row['circuit']:<20} {'OK' if model.supported else 'NO: ' + model.reason[:100]}  identity={row['identity']} editable={row['editable_drivers']}")
        for scope, h in row["holdout"].items():
            if h:
                print(
                    f"    {scope:<9} mae {h['mae_s_per_lap']}  step {h['stint_step_mae']}  "
                    f"better for {h['drivers_better_than_refit_trend']}/{h['drivers_tested']} drivers"
                )
        for text in row["rule_breaks"]:
            print("   rule table refuses a real strategy:", text)

    supported = [r for r in rows if r["supported"]]
    overall = {f"{name}_{scope}": pooled(part, scope) for name, part in (("supported", supported), ("all", rows)) for scope in ("in_scope", "every_lap")}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "year": year,
        "verdict": verdict(supported, overall),
        "races": len(rows), "supported": len(supported), "overall": overall,
        "overtaking": check_passes(chances),
        "neutral_loss_ratio_median": round(float(np.median(ratios)), 3) if ratios else None,
        "neutral_loss_ratio_is_current": bool(ratios) and round(float(np.median(ratios)), 3) == NEUTRAL_LOSS_RATIO,
        "race_rows": rows,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACT_DIR / f"strategy_eval_{year}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("verdict", "races", "supported", "overall", "overtaking", "neutral_loss_ratio_median", "neutral_loss_ratio_is_current")}, indent=1))
    print(f"{path} written in {time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
