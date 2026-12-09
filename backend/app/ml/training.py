"""Training targets, model rows, model selection and evaluation metrics.

Pure helpers shared by ``scripts/evaluate_model.py`` and
``scripts/train_model.py`` (and unit-tested offline). XGBoost is imported
lazily so this module loads without the native library.

Target definition (survivorship fix)
------------------------------------
The model is trained on every *starter*, not only classified finishers,
because inference scores every entrant including DNF-prone ones. The target
is the official finishing order extended to non-classified starters:

1. classified drivers keep their official ``position`` (this includes
   ``dnf=True`` rows that completed enough distance to be classified);
2. non-classified starters (``position`` is ``None``, not DNS/DSQ) follow,
   ordered by laps completed (more laps = better), as the FIA
   classification lists retirements;
3. DNS rows are placed last but are **excluded** from training and from the
   primary metric scope: not starting is unforeseeable label noise for a
   pre-race model (they appear only in the ``with_dns`` reporting scope);
4. DSQ rows are **excluded** entirely: disqualification is a post-race
   stewards' decision unrelated to race pace.

Ties are broken by driver number for determinism.
"""

from __future__ import annotations

import math
import platform
import statistics
from typing import Any, Iterable, Optional, Sequence

from app.ml.predictor import FEATURE_MEDIANS, ML_FEATURES, _ml_row, ml_scores

# ---------------------------------------------------------------------------
# Pre-declared ship criterion v2 (fixed by the orchestrator BEFORE the
# round-2 evaluation run, 2026-12-09). Judged on the 70/30 blend exactly as
# served by predict_race, primary scope = all starters excluding DNS.
# ---------------------------------------------------------------------------
SHIP_CRITERION = {
    "version": 2,
    "description": (
        "Ship only if ALL hold. (1) LOSO with nested selection: the blend beats the "
        "baseline on BOTH mean per-race Spearman (higher) and mean per-race rank-MAE "
        "(lower) in a strict majority of held-out seasons, and pooled Brier for P(win) "
        "and P(podium) are each at most 2% (relative) worse than the baseline's. "
        "(2) Forward chaining (train on strictly earlier seasons, held-out 2024, 2025, "
        "2026): pooled over those races the blend beats the baseline on BOTH mean "
        "per-race Spearman and rank-MAE, and pooled Brier(P(podium)) is at most 2% "
        "worse. All comparisons on unrounded values; scope = all starters excl. DNS."
    ),
    "primary_scope": "all (starters excluding DNS; DSQ excluded)",
    "metrics": ["spearman_all", "mae_rank_all"],
    "max_relative_brier_worsening": 0.02,
}

# Small, fixed hyper-parameter grid (selected by inner time-ordered CV only).
PARAM_GRID: list[dict[str, Any]] = [
    {"max_depth": depth, "n_estimators": trees, "learning_rate": 0.05, "min_child_weight": 5}
    for depth in (2, 3, 4)
    for trees in (150, 400)
]
# Feature-set ablation evaluated inside the same nested CV. The rain-free set
# is listed FIRST so ties go to it: ``rain`` is kept only if strictly better.
FEATURE_SETS: dict[str, list[str]] = {
    "no_rain": [f for f in ML_FEATURES if f != "rain"],
    "with_rain": list(ML_FEATURES),
}
FIXED_PARAMS: dict[str, Any] = {
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "reg:squarederror",
    "random_state": 4426,
    "n_jobs": 1,           # deterministic histogram building
    "tree_method": "hist",
}
SINGLE_SEASON_TRAIN_SHARE = 0.6  # inner time-ordered split when only one season is available


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def finishing_targets(results: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Maps driver_number -> {target, classified, status} for one race.

    ``status`` is ``classified``, ``not_classified`` or ``dns``. DSQ drivers
    are absent. See the module docstring for the ordering rules.
    """
    classified: list[tuple[int, int]] = []
    unclassified: list[tuple[int, int]] = []
    dns: list[int] = []
    for r in results:
        n = r.get("driver_number")
        if n is None or r.get("dsq"):
            continue
        if r.get("position") is not None:
            classified.append((int(r["position"]), int(n)))
        elif r.get("dns"):
            dns.append(int(n))
        else:
            unclassified.append((-(int(r.get("number_of_laps") or 0)), int(n)))

    out: dict[int, dict[str, Any]] = {}
    pos = 0
    for _, n in sorted(classified):
        pos += 1
        out[n] = {"target": pos, "classified": True, "status": "classified"}
    for _, n in sorted(unclassified):
        pos += 1
        out[n] = {"target": pos, "classified": False, "status": "not_classified"}
    for n in sorted(dns):
        pos += 1
        out[n] = {"target": pos, "classified": False, "status": "dns"}
    return out


def excluded_counts(results: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Number of DNS and DSQ rows in one race's results."""
    rows = list(results)
    return {
        "dsq": sum(1 for r in rows if r.get("dsq")),
        "dns": sum(1 for r in rows if r.get("dns") and not r.get("dsq") and r.get("position") is None),
    }


def race_examples(race: dict[str, Any], include_dns: bool = False) -> list[dict[str, Any]]:
    """Joins one collected race's driver features with its targets.

    Drivers without a target (DSQ, no result row) are dropped; DNS rows are
    dropped unless ``include_dns`` (reporting scope only, never training).
    """
    targets = finishing_targets(race["results"])
    rows = []
    for d in race["drivers"]:
        t = targets.get(d.get("driver_number"))
        if t is None or (t["status"] == "dns" and not include_dns):
            continue
        rows.append({**d, **t})
    return rows


# ---------------------------------------------------------------------------
# Imputation, model rows, fitting
# ---------------------------------------------------------------------------

def training_medians(drivers: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Medians of each non-rain feature over the *training* rows only.

    Falls back to ``FEATURE_MEDIANS`` for a feature that is never observed.
    """
    rows = list(drivers)
    medians: dict[str, float] = {}
    for name in ML_FEATURES:
        if name == "rain":
            continue
        values = sorted(float(d[name]) for d in rows if d.get(name) is not None)
        if not values:
            medians[name] = float(FEATURE_MEDIANS.get(name, 11.0))
            continue
        mid = len(values) // 2
        medians[name] = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0
    return medians


def model_matrix(
    races: Sequence[dict[str, Any]],
    medians: dict[str, float],
    features: Optional[Sequence[str]] = None,
) -> tuple[list[list[float]], list[float]]:
    """Model rows (shared ``_ml_row``, restricted to ``features``) and targets."""
    features = list(features or ML_FEATURES)
    idx = [ML_FEATURES.index(f) for f in features]
    X: list[list[float]] = []
    y: list[float] = []
    for race in races:
        rain = bool(race["context"].get("rain"))
        for ex in race_examples(race):
            full = _ml_row(ex, rain, medians)
            X.append([full[i] for i in idx])
            y.append(float(ex["target"]))
    return X, y


def fit_model(X: list[list[float]], y: list[float], params: dict[str, Any]) -> Any:
    """Fits a seeded XGBRegressor with ``params`` on top of ``FIXED_PARAMS``."""
    from xgboost import XGBRegressor

    model = XGBRegressor(**FIXED_PARAMS, **params)
    model.fit(X, y, verbose=False)
    return model


def make_bundle(
    model: Any,
    medians: dict[str, float],
    params: dict[str, Any],
    extra: Optional[dict[str, Any]] = None,
    features: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Artifact bundle; keeps the ``model``/``feature_names`` contract of load_model."""
    return {
        "model": model,
        "feature_names": list(features or ML_FEATURES),
        "feature_medians": dict(medians),
        "params": {**FIXED_PARAMS, **params},
        "target": "finishing order of starters incl. non-classified (DNS and DSQ excluded)",
        "versions": library_versions(),
        **(extra or {}),
    }


def fit_bundle(train_races: Sequence[dict[str, Any]], params: dict[str, Any], features: Sequence[str]) -> dict[str, Any]:
    """Medians from ``train_races`` only, then a fitted bundle."""
    medians = training_medians(ex for r in train_races for ex in race_examples(r))
    X, y = model_matrix(train_races, medians, features)
    return make_bundle(fit_model(X, y, params), medians, params, features=features)


def xgb_positions(bundle: dict[str, Any], race: dict[str, Any]) -> dict[int, float]:
    drivers = [d for d in race["drivers"] if d.get("driver_number") is not None]
    scores, _ = ml_scores(bundle, drivers, bool(race["context"].get("rain")))
    return scores


def _inner_folds(by_season: dict[int, list[dict[str, Any]]]) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    seasons = sorted(by_season)
    if len(seasons) >= 2:
        return [
            ([r for s in seasons if s != held for r in by_season[s]], list(by_season[held]))
            for held in seasons
        ]
    races = sorted(by_season[seasons[0]], key=lambda r: r.get("date") or "")
    cut = max(1, int(len(races) * SINGLE_SEASON_TRAIN_SHARE))
    return [(races[:cut], races[cut:])]


def select_model(
    by_season: dict[int, list[dict[str, Any]]],
    feature_sets: Optional[dict[str, list[str]]] = None,
) -> dict[str, Any]:
    """Nested selection of (feature set, params) on the given seasons only.

    Inner leave-one-season-out when >= 2 seasons, otherwise one time-ordered
    split inside the season. Criterion: lowest mean per-race rank-MAE (all
    starters excl. DNS) of the raw XGBoost; earlier candidates win ties
    (``no_rain`` before ``with_rain``, smaller trees first).
    """
    feature_sets = feature_sets or FEATURE_SETS
    folds = _inner_folds(by_season)
    scores = []
    for set_name, features in feature_sets.items():
        for params in PARAM_GRID:
            vals = []
            for train, valid in folds:
                bundle = fit_bundle(train, params, features)
                per_race = [race_metrics(xgb_positions(bundle, r), race_examples(r)) for r in valid]
                vals.append(mean_metric(per_race, "mae_rank_all"))
            scores.append({"feature_set": set_name, "params": params, "inner_mae_rank_all": statistics.fmean(vals)})
    best = min(scores, key=lambda s: s["inner_mae_rank_all"])
    by_set = {
        name: min(s["inner_mae_rank_all"] for s in scores if s["feature_set"] == name) for name in feature_sets
    }
    return {
        "feature_set": best["feature_set"],
        "features": list(feature_sets[best["feature_set"]]),
        "params": dict(best["params"]),
        "inner_scheme": "leave-one-season-out" if len(by_season) >= 2 else "time-ordered split within season",
        "best_inner_mae_rank_by_feature_set": by_set,
        "grid": scores,
    }


def library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for mod in ("xgboost", "sklearn", "numpy", "pandas"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versions[mod] = "unavailable"
    return versions


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks with ties sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation (Pearson on average ranks); None if undefined."""
    if len(a) != len(b) or len(a) < 2:
        return None
    ra, rb = average_ranks(a), average_ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return cov / math.sqrt(va * vb)


def top_k_overlap(predicted: Sequence[float], actual: Sequence[float], k: int) -> Optional[float]:
    """Share of the actual top-k found in the predicted top-k (ties by index)."""
    if len(predicted) < k or len(actual) < k:
        return None
    p = set(sorted(range(len(predicted)), key=lambda i: (predicted[i], i))[:k])
    a = set(sorted(range(len(actual)), key=lambda i: (actual[i], i))[:k])
    return len(p & a) / k


def brier(probs: Sequence[float], outcomes: Sequence[int]) -> Optional[float]:
    """Mean squared error of probabilities against 0/1 outcomes."""
    if not probs:
        return None
    return sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)


RELIABILITY_EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0000001)


def reliability(
    probs: Sequence[float], outcomes: Sequence[int], edges: Sequence[float] = RELIABILITY_EDGES
) -> list[dict[str, Any]]:
    """Reliability table: mean forecast vs observed frequency per bucket."""
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, p in enumerate(probs) if lo <= p < hi]
        if not idx:
            table.append({"bin": [lo, min(hi, 1.0)], "n": 0, "mean_p": None, "observed": None})
            continue
        table.append(
            {
                "bin": [lo, min(hi, 1.0)],
                "n": len(idx),
                "mean_p": round(sum(probs[i] for i in idx) / len(idx), 4),
                "observed": round(sum(outcomes[i] for i in idx) / len(idx), 4),
            }
        )
    return table


METRIC_SCOPES = ("all", "classified", "with_dns")


def race_metrics(predicted: dict[int, float], examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-race positional metrics for one method.

    ``predicted`` maps driver_number -> expected position (lower = better).
    Scopes: ``all`` = starters excl. DNS (primary), ``classified`` =
    classified finishers only, ``with_dns`` = incl. DNS rows (if present in
    ``examples``). Targets are re-ranked within the scope. ``mae_rank``
    compares within-race predicted ranks with the target (fair between a
    shrinking regressor and evenly spread baseline positions); ``mae_raw``
    uses the predicted value as-is.
    """
    out: dict[str, Any] = {}
    for scope in METRIC_SCOPES:
        rows = [
            e for e in examples
            if e["driver_number"] in predicted
            and (
                scope == "with_dns"
                or (scope == "all" and e.get("status") != "dns")
                or (scope == "classified" and e["classified"])
            )
        ]
        if len(rows) < 3:
            continue
        pred = [predicted[e["driver_number"]] for e in rows]
        actual = [float(e["target"]) for e in rows]
        actual_rank = average_ranks(actual)
        pred_rank = average_ranks(pred)
        out[f"mae_raw_{scope}"] = sum(abs(p - a) for p, a in zip(pred, actual_rank)) / len(rows)
        out[f"mae_rank_{scope}"] = sum(abs(p - a) for p, a in zip(pred_rank, actual_rank)) / len(rows)
        out[f"spearman_{scope}"] = spearman(pred, actual)
        out[f"top3_{scope}"] = top_k_overlap(pred, actual, 3)
        out[f"top10_{scope}"] = top_k_overlap(pred, actual, 10)
        out[f"n_{scope}"] = len(rows)
    return out


def mean_metric(per_race: Iterable[dict[str, Any]], key: str) -> Optional[float]:
    vals = [m[key] for m in per_race if m.get(key) is not None]
    return statistics.fmean(vals) if vals else None


# ---------------------------------------------------------------------------
# Ship decision (pure; fed with unrounded values)
# ---------------------------------------------------------------------------

def _beats(cand: Optional[float], ref: Optional[float], higher_is_better: bool) -> bool:
    if cand is None or ref is None:
        return False  # an undefined mean can never count as an improvement
    return cand > ref if higher_is_better else cand < ref


def _brier_ok(cand: Optional[float], ref: Optional[float], tol: float) -> bool:
    return cand is not None and ref is not None and cand <= ref * (1 + tol)


def ship_decision(
    loso_seasons: dict[Any, dict[str, dict[str, Optional[float]]]],
    loso_brier: dict[str, dict[str, Optional[float]]],
    forward_pooled: Optional[dict[str, dict[str, Optional[float]]]],
    forward_brier: Optional[dict[str, dict[str, Optional[float]]]],
    tol: float = SHIP_CRITERION["max_relative_brier_worsening"],
) -> dict[str, Any]:
    """Applies SHIP_CRITERION v2.

    Args:
        loso_seasons: season -> {"blend": {spearman_all, mae_rank_all},
            "baseline": {...}} unrounded per-season means.
        loso_brier: {"blend": {brier_win, brier_podium}, "baseline": {...}}.
        forward_pooled: same shape as one season entry, pooled over all
            forward-chaining held-out races (None -> criterion fails).
        forward_brier: pooled forward Brier, same shape as ``loso_brier``.
    """
    per_season = []
    for season, m in sorted(loso_seasons.items()):
        sp = _beats(m["blend"].get("spearman_all"), m["baseline"].get("spearman_all"), True)
        mae = _beats(m["blend"].get("mae_rank_all"), m["baseline"].get("mae_rank_all"), False)
        per_season.append({"season": season, "spearman_better": sp, "mae_rank_better": mae})
    both = sum(1 for p in per_season if p["spearman_better"] and p["mae_rank_better"])
    loso_majority = bool(per_season) and both > len(per_season) / 2
    loso_calib = all(
        _brier_ok(loso_brier["blend"].get(k), loso_brier["baseline"].get(k), tol) for k in ("brier_win", "brier_podium")
    )
    fwd_sp = fwd_mae = fwd_calib = False
    if forward_pooled and forward_brier:
        fwd_sp = _beats(forward_pooled["blend"].get("spearman_all"), forward_pooled["baseline"].get("spearman_all"), True)
        fwd_mae = _beats(forward_pooled["blend"].get("mae_rank_all"), forward_pooled["baseline"].get("mae_rank_all"), False)
        fwd_calib = _brier_ok(forward_brier["blend"].get("brier_podium"), forward_brier["baseline"].get("brier_podium"), tol)
    conditions = {
        "loso_majority_both_metrics": loso_majority,
        "loso_brier_within_tolerance": loso_calib,
        "forward_spearman_better": fwd_sp,
        "forward_mae_rank_better": fwd_mae,
        "forward_brier_podium_within_tolerance": fwd_calib,
    }
    return {
        "ship": all(conditions.values()),
        "conditions": conditions,
        "loso_seasons_better_on_both": both,
        "loso_seasons_evaluated": len(per_season),
        "per_season": per_season,
    }
