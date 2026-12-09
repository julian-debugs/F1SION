"""F1SION hybrid race predictor.

Combines a transparent, deterministic baseline (weighted pace-index over
practice/qualifying deltas, long-run pace, track history and recent form)
with an optional trained XGBoost artifact. When a trained model is
usable for every driver, expected positions are a 70/30 blend of the
XGBoost estimate and the baseline; otherwise the baseline alone is used
— so predictions always work.

Positional uncertainty (P(win), P(podium), P(points)) is estimated with a
lightweight Monte-Carlo simulation over the pace scores.
"""

from __future__ import annotations

import logging
import pickle
import random
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "race_model.pkl"

from app.ml.features import F1_POINTS, FEATURE_SCHEMA_VERSION  # noqa: E402

# Weight of the XGBoost estimate in the served blend (the rest is the
# deterministic baseline). Single source for predict_race and the evaluation.
BLEND_ML_WEIGHT = 0.7
BLEND_BASELINE_WEIGHT = round(1.0 - BLEND_ML_WEIGHT, 6)  # exactly 0.3

# Component weights of the baseline pace-index. Each feature is normalised
# into a rank between 0 (fastest/best) and 1 (slowest/worst) among drivers
# that have the feature; missing features simply redistribute weight.
BASELINE_WEIGHTS = {
    "quali_delta": 0.40,
    "practice_delta": 0.20,
    "long_run_delta": 0.15,
    "track_avg_finish": 0.15,
    "form_avg_finish": 0.10,
}

RAIN_WEIGHTS = {
    "quali_delta": 0.25,
    "practice_delta": 0.15,
    "long_run_delta": 0.10,
    "track_avg_finish": 0.15,
    "form_avg_finish": 0.35,  # recent form carries more weight in the wet
}

BASE_SIGMA = 1.4    # rank-space noise, dry
RAIN_SIGMA = 2.2    # rank-space noise, wet
# Per-race chaos multiplier: every simulated race draws a chaos level in
# [0.4, 2.4] and scales that race's noise with it. Some races are
# processional (low chaos, results match pace), some are wild (safety cars,
# first-lap incidents, strategy luck) — midfield cars DO win those, which
# keeps P(win) for drivers outside the pace-top-3 realistically above zero.
CHAOS_MIN = 0.4
CHAOS_MAX = 2.4
BASE_DNF_RATE = 0.08

MONTE_CARLO_RUNS = 4000
MONTE_CARLO_SEED = 4426  # fixed seed -> deterministic responses


def _ranks(values: dict[int, float]) -> dict[int, float]:
    """Normalises values onto [0 (best), 1 (worst)] in rank space."""
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda kv: kv[1])
    n = max(len(ordered) - 1, 1)
    return {num: i / n for i, (num, _) in enumerate(ordered)}


def baseline_scores(
    drivers: list[dict[str, Any]], rain: bool
) -> tuple[dict[int, float], dict[int, list[str]], dict[int, list[dict[str, Any]]]]:
    """Computes the weighted pace-index and human-readable top factors.

    Returns:
        (scores, factors, composition) where scores maps driver_number ->
        pace index in [0, 1] (lower = better), factors maps driver_number
        -> list of short explanation strings ordered by influence, and
        composition maps driver_number -> one structured entry per model
        feature (ordered by absolute influence): feature key, label, the
        weight used, the normalised rank in [0, 1] (None when the feature
        was missing), the signed contribution relative to the midfield
        baseline of 0.5, and an ``available`` flag. Missing features are
        included with available=False — their weight was redistributed.
    """
    weights = RAIN_WEIGHTS if rain else BASELINE_WEIGHTS
    labels = {
        "quali_delta": "Qualifying pace",
        "practice_delta": "Practice pace (FP1–FP3)",
        "long_run_delta": "Long-run pace (practice)",
        "track_avg_finish": "Track history",
        "form_avg_finish": "Recent form",
    }

    rank_maps: dict[str, dict[int, float]] = {}
    raw_values: dict[str, dict[int, float]] = {}
    for feature in weights:
        values = {
            d["driver_number"]: d[feature]
            for d in drivers
            if d.get(feature) is not None
        }
        raw_values[feature] = values
        rank_maps[feature] = _ranks(values)

    n_drivers = len(drivers) or 1
    scores: dict[int, float] = {}
    factors: dict[int, list[str]] = {}
    composition: dict[int, list[dict[str, Any]]] = {}
    for d in drivers:
        n = d["driver_number"]
        total_weight = 0.0
        weighted_sum = 0.0
        contributions: list[tuple[float, str]] = []
        entries: list[dict[str, Any]] = []
        for feature, weight in weights.items():
            if n not in rank_maps[feature]:
                entries.append(
                    {
                        "feature": feature,
                        "label": labels[feature],
                        "weight": weight,
                        "rank": None,
                        "contribution": None,
                        "available": False,
                    }
                )
                continue  # missing feature -> weights redistribute
            rank = rank_maps[feature][n]
            weighted_sum += weight * rank
            total_weight += weight
            # Contribution relative to a mid-field baseline (0.5).
            gain = weight * (0.5 - rank)
            contributions.append((gain, labels[feature]))
            entries.append(
                {
                    "feature": feature,
                    "label": labels[feature],
                    "weight": weight,
                    "rank": rank,
                    "contribution": gain,
                    "available": True,
                }
            )
        scores[n] = weighted_sum / total_weight if total_weight else 1.0
        contributions.sort(key=lambda c: -abs(c[0]))
        factors[n] = [
            f"{'+' if gain > 0.02 else ('-' if gain < -0.02 else '±')} {label}"
            for gain, label in contributions[:3]
        ]
        entries.sort(key=lambda e: (not e["available"], -abs(e["contribution"] or 0.0)))
        composition[n] = entries
        if len(factors[n]) < len(weights) and n not in raw_values.get("track_avg_finish", {}):
            factors[n].append("~ no track history at this circuit")
    return scores, factors, composition


# ---------------------------------------------------------------------------
# Optional XGBoost artifact (trained via backend/scripts/train_model.py)
# ---------------------------------------------------------------------------

ML_FEATURES = [
    "grid_position",
    "quali_delta",
    "practice_delta",
    "long_run_delta",
    "track_races",
    "track_avg_finish",
    "track_best",
    "form_avg_finish",
    "rain",
]

# Single source of truth for the *fallback* imputation constants. Training
# (scripts/train_model.py) computes the medians of its own training rows and
# stores them in the artifact bundle as ``feature_medians``; inference prefers
# those and only falls back to these constants for older bundles or features
# the bundle does not cover. Imputation happens only inside the model input
# row: the feature bundle keeps ``None`` and ``data_quality`` stays visible.
FEATURE_MEDIANS: dict[str, float] = {
    "grid_position": 11.0,
    "quali_delta": 0.6,
    "practice_delta": 0.8,
    "long_run_delta": 0.7,
    "track_races": 0.0,
    "track_avg_finish": 11.0,
    "track_best": 9.0,
    "form_avg_finish": 11.0,
}
DEFAULT_FILL = 11.0  # last-resort fill for a feature without any median

# Human labels and static data lineage of every model feature, surfaced per
# driver as ``explanation.ml_inputs`` (what the XGBoost model actually saw).
# Labels reuse the baseline wording where a baseline feature exists; the
# sources describe how ``features.build_weekend_features`` derives each value.
ML_FEATURE_LABELS: dict[str, str] = {
    "grid_position": "Grid position",
    "quali_delta": "Qualifying pace",
    "practice_delta": "Practice pace (FP1–FP3)",
    "long_run_delta": "Long-run pace (practice)",
    "track_races": "Races at this circuit",
    "track_avg_finish": "Track history",
    "track_best": "Best finish at this circuit",
    "form_avg_finish": "Recent form",
    "rain": "Pre-race wet flag",
}
ML_FEATURE_SOURCES: dict[str, str] = {
    "grid_position": "Official starting grid, else qualifying result/lap order (see grid_source)",
    "quali_delta": "Grand Prix Qualifying best laps (gap to the fastest driver)",
    "practice_delta": "Practice sessions FP1–FP3 best laps (FP1 only on sprint weekends)",
    "long_run_delta": "Practice long-run pace (median of clean laps from lap 3, best session across FP1–FP3)",
    "track_races": "Previous seasons' Grand Prix races at this circuit (up to 3 seasons, from 2023)",
    "track_avg_finish": "Previous seasons' Grand Prix races at this circuit (up to 3 seasons, from 2023)",
    "track_best": "Previous seasons' Grand Prix races at this circuit (up to 3 seasons, from 2023)",
    "form_avg_finish": "Last 3 Grand Prix finishes this season before this race (Sprints excluded)",
    "rain": "Practice and GP Qualifying weather only (never the race)",
}


_MODEL_CACHE: dict[str, Any] = {"key": None, "bundle": None}


def _reject(reason: str) -> None:
    logger.warning("Ignoring model artifact %s: %s (serving baseline)", ARTIFACT_PATH, reason)


def _validate_bundle(bundle: Any) -> Optional[str]:
    """Returns a rejection reason, or None when the bundle is usable."""
    if not isinstance(bundle, dict):
        return f"bundle is {type(bundle).__name__}, expected dict"
    if "model" not in bundle or "feature_names" not in bundle:
        return "bundle lacks 'model' or 'feature_names'"
    names = bundle["feature_names"]
    if not isinstance(names, (list, tuple)) or not names or not set(names) <= set(ML_FEATURES):
        return f"feature_names {names!r} not a non-empty subset of ML_FEATURES"
    version = bundle.get("feature_schema_version")
    if version != FEATURE_SCHEMA_VERSION:
        return f"feature_schema_version {version!r} != running code {FEATURE_SCHEMA_VERSION}"
    verdict = ((bundle.get("cv_report") or {}).get("headline") or {}).get("verdict")
    if verdict != "ship":
        return f"embedded evaluation verdict is {verdict!r}, not 'ship' (stale or unevaluated artifact)"
    trained = (bundle.get("versions") or {}).get("xgboost")
    if trained:
        try:
            import xgboost

            if str(trained).split(".")[0] != str(xgboost.__version__).split(".")[0]:
                return f"trained with xgboost {trained}, installed {xgboost.__version__}"
        except Exception as exc:  # noqa: BLE001
            return f"xgboost unavailable: {exc!r}"
    return None


def load_model() -> Optional[dict[str, Any]]:
    """Loads the trained model artifact when present and valid.

    The pickle is only ever read from ``ARTIFACT_PATH``, a local file
    produced by ``scripts/train_model.py`` on this machine (gitignored,
    never committed or downloaded) -- unpickling untrusted files is unsafe.
    The result is cached by (path, mtime, size), so a retrained artifact is
    picked up without a restart. Rejected (logged, ignored) are bundles that
    are corrupt or not a dict, lack ``model``/``feature_names``, use unknown
    features, were built for another ``FEATURE_SCHEMA_VERSION``, do not
    embed a ``cv_report.headline.verdict == "ship"``, or were trained with
    another xgboost major version.
    """
    path = ARTIFACT_PATH
    try:
        stat = path.stat()
    except FileNotFoundError:
        _MODEL_CACHE.update(key=None, bundle=None)
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _MODEL_CACHE["key"] == key:
        return _MODEL_CACHE["bundle"]
    bundle: Optional[dict[str, Any]] = None
    try:
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        reason = _validate_bundle(loaded)
        if reason:
            _reject(reason)
        else:
            bundle = loaded
            logger.info(
                "Loaded model artifact %s (trained_at=%s, seasons=%s, features=%s)",
                path, bundle.get("trained_at"), bundle.get("seasons"), bundle.get("feature_names"),
            )
    except Exception as exc:  # noqa: BLE001
        _reject(f"unreadable/corrupt pickle ({exc!r})")
    _MODEL_CACHE.update(key=key, bundle=bundle)
    return bundle


def impute_value(name: str, medians: Optional[dict[str, float]] = None) -> float:
    """Fill value for a missing model feature (bundle medians first)."""
    if medians and medians.get(name) is not None:
        return float(medians[name])
    return float(FEATURE_MEDIANS.get(name, DEFAULT_FILL))


def _ml_input(
    name: str,
    d: dict[str, Any],
    rain: bool,
    medians: Optional[dict[str, float]] = None,
) -> tuple[float, bool, Optional[str]]:
    """One model input with its imputation lineage.

    Single code path behind both ``_ml_row`` (training + inference) and the
    per-driver ``ml_inputs`` explanation, so the two cannot drift.

    Returns:
        (model_input, imputed, fill) where ``fill`` is ``"training_median"``
        (bundle medians), ``"fallback_constant"`` (``FEATURE_MEDIANS`` /
        ``DEFAULT_FILL``) or ``None`` when the raw value was used. ``rain``
        comes from the weekend flag and is never imputed.
    """
    if name == "rain":
        return (1.0 if rain else 0.0), False, None
    value = d.get(name)
    if value is not None:
        return float(value), False, None
    fill = "training_median" if medians and medians.get(name) is not None else "fallback_constant"
    return impute_value(name, medians), True, fill


def _ml_row(
    d: dict[str, Any],
    rain: bool,
    medians: Optional[dict[str, float]] = None,
) -> list[float]:
    """Builds one model input row (``ML_FEATURES`` order) with imputation.

    Shared by training and inference so both impute identically. ``rain``
    is the weekend's pre-race wet flag (see ``features.build_weekend_features``).
    """
    return [_ml_input(name, d, rain, medians)[0] for name in ML_FEATURES]


def ml_input_lineage(
    d: dict[str, Any],
    rain: bool,
    medians: Optional[dict[str, float]],
    feature_names: Any,
) -> list[dict[str, Any]]:
    """Per-feature view of exactly what the model saw for one driver.

    One entry per ``ML_FEATURES`` name (in that order): raw ``value``
    (``None`` when missing; the 0/1 flag for ``rain``), the ``model_input``
    actually fed to the model, whether and how it was imputed, and whether
    the shipped model uses the feature at all (``feature_names``).
    """
    used = set(feature_names or [])
    entries: list[dict[str, Any]] = []
    for name in ML_FEATURES:
        model_input, imputed, fill = _ml_input(name, d, rain, medians)
        if name == "rain":
            value: Optional[float] = model_input
        else:
            raw = d.get(name)
            value = float(raw) if raw is not None else None
        entries.append(
            {
                "feature": name,
                "label": ML_FEATURE_LABELS.get(name, name),
                "source": ML_FEATURE_SOURCES.get(name, ""),
                "value": value,
                "model_input": model_input,
                "imputed": imputed,
                "fill": fill,
                "used_by_model": name in used,
            }
        )
    return entries


def ml_scores(
    bundle: dict[str, Any], drivers: list[dict[str, Any]], rain: bool
) -> tuple[dict[int, float], bool]:
    """Predicts expected finishing positions with the trained model.

    Returns (scores, usable). ``usable`` is False when the model cannot
    produce a prediction for any driver, letting the caller fall back to
    the deterministic baseline.
    """
    try:
        model = bundle["model"]
        names = bundle["feature_names"]
        medians = bundle.get("feature_medians")
        rows = []
        usable_numbers = []
        for d in drivers:
            row_dict = dict(zip(ML_FEATURES, _ml_row(d, rain, medians)))
            try:
                rows.append([row_dict[f] for f in names])
                usable_numbers.append(d["driver_number"])
            except KeyError:
                continue  # artifact trained on a different feature set
        if not rows:
            return {}, False
        preds = model.predict(rows)
        scores = {n: float(p) for n, p in zip(usable_numbers, preds)}
        return scores, len(scores) == len(drivers)
    except Exception:
        return {}, False


def _percentile(sorted_values: list[int], q: float) -> Optional[float]:
    """Linear-interpolated percentile of an ascending list, or None if empty."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = (q / 100.0) * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def monte_carlo(
    expected_positions: dict[int, float],
    rain: bool,
    runs: int = MONTE_CARLO_RUNS,
    dnf_rates: Optional[dict[int, float]] = None,
) -> dict[int, dict[str, Any]]:
    """Samples finishing orders around the expected position of each driver.

    DNFs remove a driver from the positional competition (they still get
    ordered among the DNF tail). Aggregates P(win), P(podium), P(points),
    expected championship points per driver, plus the full simulated
    finish-position distribution (P1–P20 histogram, P10/P25/P50/P75/P90
    percentiles of the classified result and the realised DNF share) for
    the transparency views.
    """
    rng = random.Random(MONTE_CARLO_SEED)  # fixed seed -> deterministic responses
    sigma = RAIN_SIGMA if rain else BASE_SIGMA
    dnf_rates = dnf_rates or {}

    counts: dict[int, list[float]] = {n: [0.0, 0.0, 0.0, 0.0] for n in expected_positions}
    point_tally: dict[int, float] = {n: 0.0 for n in expected_positions}
    finish_positions: dict[int, list[int]] = {n: [] for n in expected_positions}
    driver_numbers = list(expected_positions)

    for _ in range(runs):
        # Every race gets its own chaos level: processional races keep the
        # field close to the expected order, chaotic ones scatter it widely.
        chaos = CHAOS_MIN + (CHAOS_MAX - CHAOS_MIN) * rng.random()
        race_sigma = sigma * chaos
        sampled: dict[int, float] = {}
        for n in driver_numbers:
            if rng.random() < dnf_rates.get(n, BASE_DNF_RATE):
                sampled[n] = 1_000.0 + expected_positions[n]  # DNF tail
            else:
                sampled[n] = max(1.0, rng.gauss(expected_positions[n], race_sigma))
        order = sorted(sampled, key=sampled.get)  # type: ignore[arg-type]
        for pos, n in enumerate(order, start=1):
            finish = sampled[n]
            if finish > 999:  # DNF
                continue
            finish_positions[n].append(pos)
            if pos == 1:
                counts[n][0] += 1
            if pos <= 3:
                counts[n][1] += 1
            if pos <= 10:
                counts[n][2] += 1
                point_tally[n] += _points_for(pos)

    field_size = len(driver_numbers)
    result: dict[int, dict[str, Any]] = {}
    for n, (wins, podiums, points_top10, _) in counts.items():
        finishes = sorted(finish_positions[n])
        result[n] = {
            "p_win": wins / runs,
            "p_podium": podiums / runs,
            "p_points": points_top10 / runs,
            "expected_points": point_tally[n] / runs,
            "p_dnf": 1.0 - len(finishes) / runs,
            # One bin per grid slot of THIS field (P1..PN; 22 cars from 2026).
            "position_histogram": [finishes.count(p) / runs for p in range(1, field_size + 1)],
            "position_percentiles": {
                "p10": _percentile(finishes, 10),
                "p25": _percentile(finishes, 25),
                "p50": _percentile(finishes, 50),
                "p75": _percentile(finishes, 75),
                "p90": _percentile(finishes, 90),
            },
        }
    return result


def _points_for(position: int) -> int:
    """Championship points for a finishing position (fast-f1 style table)."""
    return F1_POINTS[position - 1] if 1 <= position <= len(F1_POINTS) else 0


# ---------------------------------------------------------------------------
# Public orchestration
# ---------------------------------------------------------------------------

async def predict_race(features: dict[str, Any]) -> dict[str, Any]:
    """Turns a weekend feature bundle into the final prediction payload.

    Hybrid strategy: when the XGBoost artifact is usable for every driver,
    expected positions are a 70/30 ML/baseline blend; if it is missing or
    unusable for any driver, the whole race falls back to the deterministic
    baseline (no partial merge).
    """
    drivers: list[dict[str, Any]] = [
        d for d in features["drivers"] if d.get("driver_number") is not None
    ]
    rain = bool(features["context"].get("rain"))
    weights_active = RAIN_WEIGHTS if rain else BASELINE_WEIGHTS

    base_scores, factors, composition = baseline_scores(drivers, rain)

    bundle = load_model()
    ml_used = False
    raw_baseline_positions = {
        n: 1.0 + s * (len(drivers) - 1) for n, s in base_scores.items()
    }
    expected_positions = dict(raw_baseline_positions)
    ml_positions: dict[int, float] = {}
    ml_inputs: dict[int, list[dict[str, Any]]] = {}

    if bundle:
        ml, usable = ml_scores(bundle, drivers, rain)
        if usable:
            ml_used = True
            ml_positions = {n: float(ml[n]) for n in expected_positions}
            # Transparency: exactly what the model saw (same imputation path).
            ml_inputs = {
                d["driver_number"]: ml_input_lineage(
                    d, rain, bundle.get("feature_medians"), bundle.get("feature_names")
                )
                for d in drivers
            }
            # Blend the learned estimate with the baseline (70/30) for
            # robustness on brand-new weekends with sparse features.
            for n in expected_positions:
                expected_positions[n] = BLEND_ML_WEIGHT * ml[n] + BLEND_BASELINE_WEIGHT * expected_positions[n]

    # Per-driver DNF rate from the current season's session results, shrunk
    # toward the fleet baseline (races are few — one DNS/DNF must not imply
    # a 33% failure probability) and clamped to a sane band.
    dnf_rates: dict[int, float] = {}
    dnf_detail: dict[int, dict[str, Any]] = {}
    for d in drivers:
        n = d["driver_number"]
        rate = d.get("dnf_rate")
        races = d.get("dnf_races") or 0
        if isinstance(rate, (int, float)) and rate is not None and races:
            prior_weight = 10.0
            smoothed = (float(rate) * races + BASE_DNF_RATE * prior_weight) / (
                races + prior_weight
            )
            clamped = not (0.03 <= smoothed <= 0.35)
            smoothed = min(max(smoothed, 0.03), 0.35)
            dnf_rates[n] = smoothed
            dnf_detail[n] = {
                "raw_rate": float(rate),
                "races": races,
                "smoothed": smoothed,
                "clamped": clamped,
            }
        else:
            dnf_rates[n] = BASE_DNF_RATE
            dnf_detail[n] = {
                "raw_rate": None,
                "races": races,
                "smoothed": BASE_DNF_RATE,
                "clamped": False,
            }
    sim = monte_carlo(expected_positions, rain, dnf_rates=dnf_rates)

    predictions = []
    for d in sorted(drivers, key=lambda d: expected_positions.get(d["driver_number"], 99)):
        n = d["driver_number"]
        stats = sim.get(n, {})
        predictions.append(
            {
                **d,
                "predicted_position": round(expected_positions.get(n, 99.0), 1),
                "p_win": stats.get("p_win", 0.0),
                "p_podium": stats.get("p_podium", 0.0),
                "p_points": stats.get("p_points", 0.0),
                "expected_points": stats.get("expected_points", 0.0),
                "top_factors": factors.get(n, []),
                "dnf_risk": dnf_rates.get(n, BASE_DNF_RATE),
                "explanation": {
                    "basis": "blend" if ml_used else "baseline",
                    "score": base_scores.get(n),
                    "raw_baseline_position": raw_baseline_positions.get(n),
                    "ml_position": ml_positions.get(n) if ml_used else None,
                    "ml_inputs": ml_inputs.get(n) if ml_used else None,
                    "score_composition": composition.get(n, []),
                    "dnf": dnf_detail.get(n, {}),
                    "sim": {
                        "p_dnf": stats.get("p_dnf", 0.0),
                        "histogram": stats.get("position_histogram", []),
                        "percentiles": stats.get("position_percentiles", {}),
                    },
                },
            }
        )

    source = "xgboost + baseline blend" if ml_used else "deterministic baseline"
    engine = {
        "model_source": source,
        "ml_used": ml_used,
        "blend": {"ml": BLEND_ML_WEIGHT, "baseline": BLEND_BASELINE_WEIGHT} if ml_used else None,
        "mode": "rain" if rain else "dry",
        "weights": weights_active,
        "sigma": RAIN_SIGMA if rain else BASE_SIGMA,
        "chaos": {"min": CHAOS_MIN, "max": CHAOS_MAX},
        "mc_runs": MONTE_CARLO_RUNS,
        "seed": MONTE_CARLO_SEED,
        "dnf_base_rate": BASE_DNF_RATE,
        "dnf_shrink_prior": 10.0,
    }
    return {
        "context": {**features["context"], "model_source": source, "engine": engine},
        "predictions": predictions,
    }
