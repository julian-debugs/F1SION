"""Trains the production F1SION race model -- only if the evaluation ships it.

Workflow (see ``scripts/evaluate_model.py``)::

    cd backend && .venv/bin/python scripts/ml_dataset.py      # collect (network, cached)
    cd backend && .venv/bin/python scripts/evaluate_model.py  # time-ordered CV + verdict
    cd backend && .venv/bin/python scripts/train_model.py     # final artifact if verdict == ship

The final model is trained on every complete season in the evaluation
report, with exactly the feature set and hyper-parameters the evaluation
selected (``headline.final_model``; never re-selected here), imputation
medians computed from the
training rows and stored in the bundle, a fixed seed, and the CV report,
seasons, feature list, versions and data fetch dates embedded.

Without a ``ship`` verdict no artifact is written and the API keeps serving
the deterministic baseline. The pickle at ``app/ml/artifacts/race_model.pkl``
is a local, self-generated file (gitignored); it is only ever loaded from
there by ``predictor.load_model``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.ml.features import FEATURE_SCHEMA_VERSION  # noqa: E402
from app.ml.predictor import ARTIFACT_PATH, ML_FEATURES  # noqa: E402
from ml_dataset import load_dataset, select_grand_prix_races  # noqa: E402,F401  (re-exported)

REPORT_PATH = ARTIFACT_PATH.parent / "eval_report.json"


def refusal_reason(
    report: dict[str, Any],
    data: Optional[list[dict[str, Any]]],
    artifact_exists: bool,
) -> Optional[str]:
    """Why the final model must NOT be trained, or None when it may.

    Checks the verdict, the candidate feature list, the feature schema
    version (dataset vs report vs running code) and that the dataset was not
    re-collected after the evaluation (``fetched_at``). ``data`` may be None
    for the checks that do not need it.
    """
    if report.get("candidate_features") != ML_FEATURES:
        return "evaluation report was produced for a different feature list; re-run the evaluation"
    if report.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        return (
            f"report feature_schema_version {report.get('feature_schema_version')!r} != code "
            f"{FEATURE_SCHEMA_VERSION}; re-collect and re-evaluate"
        )
    if not report.get("verdict", {}).get("ship"):
        if artifact_exists:
            return (
                f"verdict is DO NOT SHIP but {ARTIFACT_PATH} exists - remove it so the served "
                "model matches the verdict"
            )
        return "evaluation verdict is DO NOT SHIP - no artifact written; the API keeps serving the baseline"
    if data is not None:
        versions = {s.get("feature_schema_version") for s in data}
        if versions != {FEATURE_SCHEMA_VERSION}:
            return f"dataset feature_schema_version {sorted(map(str, versions))} != code {FEATURE_SCHEMA_VERSION}"
        fetched = {str(s["season"]): s["fetched_at"] for s in data}
        if fetched != report.get("data_fetched_at"):
            return "dataset was re-collected after the evaluation (fetched_at differs); re-run the evaluation"
    return None


def write_artifact_atomically(bundle: dict[str, Any], path: Path) -> None:
    """Pickle to a temp file in the same directory, then os.replace (atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(bundle, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> None:
    # Heavy ML imports deferred so this module imports without XGBoost.
    from app.ml.training import fit_bundle, race_examples

    parser = argparse.ArgumentParser(description="Train the F1SION race model (gated by eval verdict)")
    parser.parse_args()

    if not REPORT_PATH.exists():
        sys.exit(f"No evaluation report at {REPORT_PATH}; run scripts/evaluate_model.py first.")
    report = json.loads(REPORT_PATH.read_text())
    reason = refusal_reason(report, None, ARTIFACT_PATH.exists())
    if reason:
        sys.exit(f"Refusing to train: {reason}. See {REPORT_PATH}")

    seasons = report["seasons"]
    data = load_dataset(seasons)
    reason = refusal_reason(report, data, ARTIFACT_PATH.exists())
    if reason:
        sys.exit(f"Refusing to train: {reason}.")
    fetched = {str(s["season"]): s["fetched_at"] for s in data}

    # Exactly the feature set and params the evaluation selected (no re-selection).
    final = report["headline"]["final_model"]
    races = [r for s in data for r in s["races"]]
    n_rows = sum(len(race_examples(r)) for r in races)
    print(f"Training final model on {n_rows} rows from {seasons}: {final['feature_set']} {final['params']}")
    bundle = fit_bundle(races, final["params"], final["features"])
    bundle.update(
        {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "seasons": seasons,
            "n_rows": n_rows,
            "n_races": len(races),
            "data_fetched_at": fetched,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "selection": final,
            "cv_report": {
                "ship_criterion": report["ship_criterion"],
                "headline": {k: v for k, v in report["headline"].items() if k != "final_model"},
                "generated_at": report["generated_at"],
            },
        }
    )
    write_artifact_atomically(bundle, ARTIFACT_PATH)
    print(f"Artifact saved: {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
