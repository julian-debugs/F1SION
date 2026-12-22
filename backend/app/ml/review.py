"""Loads the season-review artifact written by ``scripts/season_review.py``.

The artifact is a local, gitignored backtest. A fresh clone has none.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def review_path(year: int) -> Path:
    """Location of the review artifact for ``year`` (``year`` is an int)."""
    return ARTIFACT_DIR / f"season_review_{int(year)}.json"


def load_review(year: int) -> dict[str, Any] | None:
    """Returns the stored review, or None when it was not generated."""
    path = review_path(year)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
