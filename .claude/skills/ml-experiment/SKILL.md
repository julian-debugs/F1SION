---
name: ml-experiment
description: Structured, reproducible ML experiment for F1SION's prediction models — dataset inspection, point-in-time feature engineering, time-ordered validation, leakage checks, comparison against the baseline and a naive benchmark, and a ship/no-ship verdict. Use when the user wants to train, tune, compare or evaluate a predictive model or test a new feature's value.
argument-hint: "<hypothesis or experiment goal>"
---

# ML experiment

Experiment goal: $ARGUMENTS

## 1. Frame the hypothesis (you)
Write it as: *"Changing X will improve metric M on target T versus the current approach, measured with split S."* Choose:
- **Target**: race finishing position, qualifying position or lap time.
- **Primary metric**: e.g. per-race Spearman ρ, positional MAE, or Brier score for P(podium).
- **Minimum meaningful improvement** (decided before seeing results).

## 2. Data inspection → `data-engineer` (read-only)
Seasons and sessions available in the cache, row counts, null rates per feature, unclassified/DNF handling, and data gaps. Do not start bulk live OpenF1 fetches without asking the user.

## 3. Experiment design and execution → `machine-learning`
Brief it with:
- **Point-in-time rule**: every feature uses only information available before the predicted session. Explicitly audit weather (`context.rain` currently includes race-session weather), grid (it must be final, post-penalty), form and track history.
- **Split**: time-ordered, either leave-one-season-out or rolling-origin by race. No random shuffling within a season.
- **Comparators**: the current `baseline_scores`, a naive "finish = grid" benchmark, and the candidate.
- **Reproducibility**: fixed seeds; record seasons, feature list, hyper-parameters, package versions and data date.
- Experiment scripts go in `backend/scripts/` only if they are worth keeping. Throwaway code goes in the scratchpad. Never commit caches or artifacts.
- Return the `machine-learning` output format: results table with spread across folds.

## 4. Integration review (only if the candidate wins)
- `prediction-strategy`: how the model feeds `predict_race` and the Monte-Carlo, and whether calibration holds.
- `f1-domain-expert`: are the features and their effects plausible (e.g. the grid effect by circuit, wet-race behaviour)?

## 5. Verdict (you)
Ship only if the improvement exceeds the pre-declared threshold, is consistent across folds, and passes the leakage checklist. Otherwise report a negative result. That is a valid outcome.
If shipping: `qa-testing` checks the API output still satisfies the numerical invariants, `code-reviewer` reviews the diff, and `documentation` records the methodology and metrics.

## Report to the user
Hypothesis → setup → results table (candidate vs baseline vs naive) → leakage checklist → verdict → reproduction command → limitations.
