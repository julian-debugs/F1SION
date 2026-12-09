---
name: race-analysis
description: Investigate an F1 analytical question with F1SION's data — e.g. "why was Norris faster in sector 2 at Lusail", "how did the prediction for Zandvoort compare to the result", "long-run pace ranking for FP2". Combines verified OpenF1 data, F1 domain knowledge and sound statistics, and answers with evidence. Analysis only, no product code changes.
argument-hint: "<question, e.g. session/driver/circuit>"
---

# Race analysis

Question: $ARGUMENTS

This produces an **answer**, not a feature. Do not modify application code. If the analysis shows that a feature or fix is needed, propose it and offer `/feature-development`.

## 1. Pin down the question (you)
Identify the season, Grand Prix, session(s), drivers and metric. Resolve the `session_key` with the cached client (`OpenF1Client.get_sessions(year=...)`), or ask the user if it is ambiguous.

## 2. Gather and validate data
Simple, single-session questions: do it yourself with a short read-only Python snippet run from `backend/` with `.venv/bin/python`, using `app.data.openf1.OpenF1Client` (cache first). Keep scripts in the scratchpad, not the repo.
Multi-session or multi-season questions, or data not yet used by the app: delegate to `data-engineer` for extraction and validation.
Always report sample sizes, excluded laps (in/out, SC/VSC, deleted, traffic) and null values. Never fill gaps with invented numbers.

## 3. Domain interpretation → `f1-domain-expert` (when context matters)
Tyre compounds and age, fuel load, track evolution, SC timing, weather changes, penalties, strategy. Run steps 2 and 3 in parallel when the domain question does not depend on the data result.

## 4. Statistics (you, or `prediction-strategy` for prediction/simulation questions)
- Compare like with like: same compound and stint phase, representative laps only.
- Give spreads, not just means (median, IQR), and say when a difference is within the noise.
- Prediction back-tests: compare the predicted distribution with the actual result (where the actual position fell in the P10–P90 range), not just the point estimate.

## 5. Answer
1. **Answer** in 2–4 sentences.
2. **Evidence**: a table of key numbers, with the session, laps used and their sources.
3. **Context**: domain factors that explain or confound the result.
4. **Confidence & caveats**: data quality and assumptions, keeping actual results, predictions and simulations clearly labelled.
