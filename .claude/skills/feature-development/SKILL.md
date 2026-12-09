---
name: feature-development
description: End-to-end workflow for building a new F1SION feature (analytics view, API endpoint, prediction capability, UI improvement). Scopes the work, checks data availability, plans file ownership, delegates implementation to the specialist agents, then verifies, reviews and documents. Use when the user asks to add or substantially change functionality spanning one or more layers.
argument-hint: "<feature description>"
---

# Feature development

Feature request: $ARGUMENTS

You (the main session) orchestrate. Agents do focused work in their own context. Skip any step that clearly does not apply, and say so.

## 1. Scope (you)
- Restate the feature as 3–6 concrete acceptance criteria, including which data category each output is: actual result, prediction, simulation or hypothetical.
- Classify it as **UI-only**, **backend/API**, **data**, **ML/prediction**, or **cross-cutting**.
- If the request is ambiguous in a way that changes the design, ask the user before delegating.
- Trivial changes (one file, obvious fix): implement directly, run the checks from step 5, and stop.

## 2. Investigate (read-only, in parallel where independent)
- New data needed → `data-engineer`: "Is X available for sessions Y? Return coverage, fields, nullability."
- Cross-cutting, new subsystem or new dependency → `architecture`: "Produce an impact map and ownership plan."
- Prediction or simulation semantics → `prediction-strategy` (methodology) and/or `f1-domain-expert` (realism of rules and assumptions).
Launch independent investigations in a single message so they run concurrently.

## 3. Plan (you)
Write a short plan listing work packages, each with **exactly one owner agent**, its files, its inputs (contracts from step 2) and its expected output. Order: data → ML/prediction → backend (schemas + `types/f1.ts` + `services/api.ts`) → UI. Packages that touch disjoint files may run in parallel. Packages that share a file (notably `ml/predictor.py`) run sequentially. Share the plan with the user if it is large or involves dependencies or breaking API changes.

## 4. Implement (delegate)
Give each agent a self-contained prompt with the goal, acceptance criteria, exact files it owns, the contract it must produce or consume, what it must not touch, and the output format it should return. Pass upstream outputs (e.g. the schema from `backend-engineer`) into downstream prompts.

## 5. Verify
- Run the real checks yourself or via `qa-testing`:
  - `cd frontend && npm run build`
  - `cd backend && .venv/bin/python -c "import app.main"`
- `qa-testing` validates the acceptance criteria, edge cases and numerical sanity. Existing suites: `cd backend && .venv/bin/python -m pytest -q` and `cd frontend && npm test`. New behaviour should get tests; report exactly what was verified and what was not.
- Fix loop: send defects back to the owning agent, not to a different one.

## 6. Review
- `code-reviewer` on the full diff (`git diff`). Add `f1-domain-expert` if F1 logic changed, and `architecture` only if the structure changed.
- Resolve blockers and majors, then re-verify.

## 7. Document and report
- `documentation` updates the README, roadmap checkbox or `docs/` if user-visible behaviour or the API changed.
- Report to the user: what was built, files changed, verification evidence, open issues and known limitations.
- Do not commit, push or open a PR unless the user asks. If they do, use a feature branch and Conventional Commits, and never touch `main` directly.
