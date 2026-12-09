---
name: release-review
description: Release-readiness check for the current branch or a given PR — runs the real build/import checks, independent code review, QA regression and numerical checks, documentation sync and a PR description draft, then returns a go/no-go report. Use before opening or merging a PR, or when the user asks "is this ready?".
argument-hint: "[PR number or branch; default: current branch vs main]"
---

# Release review

Target: $ARGUMENTS (if empty: current branch vs `main`)

## 1. Establish the change set (you)
- `git status`, `git log --oneline main..HEAD`, `git diff --stat main...HEAD`. For a PR number: `gh pr view <n>` and `gh pr diff <n>`.
- Uncommitted changes: list them and ask the user whether they belong in the release. Never stash, reset or discard them yourself.
- Check that nothing forbidden is staged or committed: `backend/cache/`, `fastf1_cache`, `scratchpad/`, `ml/artifacts/*.pkl`, `Formula1*` fonts, `.env`, `frontend/dist/`.

## 2. Automated checks (you, directly)
```bash
cd frontend && npm run build
cd backend && .venv/bin/python -c "import app.main" && .venv/bin/python -m compileall -q app scripts
```
Quote the results. There is no test suite, so say so in the report rather than implying that tests passed.

## 3. Parallel review (one message, run concurrently)
- `code-reviewer`: full diff review.
- `qa-testing`: regression and edge-case verification of the changed behaviour, including the prediction invariants if `ml/` changed.
- Add `f1-domain-expert` only if F1 logic or simulation assumptions changed. Add `architecture` only for structural changes (new modules, dependencies, contract redesign).

## 4. Documentation sync
If user-visible behaviour, endpoints or methodology changed and the docs were not updated, delegate to `documentation`. Check that the README roadmap checkboxes match reality.

## 5. Consolidate (you)
De-duplicate the findings, resolve conflicts between agents (state which you accepted and why), and rank them as blocker / major / minor.

## 6. Report and PR draft
- **Go / No-go**, with blockers listed first.
- Checks run and their results; what is untested.
- A draft PR title in Conventional Commits style and a body (summary, changes, verification, limitations).
- **Do not** push, open, comment on or merge a PR unless the user explicitly asks. Never push to `main` or force-push. If the user asks to open the PR, target `main` from the feature branch.
