# F1SION Agent Architecture

How Claude Code works on F1SION: a main session that orchestrates, ten specialised subagents, and four workflow skills. Everything uses native Claude Code features (`.claude/agents/`, `.claude/skills/`, `CLAUDE.md`). There is no custom orchestration code.

## 1. Components

| Layer | Where | Purpose |
|---|---|---|
| Project instructions | `CLAUDE.md` | Stack, checks, conventions, data integrity, git safety, agent roster. Loaded into every session. |
| Orchestrator | the main Claude Code session | Breaks work down, delegates, runs work in parallel, verifies and reports. There is no orchestrator subagent. |
| Subagents | `.claude/agents/*.md` | Specialists, each with its own context window, model and tool set. |
| Skills | `.claude/skills/*/SKILL.md` | Repeatable workflows (`/feature-development`, `/ml-experiment`, `/race-analysis`, `/release-review`) that tell the orchestrator which agents to use and in what order. |

## 2. Roster, models and ownership

| Agent | Model | Writes to | Typical trigger |
|---|---|---|---|
| `architecture` | opus | — (read-only) | cross-cutting changes, new subsystems, new dependencies, ADRs |
| `ui-ux` | sonnet | `frontend/**` | components, charts, layout, responsiveness, a11y |
| `backend-engineer` | sonnet | `backend/app/main.py`, `api/`, `models/schemas.py`, plus contract sync in `frontend/src/types/f1.ts` and `services/api.ts` | endpoints, schemas, API errors and performance |
| `data-engineer` | sonnet | `backend/app/data/**` | OpenF1 endpoints, caching, data availability and validation |
| `machine-learning` | opus | `ml/features.py`, XGBoost section of `ml/predictor.py`, `scripts/train_model.py`, `ml/artifacts/` | features, training, validation, leakage audits |
| `prediction-strategy` | opus | baseline / Monte-Carlo / `predict_race` section of `ml/predictor.py`, future strategy modules | methodology, simulation, back-testing, uncertainty |
| `f1-domain-expert` | sonnet | — (read-only) | F1 rules, timing, tyres and strategy realism review |
| `qa-testing` | sonnet | test code (once a framework is approved) | verification after implementation |
| `code-reviewer` | sonnet | — (read-only) | review of diffs and PRs |
| `documentation` | haiku | `README.md`, `docs/**` | doc updates after behaviour changes |

**One owner per file.** `ml/predictor.py` has two owners by section, so `machine-learning` and `prediction-strategy` never run on it at the same time. The API contract (`schemas.py` ↔ `types/f1.ts` ↔ `services/api.ts`) is changed by `backend-engineer` in a single change set. `ui-ux` consumes it.

### Model strategy
- Opus goes to agents whose mistakes are expensive and hard to spot: architecture, ML methodology and prediction/simulation design.
- Sonnet covers implementation, review and QA. Haiku handles documentation.
- Aliases (`opus`, `sonnet`, `haiku`) resolve to the newest model available to your account.
- **Main session:** use `/model opus` for multi-agent sessions (planning and consolidation quality matters). Use `/model sonnet` for routine single-area work to save usage. No project-level `model` setting is pinned, so you choose per session.
- Usage is not unlimited on Pro/Max plans. Every subagent call costs a fresh context, and the three Opus agents cost the most, so delegate to them only for real methodology or design questions.

## 3. Tool permissions (least privilege)

| Agent | Read/Grep/Glob | Bash | Edit/Write | Web | Agent (spawn) |
|---|---|---|---|---|---|
| architecture | ✓ | inspection only* | — | ✓ | — |
| ui-ux | ✓ | ✓ | ✓ | — | — |
| backend-engineer | ✓ | ✓ | ✓ | — | — |
| data-engineer | ✓ | ✓ | ✓ | WebFetch | — |
| machine-learning | ✓ | ✓ | ✓ | — | — |
| prediction-strategy | ✓ | ✓ | ✓ | — | — |
| f1-domain-expert | ✓ | inspection only* | — | ✓ | — |
| qa-testing | ✓ | ✓ | ✓ (tests only*) | — | — |
| code-reviewer | ✓ | read-only git/gh only* | — | — | — |
| documentation | ✓ | — | ✓ (docs only*) | — | — |

\* Claude Code's `tools` field cannot restrict Bash to command patterns, and it cannot restrict Edit/Write to paths. Those limits are enforced by each agent's instructions. No agent sets `permissionMode`, so subagents follow the session's permission mode. In default mode, an unexpected command or edit prompts you for approval. In auto mode or with broad allow rules, the instruction-level limits are the main safeguard.

No subagent has the `Agent` tool, so subagents cannot spawn further subagents. Orchestration stays in the main session.

## 4. Orchestration rules

1. Small or single-file tasks: the main session does them directly, with no delegation.
2. Investigate read-only first, and launch independent investigations in one message so they run in parallel.
3. Implementation has one owner per file area. Packages that touch disjoint files may run in parallel; packages that share a file run sequentially.
4. Every implementation is followed by verification (`qa-testing` or the checks in `CLAUDE.md`) and, if non-trivial, by `code-reviewer`.
5. The orchestrator resolves conflicting recommendations, states the decision and remains responsible for the result.

### Handoff format (orchestrator → agent)
```
Goal: <one sentence>
Acceptance criteria: <bullets>
You own: <files>. Do not touch: <files/areas>.
Inputs: <contracts/findings from other agents, pasted>
Return: <the agent's output format, plus anything specific>
```
Subagents return only their final report to the orchestrator, so make the report self-contained. Paste upstream outputs into downstream prompts because agents do not share context.

## 5. Workflows

**A. New analytical feature** (`/feature-development`): scope → `architecture` (if cross-cutting) ∥ `data-engineer` (availability) ∥ `prediction-strategy` (if predictive) → `backend-engineer` → `ui-ux` → `qa-testing` → `code-reviewer` (+ `f1-domain-expert` if F1 logic changed) → `documentation`.

**B. New ML model** (`/ml-experiment`): hypothesis → `data-engineer` (dataset) → `machine-learning` (features, training, time-ordered validation) → `prediction-strategy` (integration and calibration) ∥ `f1-domain-expert` (plausibility) → `qa-testing` → `code-reviewer` → `documentation`.

**C. UI improvement**: scope → `ui-ux` investigates and implements → `backend-engineer` only if the API must change → `qa-testing` (states, viewports, build) → `code-reviewer`.

**D. PR review** (`/release-review`): change set → `code-reviewer` ∥ `qa-testing` (+ `architecture` for structural changes) → orchestrator consolidates → prioritised report with go/no-go.

**Analysis questions** (`/race-analysis`): data (self or `data-engineer`) ∥ `f1-domain-expert` → statistics → evidence-backed answer. No code changes.

`∥` = run in parallel.

## 6. Memory

- `data-engineer` and `machine-learning` use `memory: project`. They keep durable findings (OpenF1 quirks, coverage gaps, experiment conclusions, leakage traps) in `.claude/agent-memory/<agent>/MEMORY.md`. The first 200 lines are loaded into the agent's prompt.
- The read-only agents (`architecture`, `f1-domain-expert`, `code-reviewer`) have no memory, because enabling memory automatically grants Edit/Write and would break their read-only guarantee. Their verified context lives in their prompts and `CLAUDE.md`.
- Every agent prompt marks code facts as "verified 2026-12-09 — re-check". Memory and prompts are hints. The repository is the source of truth.

## 7. Agent Teams (not enabled)

Agent Teams is an **experimental** Claude Code feature, off by default and enabled with the environment variable `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1`. Teammates are separate Claude sessions that message each other and share a task list. Subagents report only to their caller.

It is **not enabled** here, for these reasons:
- F1SION's workflows are mostly sequential hand-offs (data → ML → API → UI) with parallel read-only phases. Subagents cover that.
- Each teammate is a full Claude instance, so cost scales with team size. That matters on a subscription.
- Known limitations: no session resume for in-process teammates, one team per session, and teammates do not load skills from agent definitions.

The agent definitions here can be used as teammate types if you enable the feature later (for example, a long debate between `machine-learning` and `prediction-strategy` over a methodology). Enabling it is a global or user setting and is left to you.

## 8. Setup and usage

- **Discovery:** agents and skills load at session start. Restart Claude Code after adding or editing them. Run `/agents` to list subagents and type `/` to see the skills.
- **Explicit invocation:** "Use the f1-domain-expert agent to review …", or `@agent-<name>`. Skills: `/race-analysis Qatar 2026 quali Norris vs Piastri sector 2`.
- **Automatic delegation:** describe the goal in natural language. The orchestrator chooses agents from their `description` fields.
- **Version control:** `.gitignore` currently ignores all of `.claude/`. The agents and skills work locally but are not tracked. To version them, replace the `.claude/` line with:
  ```gitignore
  .claude/*
  !.claude/agents/
  !.claude/skills/
  ```
  This keeps `.claude/launch.json`, `settings.local.json` and `agent-memory/` ignored.

## 9. Known limitations

- There is no automated test suite. QA verification relies on `npm run build`, backend import/compile checks and ad-hoc scripts until pytest/vitest are approved.
- Bash and path restrictions inside agents are enforced by instructions only (see §3).
- Agent prompts contain dated facts about the code. Update them when the architecture changes (e.g. once a trained artifact ships or a test framework is added).
