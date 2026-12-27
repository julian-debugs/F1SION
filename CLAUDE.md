# F1SION — Project Instructions

F1 analytics, prediction and simulation platform: qualifying playback on an interactive circuit map, real-telemetry HUD, and race predictions (deterministic baseline, optional XGBoost artifact, Monte-Carlo). The code is the source of truth.

## Stack (verified)

- **Backend** — Python 3.12, FastAPI, Pydantic v2, httpx, pandas/numpy, scikit-learn, XGBoost. Venv at `backend/.venv`. Tests: pytest + pytest-asyncio.
- **Frontend** — React 18, TypeScript 5 (`strict`, `noUnusedLocals`), Vite 8, Tailwind 3.4, lucide-react. Vite proxies `/api` → `127.0.0.1:8000`. Tests: vitest.
- **Data** — OpenF1 REST via `backend/app/data/openf1.py` (async client, JSON disk cache in `backend/cache/openf1/`, retry on 429/5xx).

## Layout

```
backend/app/main.py            FastAPI app + CORS (origins from config)
backend/app/config.py          env-driven settings: CORS origins, shutdown guard flag
backend/app/api/routes.py      all /api endpoints (sessions, track, drivers, lap, trajectory, telemetry, laps, review/season, strategy/race, strategy/simulate, predictions/race, health, shutdown)
backend/app/models/schemas.py  Pydantic response contracts
backend/app/data/openf1.py     OpenF1 client + cache
backend/app/ml/features.py     weekend feature bundle (pace, long-run, grid, track history, form, weather)
backend/app/ml/predictor.py    baseline pace-index, optional XGBoost blend (70/30), Monte-Carlo, predict_race
backend/app/ml/review.py       loads the local season-review artifact (backtest) for GET /api/review/season
backend/app/ml/strategy.py     race-strategy what-if engine (pure, no network): tyre fit, pit loss, traffic, simulate_strategy
backend/app/ml/training.py     pure ML helpers: targets (DNS/DSQ rules), training-fold medians, nested selection, metrics, ship_decision
backend/app/ml/artifacts/      local, gitignored: race_model.pkl (optional), eval_report.json (evaluation output), season_review_<year>.json (backtest)
backend/scripts/ml_dataset.py  collects the per-season race dataset from OpenF1 into backend/cache/ml/ (network)
backend/scripts/evaluate_model.py  offline LOSO + forward-chaining evaluation, writes eval_report.json
backend/scripts/season_review.py  offline backtest of a finished season, writes season_review_<year>.json (refuses unless it reproduces eval_report.json)
backend/scripts/evaluate_strategy.py  offline check of the strategy engine, writes strategy_eval_<year>.json
backend/scripts/train_model.py  writes race_model.pkl only if the report verdict is ship
backend/scripts/explore_f1.py  FastF1 exploration (not used at runtime)
backend/tests/                 pytest suite (conftest blocks network access; test_ml_pipeline.py is offline)
frontend/src/App.tsx           dashboard shell (tabs: qualifying / compare / review / strategy / predictions)
frontend/src/components/       CircuitMap, ComparePanel, TelemetryCharts, ReviewPanel, StrategyPanel (+ strategy/), PredictionsPanel, Leaderboard, Header, ErrorBoundary
frontend/src/services/api.ts   typed fetch client
frontend/src/types/f1.ts       TS mirror of the backend schemas
frontend/src/utils/            helpers with vitest tests (*.test.ts)
run_dev.sh / stop.sh          dev runner and stopper; PID file .run/f1sion.pid
```

## Verified facts (2026-12-09 — re-check before relying on them)

- **Tests exist**: pytest (`backend/tests`, config `backend/pytest.ini`, dev deps `backend/requirements-dev.txt`) and vitest (`frontend/src/**/*.test.{ts,tsx}`). No eslint or ruff is configured. Do not claim checks passed unless you ran them in this session. Adding a framework or linter is a dependency change → ask the user first.
- **Sprint trap**: select sessions by `session_name` (`Race`, `Qualifying`), never by `session_type` alone. OpenF1 labels Sprint sessions `session_type` "Race". Note that `/api/sessions?session_type=` filters on `session_name`.
- **FastF1 is not used at runtime** — only in `scripts/explore_f1.py`. The app depends on OpenF1 alone.
- **ML artifact is optional and local**: `backend/app/ml/artifacts/race_model.pkl` is written only by `scripts/train_model.py`, and only after `eval_report.json` has verdict `ship`. Both files are gitignored. Without the pickle `/api/predictions/race` serves the deterministic baseline (`engine.ml_used = false`); with it, the 70/30 XGBoost blend. Only ever load the pickle from that path. Methodology, metrics and limitations: `docs/ml-model.md`.
- **Driver identity trap**: OpenF1 `driver_number` is not a stable identity across seasons (numbers are reassigned). Join across seasons on `name_acronym` (from `get_drivers` per session), never on `driver_number`.
- **Provisional driver list trap**: OpenF1 publishes provisional driver lists for future sessions. Never trust a cached session-scoped response written before the session ended (+30 min); `OpenF1Client.cache_is_valid` and `_may_persist` in `backend/app/data/openf1.py` enforce this.
- **Weather trap**: never use race-session weather for pre-race features. The Race's own weather is future information. Weather for features comes only from practice and Grand Prix Qualifying (`features.py`).
- `MONTE_CARLO_SEED` is fixed on purpose (reproducible responses). Do not "fix" it.

## Checks

```bash
cd backend && .venv/bin/python -m pytest -q                   # backend tests (no live OpenF1 calls)
cd frontend && npm test                                       # vitest
cd frontend && npm run build                                  # tsc type-check + vite build
cd backend && .venv/bin/python -c "import app.main"           # backend import smoke test
cd backend && .venv/bin/python -m compileall -q app scripts   # syntax check
```

Use `.venv/bin/python -m <tool>`, not `.venv/bin/<tool>`: the console-script shebangs in the venv are stale.

Running servers: `./run_dev.sh` (backend :8000, frontend :5173). It records its PIDs in `.run/f1sion.pid`; `./stop.sh`, Ctrl+C or the header STOP button stop only those recorded processes. Nothing is killed by name (`pkill -f` is no longer used). `POST /api/shutdown` is active only when the backend has `F1SION_ALLOW_SHUTDOWN=1` (set by `run_dev.sh`). It needs a loopback client, header `X-F1SION-Action: shutdown`, and an allowed `Origin` if one is sent, then signals the supervisor PID. Do not run `stop.sh` or call `/api/shutdown` against a session the user is using without asking. For ad-hoc backend work, run uvicorn directly.

## Conventions

- Python: type hints, `from __future__ import annotations` in ml modules, Google-style docstrings, module docstring per file, async OpenF1 access through `OpenF1Client` only (never raw httpx in routes).
- API contract = `backend/app/models/schemas.py` + `frontend/src/types/f1.ts` + `frontend/src/services/api.ts`. **They change together, in the same change set.**
- Frontend: function components + `memo`, Tailwind utility classes, existing dark "glass" motorsport look (`f1.*` colours, Anybody Expanded Black for the wordmark (italic) and driver acronyms (upright)). No new UI libraries without asking.
- Commits: Conventional Commits (`feat:`, `fix:`, `chore:`, `docs:`), feature branches → PR into `main`.

## Data integrity (non-negotiable)

- Never fabricate or silently impute data. Missing values stay `None`/`null` and are surfaced (see `data_quality`, `available` flags).
- Keep four categories distinct in code, API and UI: **actual results**, **model predictions**, **simulations**, **hypothetical scenarios**.
- Features for a prediction may only use information available before the predicted session (no leakage).
- Never commit `backend/cache/`, `fastf1_cache`, `scratchpad/`, or proprietary Formula1 font files.

## Git safety

- Never push to `main`, never force-push, never merge a PR, never discard changes you did not make. Commit/push/open PRs only when the user asks.
- Ask before destructive or externally visible actions (branch deletion, `reset --hard`, PR comments, releases).

## Agent team (`.claude/agents/`)

The main session is the orchestrator: break work down, delegate to **one owner per file area**, run independent read-only work in parallel, then verify and consolidate. Handle small tasks directly — do not spawn agents for trivial edits or a single file read. Full guide: `docs/agent-architecture.md`.

| Agent | Model | Owns |
|---|---|---|
| `architecture` | opus | cross-cutting design, ADRs (read-only) |
| `ui-ux` | sonnet | `frontend/src/**`, Tailwind/CSS |
| `backend-engineer` | sonnet | `main.py`, `api/`, `models/schemas.py` + TS contract mirror |
| `data-engineer` | sonnet | `data/openf1.py`, caching, data validation |
| `machine-learning` | opus | `ml/features.py`, `ml/training.py`, XGBoost part of `predictor.py`, `scripts/{train_model,evaluate_model,ml_dataset}.py` |
| `prediction-strategy` | opus | baseline/Monte-Carlo part of `predictor.py`, strategy & simulation logic |
| `f1-domain-expert` | sonnet | F1 rules/realism review (read-only) |
| `qa-testing` | sonnet | verification, test code (pytest, vitest) |
| `code-reviewer` | sonnet | independent review (read-only) |
| `documentation` | haiku | `README.md`, `docs/**` |

`predictor.py` is shared by `machine-learning` and `prediction-strategy` — never edit it with both at once.

Skills: `/feature-development`, `/ml-experiment`, `/race-analysis`, `/release-review`.
