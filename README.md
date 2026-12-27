<p align="center">
  <img src="docs/assets/hero.svg" alt="F1SION. Beyond the race, into the data." width="880">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black" alt="React 18">
  <img src="https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white" alt="TypeScript 5.6">
  <img src="https://img.shields.io/badge/Tailwind-3.4-38B2AC?logo=tailwindcss&logoColor=white" alt="Tailwind 3.4">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-E10600" alt="MIT License"></a>
</p>

An F1 analytics, prediction and simulation platform built on [OpenF1](https://openf1.org) data: replay qualifying on the circuit, put two laps on top of each other, and see how a race prediction was made. Unofficial and not affiliated with Formula 1.

| | |
| --- | --- |
| 🏎️ **Qualifying** | Fastest laps replayed on the circuit with live sector timing and speed |
| 👻 **Compare** | Two drivers, one lap: delta, speed, throttle, brake, gear and ghost cars |
| 🕰️ **Review** | The 2026 season replayed: what a model trained on earlier seasons predicted, next to the official results |
| 🛞 **Strategy** | Hypothetical re-runs of 2026 races with changed tyre and pit strategies, with the actual race as the anchor |
| 🔮 **Predictions** | Pace-index baseline, optional XGBoost blend and 4,000 Monte-Carlo races |

---

## 🏁 Showcase

### Qualifying
![Qualifying tab: Leclerc's paused lap on the Monza map next to the fastest-lap list](docs/screenshots/qualifying.jpg)

### Compare
![Compare tab: Piastri against Russell at Suzuka, paused ghost-car replay and telemetry traces](docs/screenshots/compare.jpg)

### Review
![Review tab: predicted order against the official result at Yas Marina](docs/screenshots/review.jpg)

Yas Marina is one of the better predicted races: the winner and five other places were exactly right (order match 0.90, season average 0.83). The tab lists every race, including the misses.

### Strategy
![Strategy tab: hypothetical Hungaroring race with one Hamilton pit stop removed](docs/screenshots/strategy.jpg)

A hypothetical scenario, not a result: Hamilton at the Hungaroring with two stops instead of three. The model moves him from P5 to P3, with a likely range of P2 to P4.

### Predictions
![Predictions tab: simulated podium and probabilities for Singapore](docs/screenshots/predictions.jpg)

<details>
<summary>📦 More screenshots</summary>

**Circuit close-up** — sector colours, live sector timing and the pinnable driver card:

![Spa-Francorchamps map with Lawson's pinned driver card](docs/screenshots/circuit-closeup.jpg)

**How this prediction came about** — the seven-step pipeline from raw data to output:

![Prediction pipeline view for Zandvoort](docs/screenshots/pipeline.jpg)

**Score composition** — how the baseline pace index was built, feature by feature:

![Score composition for Alonso in Austin](docs/screenshots/score-composition.jpg)

**Simulated finish distribution** — percentile ranges and DNF share per driver:

![Simulated finish distribution for Ocon in Melbourne](docs/screenshots/finish-distribution.jpg)

</details>

---

## 🚀 Quick start

You need **Python 3.12+** and **Node.js 18+**.

```bash
git clone https://github.com/julian-debugs/F1SION.git && cd F1SION

# once: install backend and frontend
(cd backend && python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt)
(cd frontend && npm install)

# start both servers
./run_dev.sh
```

The dashboard runs on [localhost:5173](http://localhost:5173), the API docs on [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

<details>
<summary>⚙️ Runner details, environment variables and manual start</summary>

`run_dev.sh` starts uvicorn on `127.0.0.1:8000` and Vite on `localhost:5173` (strict port). It needs `backend/.venv` and `frontend/node_modules` to exist, uses `lsof` to check ports, and opens the browser unless `F1SION_NO_BROWSER=1`. It refuses to start if ports 8000 or 5173 are in use and never kills processes it did not start. Each session records its PIDs and their start times in `.run/f1sion.pid`, and `stop.sh` signals only processes that still match that record. Stop with Ctrl+C, the STOP button in the header, or `./stop.sh` from another terminal.

The STOP button and `POST /api/shutdown` exist only in a session started by `run_dev.sh`. Running uvicorn yourself leaves shutdown disabled.

| Variable | Set by | Effect |
|---|---|---|
| `F1SION_ALLOW_SHUTDOWN` | `run_dev.sh` (`1`) | Enables `POST /api/shutdown`. Only the exact value `1` counts. `GET /api/health` reports the result as `shutdown_enabled`. |
| `F1SION_SUPERVISOR_PID` | `run_dev.sh` | PID that a shutdown signals; the runner's trap then stops backend and Vite. If it is missing or not running, only the backend stops. |
| `F1SION_CORS_ORIGINS` | you (optional) | Comma-separated allowed browser origins. Default: `http://localhost:5173,http://127.0.0.1:5173`. `*` is ignored. |
| `F1SION_NO_BROWSER` | you (optional) | `1` skips opening the browser in `run_dev.sh`. |

Or start them individually:

#### Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
* **Interactive API Documentation (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

#### Frontend
```bash
cd frontend
npm install
npm run dev
```
* **Dashboard UI:** [http://localhost:5173](http://localhost:5173)

</details>

---

## 🧠 The race model

`/api/predictions/race` always computes a deterministic pace-index baseline from practice, qualifying, grid, track history and recent form. An XGBoost model can be trained locally. When a valid artifact exists, the served expected position is a 70/30 blend of the model and the baseline (`engine.ml_used = true`). A Monte-Carlo simulation (4,000 runs, fixed seed) produces the win, podium and points probabilities. A fresh clone has no artifact and serves the baseline.

Training is gated by the evaluation. The artifact is written only if the evaluation verdict is `ship`:

```bash
cd backend
.venv/bin/python scripts/ml_dataset.py --years 2023 2024 2025 2026   # collect from OpenF1 (network, cached)
.venv/bin/python scripts/evaluate_model.py                           # offline evaluation -> eval_report.json
.venv/bin/python scripts/train_model.py                              # writes race_model.pkl only if verdict = ship
```

The artifact and report are local and gitignored. Never load the pickle from any file other than the one `train_model.py` writes.

The Predictions tab includes a collapsible "How this prediction came about" view (seven steps from raw data to output, each labelled DATA, MODEL PREDICTION or SIMULATION) and a per-driver "What the learned model saw" section. Both are built only from API fields. Known limits: weather is race-level only (no per-driver weather), and the raw-data step reads `partial` if any driver has 0 laps. See [docs/ml-model.md](docs/ml-model.md), section 5.5.

**Results (summary).** On 92 held-out Grand Prix races from 2023-2026, using leave-one-season-out with nested model selection, the 70/30 blend had a mean per-race Spearman of 0.7085 against 0.6957 for the baseline, and a mean rank-MAE of 3.1019 against 3.2136. A sign test gives p = 0.018 for the rank-MAE difference and p = 0.21 for the Spearman difference. The blend beat the baseline on both metrics in three of four held-out seasons; 2026 lost on Spearman and won on rank-MAE, so it fails the both-metrics test. Forward chaining over 2024-2026 (70 races) points the same way, with p = 0.12 (Spearman) and p = 0.056 (rank-MAE). Raw XGBoost alone did not beat the baseline on Spearman, so the gain comes from the blend. The pre-declared ship criterion returned `ship`, and that verdict rests on 3 of 4 seasons plus forward chaining. That is a narrow pass, not evidence of forecasting accuracy. The 2026 rule reset is not validated, 2023 has no track history, the rain feature had a small, mixed effect, and the shipped model (no-rain, depth 3) is refitted on all four seasons, so it has no held-out score of its own. Protocol, tables and limitations: [docs/ml-model.md](docs/ml-model.md).

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph DataSources["Data Ingestion"]
        F1["OpenF1 REST API & Telemetry"]
    end

    subgraph Backend["Python Backend (FastAPI)"]
        Cache[("Disk Cache\n(JSON)")]
        Client["OpenF1 Async Client\n(Normalized Coordinates & Timings)"]
        ML["Race Prediction Engine\n(baseline or optional XGBoost + Monte-Carlo)"]
        API["REST API Endpoints"]

        F1 --> Client
        Client <--> Cache
        Client --> API
        Client --> ML
        ML --> API
    end

    subgraph Frontend["Interactive Dashboard (React + TypeScript)"]
        Map["CircuitMap (SVG)\n60 FPS Interpolation"]
        Cmp["Compare\nTelemetry + Ghost Cars"]
        Grid["Driver Grid & Livery Leaderboard"]
        Preds["ML Prediction Panels"]

        API --> Map
        API --> Cmp
        API --> Grid
        API --> Preds
    end
```

The running app reads only the OpenF1 API. FastF1 is used solely by the exploration script `backend/scripts/explore_f1.py`, outside the request path.

---

## 🕰️ Season review

The Review tab replays a finished season: for every Grand Prix, the order a model trained on **earlier seasons only** would have predicted, next to the official result. It is a backtest, not what F1SION showed before each race. The summary also compares the model with the plain baseline and with "finish = grid". Generate the data locally once, from `backend/`:

```bash
.venv/bin/python scripts/season_review.py --year 2026
```

The script refuses to write unless it reproduces the numbers in `eval_report.json`. A fresh clone has no review file, and the tab then shows this command. Method and limits: [docs/ml-model.md](docs/ml-model.md), section 9.1.

---

## 🛞 Strategy simulator

For a finished 2026 Grand Prix, the simulator re-runs the race with a different tyre sequence or number of stops for chosen drivers, keeping everything else as it happened. Tyre degradation comes from the race's own laps, pit loss from its stops, and overtaking from measured 2026 passes. The output is a **hypothetical scenario**, not a result or a forecast. Unchanged strategies reproduce the official order. The tyre model was validated on allowed compounds only; finishing positions were not validated. In the **Strategy** tab you pick a race, drag pit stops and swap compounds for any number of drivers, and compare the hypothetical order with the actual result.

Method, rule sources, validation, limitations and the evaluation command: [docs/strategy-model.md](docs/strategy-model.md).

## 🔌 API behaviour

Contract source: `backend/app/models/schemas.py`, `backend/app/api/routes.py`, mirrored in `frontend/src/types/f1.ts`.

- `GET /api/sessions` returns `is_cancelled` (`boolean | null`) on every session. Cancelled weekends are hidden in the UI.
- `GET /api/sessions/{session_key}/drivers/{driver_number}/telemetry` returns the raw `car_data` samples of the driver's fastest lap (about 3.7 Hz, not interpolated; `brake` is on/off), with `lap_number`, `lap_duration` and `classified_best` from the official classification. The Compare tab warns when the two times differ, which can mean the lap was deleted. It aligns the two laps by distance integrated from speed, so distance and the delta within the lap are approximate (within 0.1 s of the official sector gaps in the three 2026 qualifyings checked); the delta at the finish equals the lap time gap.
- `GET /api/strategy/race?session_key=` returns the actual race (stints, stops, safety cars, lap chart) and the tyre and pit-loss model fitted to it. Races the model cannot handle return 200 with `supported=false` and a reason. `POST /api/strategy/simulate` takes a `session_key` and per-driver strategy changes and returns a hypothetical classification with ranges (`category: hypothetical_scenario`). It answers 422 with a readable reason for a strategy that cannot be simulated. Contract and error codes: [docs/strategy-model.md](docs/strategy-model.md), section 13.
- `GET /api/review/season?year=` returns the stored backtest (predictions, simulated probabilities and official results per race and driver). It answers 404 with the generating command when `season_review_<year>.json` does not exist.
- `GET /api/sessions/{session_key}/drivers` returns every `session_result` row, not only the roster. Driver numbers missing from the session roster are resolved from sibling sessions of the same meeting; if none has them, the entry is an explicit fallback (`name_acronym` `#N`, `team_name` `Unknown`). Roster drivers without a result come last with `position: null`. The optional `no_classification` flag (`boolean | null`) is true when there is no result row, a null position, DNS, or no qualifying time. Positions are never invented; the UI shows `—` or `No time` instead.
- `GET /api/predictions/race?session_key=`: 404 with an explicit message for an unknown `session_key`, for a weekend whose Grand Prix was cancelled, or for a weekend without a Race session (for example testing); 502 when OpenF1 is unavailable or rate-limiting; 500 for other failures.
- The qualifying session picker (`SessionPicker.tsx`) appears only in the Qualifying tab, not in the header. The Predictions tab has its own Grand Prix picker.
- `GET /api/predictions/race` returns `explanation.ml_inputs` for each driver when the learned model was used, otherwise `null`. It lists the exact model input per feature, with `value` (null when missing), `model_input`, `imputed` and `fill`. Imputation happens only in `model_input`; displayed values stay `null`. Field reference: [docs/ml-model.md](docs/ml-model.md), section 5.4.
- OpenF1 responses are cached on disk. A session-scoped response is refetched if it was stored before that session ended plus 30 minutes, so provisional driver lists are not kept. Details: [docs/ml-model.md](docs/ml-model.md), section 1.1.

---

## 🧪 Testing

Backend (pytest), from an activated `backend/.venv`:

```bash
pip install -r requirements-dev.txt   # once
python -m pytest -q
```

Frontend (vitest):

```bash
cd frontend
npm test
```

The test suites never call the live OpenF1 API: `backend/tests/conftest.py` makes any outbound httpx request fail. Backend tests cover the shutdown guard, health flag and CORS policy, the offline ML pipeline (`backend/tests/test_ml_pipeline.py`), the OpenF1 cache validity rules (`test_openf1_cache.py`), the drivers and cancelled-weekend API behaviour (`test_api_drivers.py`), the lap telemetry endpoint (`test_api_telemetry.py`) and the season review endpoint (`test_api_review.py`). Frontend tests live in `frontend/src/**/*.test.ts(x)`. Type check and build: `npm run build`.

---

## 📁 Repository Structure

```text
f1sion/
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI REST route definitions
│   │   ├── data/            # OpenF1 client and disk cache
│   │   ├── ml/              # Weekend features, race predictor (baseline / XGBoost blend, Monte-Carlo), training helpers, race-strategy engine (strategy.py)
│   │   │   └── artifacts/   # Local model + evaluation report (git-ignored, optional)
│   │   ├── models/          # Pydantic schemas and data contracts
│   │   ├── config.py        # F1SION_* environment settings (CORS origins, shutdown flag)
│   │   └── main.py          # ASGI application entrypoint
│   ├── cache/               # Local OpenF1 cache and ML dataset (git-ignored)
│   ├── scripts/             # ml_dataset.py, evaluate_model.py, season_review.py, evaluate_strategy.py, train_model.py, explore_f1.py (FastF1 exploration)
│   ├── tests/               # pytest suite (network access blocked), incl. test_ml_pipeline.py
│   ├── pytest.ini           # pytest configuration
│   ├── requirements.txt     # Python runtime dependencies
│   └── requirements-dev.txt # adds pytest and pytest-asyncio
│
├── frontend/
│   ├── public/
│   │   ├── logo.svg         # App logo and favicon
│   │   └── fonts/           # Anybody (wordmark, acronyms) + optional Formula 1 font
│   ├── src/
│   │   ├── components/      # CircuitMap, ComparePanel, ReviewPanel, Leaderboard, PredictionsPanel, Header, …
│   │   ├── services/        # Typed API clients
│   │   ├── types/           # TypeScript data interfaces
│   │   ├── utils/           # Helper functions (with *.test.ts files)
│   │   ├── App.tsx          # Main dashboard container
│   │   └── main.tsx         # React root
│   ├── package.json
│   ├── tailwind.config.js   # Custom F1 dark-mode theme
│   └── vite.config.ts       # Reverse proxy and vitest configuration
│
├── docs/
│   ├── assets/              # README banner
│   ├── ml-model.md          # Race model methodology, evaluation and limitations
│   ├── strategy-model.md    # Race-strategy simulator: method, validation and limitations
│   └── screenshots/         # README images
│
├── .run/                    # PID file of the running session (git-ignored)
├── run_dev.sh               # One-click dual-server launcher
├── stop.sh                  # Stops only the processes recorded by run_dev.sh
└── README.md
```

---

## 🛠️ Roadmap
- [x] OpenF1 caching client and FastAPI backend with Pydantic contracts
- [x] Circuit map with real-time qualifying replay
- [x] Race prediction engine (baseline, optional XGBoost blend, Monte-Carlo; see [docs/ml-model.md](docs/ml-model.md))
- [x] Telemetry comparison with ghost-car replay
- [x] 2026 season review: predictions against real results (a backtest)
- [x] Tyre degradation and pit window strategy simulator
- [ ] Live telemetry streaming (2027 season)

---

## 🎨 Fonts

The wordmark and the driver acronyms use **[Anybody](https://github.com/Etcetera-Type-Co/Anybody)** Expanded Black (SIL Open Font License), italic in the wordmark and upright for acronyms. Subset woff2 files live in `frontend/public/fonts/` together with the license (`LICENSE-Anybody.txt`), so no setup is required.

**Optional:** To use the authentic Formula 1 typeface for driver acronyms, drop `Formula1-Bold.ttf` into `frontend/public/fonts/`. It takes priority automatically.

**Important:** The Formula 1 typeface is **proprietary** and not openly licensed.

- For **personal, non-commercial use**: Place the files locally; they are **excluded from version control** via `.gitignore`.
- For **public repositories / commercial use**: Keep Anybody or use another open-source alternative.

---

## 📜 License

MIT, see [LICENSE](LICENSE). Data comes from the [OpenF1](https://openf1.org) API. F1, Formula 1 and related marks belong to their owners.
