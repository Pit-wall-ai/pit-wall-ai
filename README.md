# 🏎️ Pit Wall — AI Race Engineer for Formula 1

**Pit Wall** is a real-time strategic decision-support system for Formula 1. After every lap of a Grand Prix, a Machine Learning model estimates the probability of each car pitting within the next two laps. An LLM agent then interprets these probabilities alongside the live race context (gaps, tire wear, safety car) to deliver actionable race strategy recommendations in natural race-engineer language.

## 🎯 Objectives & How It Works

In Formula 1, pit stop windows often come down to a single lap to pull off an *undercut* or cover a rival. Pit Wall automates this strategic monitoring through two core components:

1. **Rolling Pit Prediction (Machine Learning)**: At the end of each lap, computes the probability of a pit stop within $t+1$, $t+2$ (primary target), and $t+3$ laps for every car on the grid.
2. **Strategic Advisor (LLM Agent)**: Analyzes grid-wide pit probabilities and race telemetry to generate real-time alerts and strategy calls for the two cars of the managed team.

> **Example Agent Output:**
>
> *"Lap 31. Car #16, 1.2s behind, has a 68% probability of pitting within 2 laps: high undercut threat. Recommended option: box this lap to cover."*

## 🏗️ Pipeline Architecture

The pipeline is built around a **single shared feature engineering module**, used identically for batch model training and streaming inference (lap-by-lap replay). This guarantees zero data leakage and eliminates *training-serving skew*.

```text
[OpenF1 API] ──▶ [Ingestion (Airflow)] ──▶ [S3: Raw Zone]
                                                 │
                                         [Cleaning & Quality]
                                                 │
                                                 ▼
                                         [S3: Clean Zone]
                                                 │
                          ┌──────────────────────┴──────────────────────┐
                          ▼ (Batch)                                     ▼ (Lap-by-Lap Stream)
              [Feature Engineering] ◀─────── Shared Code ───────▶ [Replayer]
                          │                                             │
                          ▼                                             ▼
              [Training & Backtest] ──▶ [Frozen Model] ───────▶ [Inference]
               (MLflow / XGBoost)                                       │
                                                                        ▼
                                                                   [LLM Agent]
                                                                        │
                                                                        ▼
                                                            [PostgreSQL & Streamlit]
```

### Technical Stack

| Component | Role | Tech Stack |
| :--- | :--- | :--- |
| **Ingestion & Orchestration** | Automated post-race data retrieval | Python, Apache Airflow, Cron |
| **Storage** | Data Lake (raw & clean zones) and application database | AWS S3, PostgreSQL |
| **Quality & Features** | Schema validation, false-stop filtering, race state construction | Python, `pandas`, `pandera` |
| **Modeling** | Statistical baseline, Logistic Regression, XGBoost | `scikit-learn`, `xgboost`, MLflow |
| **Streaming / Replay** | Lap-by-lap Grand Prix simulation (real-time or accelerated speed) | Python |
| **AI Agent** | Tactical synthesis, Safety Car / VSC handling, guardrails | LLM API, LangChain / LangGraph |
| **Visualization & Monitoring** | Pit wall dashboard, cost and latency tracking | Streamlit, AWS CloudWatch |
| **Deployment** | Containerization and dependency management | Docker, Docker Compose, `uv` |

## 📊 Data & F1 Domain Specifics

Historical data is sourced from the **OpenF1** API (2023–2026 seasons, 90 Grands Prix, ~2.4 million rows, *CC BY-NC-SA 4.0* license).

### Core Tables
* **`laps` & `stints`**: Lap times, sector times, speed traps, tire compounds, and tire age.
* **`pit`**: Pit lane entry logs and stationary durations (target variable).
* **`intervals` & `position`**: Gaps to the race leader and car ahead (undercut threat detection).
* **`race_control` & `weather`**: Flags, Safety Car, Virtual Safety Car (VSC), track/air temperatures, and rainfall.

### Handling F1 Biases & Constraints
* **"False Pit Stop" Filtering**: Excludes tire changes performed under Red Flag conditions (> 60s in the pit lane) and pit lane drive-throughs behind the Safety Car without tire changes (~18% of raw logged stops in 2026).
* **Strict Data Leakage Prevention**: Future-leaking fields (e.g., `stints.lap_end`) are stripped; every feature at lap $t$ is computed strictly using information available at the end of lap $t$.
* **Class Imbalance**: Only ~5.6% of driver-laps are followed by a pit stop within 2 laps. Model evaluation relies on domain metrics (lead time in laps before the actual stop, false alert rate per race) rather than accuracy.
* **Special Race Regimes**: Opportunistic stops under Safety Car/VSC (~22% of stops, inherently unpredictable ahead of time) are separated from green-flag evaluation and handled reactively by the LLM agent. Sprint weekends (double starting grids) are normalized to prevent driver duplication.

## 🧪 Evaluation Strategy

1. **Walk-Forward Validation**: Across the 2026 reference season (20 races), each Grand Prix is predicted using a model trained exclusively on prior races.
2. **Training Set Comparison**: Systematic benchmarking between a model trained solely on 2026 regulations versus an expanded dataset (2023–2026) using compound-relative tire age normalization.
3. **Blind Holdout Test**: The selected model is frozen (Git tag + MLflow artifact) prior to ingesting and evaluating on the final target race (Qatar Grand Prix).

## 🚀 Installation & Quick Start

### Prerequisites
* Python 3.12+ and [`uv`](https://github.com/astral-sh/uv)
* Docker & Docker Compose
* An AWS account (S3 bucket) and an LLM provider API key

### Local Setup

```bash
# Clone the repository
git clone https://github.com/Pit-wall-ai/pit-wall-ai.git
cd pit-wall

# Install dependencies via uv
uv sync

# Configure environment variables
cp .env.example .env
# Fill in your AWS, PostgreSQL, and LLM API credentials in .env
```

### Launch the Stack (Airflow, PostgreSQL, Dashboard)

```bash
docker compose up -d
```

* **Airflow UI**: `http://localhost:8080`
* **MLflow UI**: `http://localhost:5000`

### Run the minimal dashboard

```bash
uv run --locked streamlit run app/dashboard.py
```

Open [the dashboard](http://localhost:8501). It starts with simulated predictions. Choose a lap or playback speed in the header, then press **Replay**.

### Replay with a registered model

Run the API locally with your [MLflow and AWS client settings](docs/README_models.md#record-the-same-run-in-mlflow).
Set `PITWALL_MODEL_URI` to an existing registry version such as `models:/random_forest_v1/1`, or to `models:/random_forest_v1@champion` once an alias is assigned.

```bash
PITWALL_MODEL_URI=models:/random_forest_v1/1 uv run --locked uvicorn pitwall.api:app --port 8000
```

In another terminal, launch the Dashboard. It automatically requests model predictions for the session selected (default session Qatar 2026 `11428`) when the API URL is set.

```bash
PITWALL_PREDICTION_URL=http://127.0.0.1:8000 \
PITWALL_GOLD_CSV=data/features_matrix.csv \
uv run --locked streamlit run app/dashboard.py
```

Optionally set `PITWALL_SILVER_CSV` to the matching local Silver CSV for observed pit stops. With
`PITWALL_S3_BUCKET` and no local Gold override, the Dashboard reads Gold and its matching Silver
snapshot from S3. The default data season is `2026`. Select the first lap and press **Replay** to
collect predictions in order and see the cumulative replay score. Set **Seconds per lap** next
to **Replay** to change the playback interval.

- `POST /predict` accepts a session, lap and one or more drivers with Gold features. Invalid input returns `422`. Red-flag rows return a null probability.
- `GET /health` returns `200` with the loaded model name and version, or `503` when the model is unavailable.
- `/docs` includes a runnable request example and `/openapi.json` exposes the request and response schemas. Responses report the resolved registry version, including when the service starts from an alias.

On EC2, set `PITWALL_MODEL_URI` in the deployment `.env` and start the private API with
`docker compose -f docker-compose.prod.yml --profile prediction up -d --build`. The Dashboard and API use the EC2 role to read S3. Restart `prediction-api` after moving an alias so it loads the newly selected version.

### Train a model locally

The baseline, logistic model, and XGBoost write the same four files under `reports/`. MLflow is optional. Steps, the Gold CSV path, and the `--mlflow` environment variables are in [docs/README_models.md](docs/README_models.md).

## 📁 Repository Structure

```text
pit-wall/
├── dags/                  # Airflow DAGs (post-race ingestion)
├── app/                   # Streamlit entry point
├── docs/                  # Data contracts and runbooks
├── src/pitwall/           # Installable Python package
│   ├── ingestion/         # OpenF1 downloader and Bronze S3 ingestion
│   ├── processing/        # Silver and Gold transforms, validation, and S3 publishing
│   ├── models/            # Walk-forward backtesting and model evaluation
│   ├── replay/            # Lap-by-lap race simulator
│   └── dashboard/         # Dashboard rendering and prediction replay
├── tests/                 # Unit tests and batch/streaming parity tests
├── docker-compose.yml     # Service orchestration
├── pyproject.toml         # Project dependencies
├── uv.lock                # Locked Python dependency tree
└── .env.example           # Environment variables template
```

## 📖 Quick F1 Glossary

* **Undercut**: Pitting earlier than a direct rival to take advantage of fresh, faster tires and emerge ahead after the rival makes their stop.
* **Overcut**: Staying out longer than a rival, relying on superior pace while the rival warms up their new tires.
* **Cover**: Pitting immediately (on the same lap or the following lap) to neutralize a rival's undercut attempt.
* **Stint**: The segment of a race completed on a single set of tires between pit stops.
* **VSC (Virtual Safety Car)**: A race neutralization forcing all drivers to adhere to a reduced delta time, lowering the relative time lost during a pit stop.

## 📄 License & Credits

* Source code licensed under the MIT License.
* Telemetry data provided by [OpenF1](https://openf1.org/) under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

## To contribute

1. Clone the repository
2. Create a new branch
3. Make changes
4. Commit changes
5. Push changes to the remote repository
6. Create a pull request

## Git Workflow — Step-by-Step Guide

This guide explains how to contribute to the **Pit Wall AI** project using Git and GitHub.

### Step 1 — Clone the repository (first time only)

Make sure you have accepted the GitHub repository invitation.

```bash
git clone https://github.com/Pit-wall-ai/pit-wall-ai.git
cd pit-wall-ai
```

### Step 2 — Update your local main branch

Before starting a new task, always get the latest code:

```bash
git switch main
git pull origin main
```

### Step 3 — Create your feature branch

Create a separate branch for your task:

```bash
git switch -c feature/my-task
```

Examples of branch names:

- `feature/data-pipeline`
- `feature/ml-model`
- `feature/llm-agent`
- `feature/aws-infrastructure`
- `fix/data-validation`

### Step 4 — Make changes and commit

After modifying your files:

```bash
git status
git add .
git commit -m "feat: describe your changes"
```

Commit message examples:

- `feat: add OpenF1 data ingestion`
- `feat: implement pit stop prediction`
- `fix: handle missing lap times`
- `docs: update README`

Before using `git add .`, check `git status` to ensure you are not committing secrets, `.env` files, or large datasets.

### Step 5 — Push your branch to GitHub

```bash
git push -u origin feature/my-task
```

For subsequent pushes on the same branch:

```bash
git push
```

### Step 6 — Create a Pull Request (PR)

On GitHub:

1. Open the repository.
2. Click **Compare & pull request** (or **Pull requests → New pull request**).
3. Set the base branch to `main` and the compare branch to your feature branch.
4. Add a clear title and description.
5. Request a review from another team member.

**Do not merge your own PR without approval.**

### Step 7 — Review and merge

The reviewer should:

1. Check the code changes.
2. Verify that automated tests pass.
3. Leave comments if changes are needed.
4. Approve the PR when everything is ready.

Once approved, merge the PR into `main`.

### Step 8 — Start your next task

After your PR has been merged:

```bash
git switch main
git pull origin main
git switch -c feature/next-task
```

Always create new branches from the updated `main`.

---

### Useful Git Commands

| Command | Description |
|---|---|
| `git status` | Check modified files and current branch |
| `git branch` | List local branches |
| `git switch main` | Switch to the main branch |
| `git pull origin main` | Update local main |
| `git log --oneline -5` | Show the last 5 commits |
| `git diff` | View uncommitted changes |
| `git switch -c feature/name` | Create and switch to a branch |
| `git push` | Push committed changes |

### Important Rules

- Never push directly to `main`.
- Always create a feature branch.
- Always open a Pull Request.
- At least one other team member must review and approve before merging.
- Never commit credentials, `.env` files, or sensitive data.
- Do not use `git push --force` on shared branches.
- If you encounter a merge conflict, ask the team before attempting a risky fix.
