# Train the pit models locally

The tyre baseline, logistic model, Random Forest, and XGBoost share one walk-forward evaluation and one run folder format. A local run does not need MLflow, AWS, or the Neon database.

## Setup

```sh
uv sync --locked
```

By default, the runner scripts load and concatenate `data/gold/openf1/<season>/features_matrix.csv` (or `$PITWALL_DATA_DIR/gold/openf1/<season>/features_matrix.csv`) for seasons `2023 2024 2025 2026`, training on all seasons up to the target year and evaluating in walk-forward order on the target year (`2026`).

Pass `--seasons` to select specific seasons, or `--gold PATH` to load a single pre-merged Gold file (such as `data/features_matrix.csv`).

## Write a run folder

Train on 2023–2026 and evaluate on 2026 (default):

```sh
uv run --locked python -m pitwall.models.run_baseline 2026
uv run --locked python -m pitwall.models.run_logistic 2026
uv run --locked python -m pitwall.models.run_random_forest 2026
uv run --locked python -m pitwall.models.run_xgboost 2026
```

Restrict to a single season (for example, 2026 only) or pass a single merged CSV:

```sh
uv run --locked python -m pitwall.models.run_xgboost 2026 --seasons 2026
uv run --locked python -m pitwall.models.run_xgboost 2026 --gold data/features_matrix.csv
```

Each command prints the folder it wrote, for example `reports/baseline_tyre/20261130T174619Z`. That folder contains only:

- `predictions.csv`
- `metrics_per_race.csv`
- `summary.json`
- `model.joblib`

Compound rates, logistic coefficients, and Random Forest permutation importances stay inside `summary.json` under `frozen_model`. The printed `run_id` is the model version.

Load a saved model:

```python
from pitwall.models.store import load_model, predict

model = load_model("reports/baseline_tyre/<run_id>")
probabilities = predict(model, gold_rows)
```

Compare folders that already exist. This does not train again:

```sh
uv run --locked python -m pitwall.models.eval_xgboost \
  reports/baseline_tyre/<run_id> \
  reports/logistic_v1/<run_id> \
  reports/random_forest_v1/<run_id> \
  reports/xgboost_v1/<run_id>
```

## Tests

```sh
uv run --locked pytest tests/test_baseline.py tests/test_logistic.py tests/test_random_forest.py tests/test_xgboost_model.py -q
```

## Random forest with rival stops (`extended_rivals`)

`rivals_stopped_2laps` = number of other cars that stopped during this car's last two laps, on the clock (`pitwall.processing.rival_stops`). It is not in Gold yet: build it from the bronze `laps.json` files, then add it with `--extra-features`.

```sh
aws s3 sync s3://pitwall-ai-data/bronze/openf1/ data/bronze/openf1/ --exclude "*" --include "*/laps.json"
uv run --locked python -m pitwall.processing.rival_stops --bronze data/bronze/openf1 --out data/extra/rival_stops.csv
uv run --locked python -m pitwall.models.run_random_forest 2026 --features extended_rivals \
  --extra-features data/extra/rival_stops.csv --min-samples-leaf 120 --min-train-races 0 --seed 0
```

The model is named `random_forest_extended_rivals_v1` (run folder, S3 prefix and MLflow experiment). `summary.json` records the extra file's path, sha256 and columns under `params.extra_features`. The feature and the 120 laps per leaf were chosen on the 2025 season (training 2023-2024), then checked once on 2026. Not deployable yet: the replay and the dashboard do not compute `rivals_stopped_2laps`.

## Record the same run in MLflow

Add `--mlflow` to any of the runner commands. The client talks to the public MLflow site. Set these in the shell, not in a committed file:

```sh
export MLFLOW_TRACKING_URI=https://mlflow.pitwall-ai.duckdns.org
export MLFLOW_TRACKING_USERNAME=pitwall
export MLFLOW_TRACKING_PASSWORD='the shared site password'
export AWS_PROFILE=pitwall
aws login --profile pitwall
```

`MLFLOW_TRACKING_URI` must be that HTTPS address. A Neon or Postgres URL is the server's metadata store, and the client rejects it.

`--mlflow` records one MLflow run:

1. Uses the experiment named `baseline_tyre`, `logistic_v1`, `random_forest_v1` (or `random_forest_extended_v1`), or `xgboost_v1`, creating it if needed. The run name is the local `run_id`.
2. Logs the parameters and available pooled backtest metrics from `summary.json` in the run's Parameters and Metrics tabs.
3. Uploads `summary.json` as a run artifact and includes `model.joblib` in the MLflow model package. These uploads go to S3, so the laptop needs the AWS profile above.
4. Registers the model under the experiment name.

The UI is <https://mlflow.pitwall-ai.duckdns.org>. Experiments lists the run. Registered Models lists the model version after registration.

The local `reports/` folder is written before the upload. If the upload fails, that folder is still complete and can be loaded with `load_model`.
