# Train the three pit models locally

The tyre baseline, logistic model, and XGBoost share one walk-forward and one run folder. A local run does not need MLflow, AWS, or the Neon database.

## Setup

```sh
uv sync --locked
```

The Gold file used below is `data/features_matrix.csv`. The scripts otherwise look for `data/gold/openf1/<year>/features_matrix.csv`.

## Write a run folder

```sh
uv run --locked python -m pitwall.models.run_baseline 2026 --gold data/features_matrix.csv
uv run --locked python -m pitwall.models.run_logistic 2026 --gold data/features_matrix.csv
uv run --locked python -m pitwall.models.run_xgboost 2026 --gold data/features_matrix.csv
```

Each command prints the folder it wrote, for example `reports/baseline_tyre/20261130T174619Z`. That folder contains only:

- `predictions.csv`
- `metrics_per_race.csv`
- `summary.json`
- `model.joblib`

Compound rates and logistic coefficients stay inside `summary.json` under `frozen_model`. The printed `run_id` is the model version.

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
  reports/xgboost_v1/<run_id>
```

## Tests

```sh
uv run --locked pytest tests/test_baseline.py tests/test_logistic.py tests/test_xgboost_model.py -q
```

## Record the same run in MLflow

Add `--mlflow` to any of the three commands. The client talks to the public MLflow site. Set these in the shell, not in a committed file:

```sh
export MLFLOW_TRACKING_URI=https://mlflow.pitwall-ai.duckdns.org
export MLFLOW_TRACKING_USERNAME=pitwall
export MLFLOW_TRACKING_PASSWORD='the shared site password'
export AWS_PROFILE=pitwall
aws login --profile pitwall
```

`MLFLOW_TRACKING_URI` must be that HTTPS address. A Neon or Postgres URL is the server's metadata store, and the client rejects it.

`--mlflow` records one MLflow run:

1. Uses the experiment named `baseline_tyre`, `logistic_v1`, or `xgboost_v1`, creating it if needed. The run name is the local `run_id`.
2. Logs the parameters and available pooled backtest metrics from `summary.json` in the run's Parameters and Metrics tabs.
3. Uploads `summary.json` as a run artifact and includes `model.joblib` in the MLflow model package. These uploads go to S3, so the laptop needs the AWS profile above.
4. Registers the model under the experiment name.

The UI is https://mlflow.pitwall-ai.duckdns.org. Experiments lists the run. Registered Models lists the model version after registration.

The local `reports/` folder is written before the upload. If the upload fails, that folder is still complete and can be loaded with `load_model`.
