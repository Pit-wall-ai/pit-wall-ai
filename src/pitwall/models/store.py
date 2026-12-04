"""Load the model.joblib written in a run folder, or record it in MLflow."""
import json
import math
import os
from pathlib import Path

import joblib

from .baseline import TyreHazard, predict_tyre_hazard
from .logistic import LogisticPitModel, predict_logistic
from .random_forest import RandomForestPitModel, predict_random_forest
from .xgboost_model import FittedXGBoost

MODEL_FILENAME = "model.joblib"
RUN_FILES = ("predictions.csv", "metrics_per_race.csv", "summary.json")
CONTENT_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".joblib": "application/octet-stream",
}


def read_summary(run_dir):
    return json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))


def load_model(run_dir):
    """Return the fitted model named by summary.json."""
    run_dir = Path(run_dir)
    summary = read_summary(run_dir)
    artifact = summary.get("artifact")
    if artifact != MODEL_FILENAME:
        raise ValueError(f"Run {run_dir} artifact must be {MODEL_FILENAME}")
    # Joblib deserializes Python objects, so only load artifacts from a trusted run.
    return joblib.load(run_dir / artifact)


def predict(model, frame):
    """Score a Gold-like frame with a model returned by load_model."""
    if isinstance(model, TyreHazard):
        return predict_tyre_hazard(model, frame)
    if isinstance(model, LogisticPitModel):
        return predict_logistic(model, frame)
    if isinstance(model, FittedXGBoost):
        return model.predict(frame)
    if isinstance(model, RandomForestPitModel):
        return predict_random_forest(model, frame)
    raise TypeError(f"Cannot score with {type(model).__name__}")


def publish_run(s3, bucket, run_dir):
    """Upload one run folder and point models/<name>/latest.json at it."""
    run_dir = Path(run_dir)
    summary = read_summary(run_dir)
    model_name = summary["model"]
    run_id = summary["run_id"]
    artifact = summary.get("artifact")
    names = list(RUN_FILES)
    if artifact and artifact not in names:
        names.append(artifact)
    prefix = f"models/{model_name}/{run_id}"
    files = {}
    for name in names:
        path = run_dir / name
        if not path.is_file():
            raise ValueError(f"Run folder is missing {name}")
        key = f"{prefix}/{name}"
        s3.upload_file(
            str(path), bucket, key,
            ExtraArgs={"ContentType": CONTENT_TYPES.get(path.suffix, "application/octet-stream")},
        )
        files[name] = key
    # Update the pointer only after every file for the run has been uploaded.
    manifest_key = f"models/{model_name}/latest.json"
    s3.put_object(
        Bucket=bucket, Key=manifest_key, ContentType="application/json",
        Body=json.dumps({
            "model": model_name,
            "run_id": run_id,
            "artifact": artifact,
            "files": files,
        }).encode(),
    )
    return f"s3://{bucket}/{manifest_key}"


def publish_if_requested(bucket, run_dir):
    if not bucket:
        return None
    import boto3

    location = publish_run(boto3.client("s3"), bucket, run_dir)
    print("Published", location)
    return location


def tracking_uri(explicit=None):
    """The MLflow HTTP address. A Postgres or Neon URL belongs on the server, not here."""
    uri = explicit or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri or not uri.startswith(("http://", "https://")):
        raise ValueError("MLFLOW_TRACKING_URI must be the MLflow HTTP address, not the database URL")
    return uri


class _LoadedModel:
    def __init__(self, model):
        self.model = model

    def predict(self, model_input, params=None):
        return predict(self.model, model_input)


def _load_pyfunc(data_path):
    """MLflow loader for the joblib saved in a run folder."""
    normalized_path = Path(str(data_path).replace("\\", "/"))
    return _LoadedModel(joblib.load(normalized_path))

def log_run(run_dir, *, uri=None):
    """Log run metadata and the summary, then package and register the model."""
    import mlflow

    uri = tracking_uri(uri)
    run_dir = Path(run_dir)
    summary = read_summary(run_dir)
    model_path = run_dir / MODEL_FILENAME
    if summary.get("artifact") != MODEL_FILENAME or not model_path.is_file():
        raise ValueError(f"Run {run_dir} has no {MODEL_FILENAME} to log")
    params = {
        key: json.dumps(value) if isinstance(value, (list, dict)) else value
        for key, value in summary.get("params", {}).items()
        if value is not None
    }
    metrics = {
        key: float(value)
        for key, value in summary.get("pooled", {}).items()
        if type(value) in (int, float) and math.isfinite(value)
    }
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(summary["model"])
    with mlflow.start_run(run_name=summary["run_id"]) as run:
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(run_dir / "summary.json"))
        logged = mlflow.pyfunc.log_model(
            name="model",
            loader_module="pitwall.models.store",
            data_path=str(model_path),
            code_paths=[str(Path(__file__).resolve().parents[2])],
            pip_requirements=["pandas", "scikit-learn", "xgboost", "joblib"],
        )
        registered = mlflow.register_model(logged.model_uri, summary["model"])
    print("Logged", summary["model"], summary["run_id"], "to", uri)
    print("Registered", summary["model"], "version", registered.version)
    return run.info.run_id


def log_if_requested(enabled, run_dir):
    if not enabled:
        return None
    return log_run(run_dir)
