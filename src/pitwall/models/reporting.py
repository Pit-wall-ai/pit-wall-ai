"""Format walk-forward results and write pit-stop model reports."""
import hashlib
import json
import math
from collections.abc import Sequence
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import (
    ALERT_METRICS, MIN_TRAIN_RACES, PROBABILITY_METRICS, RaceResult,
    iter_backtest_results, probability_metrics,
)
from .baseline import KEYS, TARGET


def prediction_rows(result: RaceResult, target=TARGET):
    test_df = result.step.test_df
    out = test_df[KEYS].copy()
    out["step"] = result.step.step_idx
    out["model"] = result.model_name
    out["probability"] = result.probabilities
    out["alert"] = result.alerts
    out[target] = test_df[target].astype("Int64")
    out["scored"] = result.scored
    out["compound"] = test_df["compound"]
    out["lap_number_stint"] = test_df["lap_number_stint"].astype("Int64")
    out["total_laps"] = (test_df["lap_number"] + test_df["laps_remaining"]).astype("Int64")
    out["track_status"] = test_df["track_status"]
    return out


def walk_forward(gold, year, predict_fn, model_name, *, threshold, min_train_races=MIN_TRAIN_RACES,
                 holdout=None, target=TARGET):
    """Collect prediction rows and per-race metrics from the shared backtest."""
    predictions, metrics = [], []
    for result in iter_backtest_results(
        gold, {model_name: predict_fn}, target_season=year, min_train_races=min_train_races,
        holdout_sessions=holdout, target_col=target, threshold=threshold,
    ):
        step = result.step
        metrics.append({
            "step": step.step_idx, "session_key": step.session_key, "race_date": step.race_date,
            "model": result.model_name, **result.metrics,
        })
        predictions.append(prediction_rows(result, target))
    if not metrics:
        raise ValueError(f"Not enough {year} races for a walk-forward with {min_train_races} training races")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics)


def json_ready(value):
    """NaN becomes null and numpy scalars become Python numbers, so the JSON stays standard."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _source_metadata(source: str | Path | Sequence[str | Path]) -> dict:
    """Compute path metadata and SHA-256 fingerprint for one or multiple Gold files."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        with path.open("rb") as handle:
            return {"path": str(path), "sha256": file_digest(handle, "sha256").hexdigest()}

    paths = [Path(p) for p in source]
    digest = hashlib.sha256()
    for path in paths:
        # Include relative/file name so file order and identity affect the fingerprint
        digest.update(str(path).encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return {
        "path": [str(p) for p in paths],
        "sha256": digest.hexdigest(),
    }


def write_run(out_root, *, model_name, gold, predictions, metrics, params, frozen_model, source=None,
              save_model=None, model_filename=None):
    """Create a new run folder: predictions, metrics, summary, and model.joblib."""
    scored = predictions[predictions["scored"]]
    created = datetime.now(timezone.utc)
    run_id = f"{created:%Y%m%dT%H%M%SZ}"
    data = {"rows": len(gold)}
    if source is not None:
        data.update(_source_metadata(source))

    if save_model is None or not model_filename:
        raise ValueError("A run must save model.joblib")
    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    metrics.to_csv(run_dir / "metrics_per_race.csv", index=False)
    save_model(run_dir / model_filename)

    # The summary is written last because loaders use it to locate the saved model.
    summary = {
        "run_id": run_id,
        "model": model_name,
        "created_at": created.isoformat(),
        "artifact": model_filename,
        "data": data,
        "params": params,
        "test_races": len(metrics),
        "pooled": probability_metrics(scored[TARGET].astype(int), scored["probability"]),
        "per_race_mean": metrics[PROBABILITY_METRICS + ALERT_METRICS].mean().to_dict(),
        "per_race_std": metrics[PROBABILITY_METRICS + ALERT_METRICS].std().to_dict(),
        "frozen_model": frozen_model,
    }
    (run_dir / "summary.json").write_text(json.dumps(json_ready(summary), indent=2) + "\n", encoding="utf-8")
    return run_dir


def run_walk_forward_and_write(gold, year, predict_fn, model_name, *, out_root, threshold,
                               min_train_races=MIN_TRAIN_RACES, holdout=None, source=None,
                               params=None, frozen_model=None, save_model=None, model_filename=None):
    """Walk-forward over the season and write a comparable run folder."""
    predictions, metrics = walk_forward(
        gold, year, predict_fn, model_name, threshold=threshold,
        min_train_races=min_train_races, holdout=holdout,
    )
    return write_run(
        out_root, model_name=model_name, gold=gold, predictions=predictions, metrics=metrics,
        params=params or {}, frozen_model=frozen_model or {}, source=source,
        save_model=save_model, model_filename=model_filename,
    )
