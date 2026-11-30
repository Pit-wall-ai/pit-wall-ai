"""Run XGBoost with the shared walk-forward evaluation and report format.

Usage:
    python -m pitwall.models.run_xgboost 2026 [--gold PATH] [--out DIR] [--threshold 0.30] [--mlflow]
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from pitwall.dashboard.predictions import ALERT_THRESHOLD
from pitwall.processing.features import INFERENCE_SESSIONS

from .backtest import MIN_TRAIN_RACES
from .reporting import run_walk_forward_and_write
from .store import MODEL_FILENAME, log_if_requested, publish_if_requested
from .xgboost_model import COLUMNS, LABEL, fit_xgboost, predict_xgboost


MODEL = "xgboost_v1"


def run_xgboost(gold, year, *, out_root="reports/xgboost_v1", threshold=ALERT_THRESHOLD,
                min_train_races=MIN_TRAIN_RACES, holdout=frozenset(INFERENCE_SESSIONS), source=None):
    """Write predictions, per-race metrics and a summary for the shared backtest."""
    year = int(year)
    holdout = frozenset(holdout)
    training = gold[(gold["season"] <= year) & ~gold["session_key"].isin(holdout)]
    final_model = fit_xgboost(training)
    return run_walk_forward_and_write(
        gold, year, predict_xgboost, MODEL,
        out_root=out_root, threshold=threshold, min_train_races=min_train_races,
        holdout=holdout, source=source,
        params={
            "season": year,
            "target": LABEL,
            "features": list(COLUMNS),
            "alert_threshold": threshold,
            "min_train_races": min_train_races,
            "holdout_sessions": sorted(int(session) for session in holdout),
            "excluded_from_scoring": ["SC", "VSC"],
            "calibration": "Platt on up to the last 3 training races",
        },
        frozen_model={
            "trained_on_sessions": sorted(int(session) for session in training["session_key"].unique()),
            "feature_columns": list(final_model.feature_columns),
        },
        save_model=lambda path: joblib.dump(final_model, path),
        model_filename=MODEL_FILENAME,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    parser.add_argument("--gold", help="Gold features_matrix.csv (default: from PITWALL_DATA_DIR)")
    parser.add_argument("--out", default="reports/xgboost_v1", help="Folder for the run folders")
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD, help="Alert threshold")
    parser.add_argument("--min-train-races", type=int, default=MIN_TRAIN_RACES)
    parser.add_argument("--bucket", help="Publish this run to s3://BUCKET/models/xgboost_v1/")
    parser.add_argument("--mlflow", action="store_true", help="Log model.joblib and summary.json to MLFLOW_TRACKING_URI")
    args = parser.parse_args(argv)

    root = Path(os.environ.get("PITWALL_DATA_DIR", "data"))
    gold_path = Path(args.gold) if args.gold else root / "gold" / "openf1" / str(args.year) / "features_matrix.csv"
    run_dir = run_xgboost(
        pd.read_csv(gold_path), args.year, out_root=args.out, threshold=args.threshold,
        min_train_races=args.min_train_races, source=gold_path,
    )
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    pooled = summary["pooled"]
    print(f"{summary['test_races']} test races, {pooled['rows']} scored laps")
    print(" | ".join(
        f"{label} {pooled[key]:.4f}" if pooled[key] is not None else f"{label} N/A"
        for label, key in (("PR-AUC", "pr_auc"), ("Brier", "brier"))
    ))
    print("Written to", run_dir)
    publish_if_requested(args.bucket, run_dir)
    log_if_requested(args.mlflow, run_dir)
    return run_dir


if __name__ == "__main__":
    main()
