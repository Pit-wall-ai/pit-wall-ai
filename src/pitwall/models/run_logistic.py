"""Walk-forward evaluation of the five-feature logistic model.

Trains on all available seasons up to YEAR (2023-2026 by default) while
evaluating strictly in walk-forward order on YEAR.

Usage:
    python -m pitwall.models.run_logistic 2026 [--seasons 2023 2024 2025 2026]
        [--gold PATH] [--out DIR] [--threshold 0.30] [--min-train-races N]
        [--C 1.0] [--bucket BUCKET] [--mlflow]

Writes the same four files as the tyre baseline. Coefficients stay in summary.json.
"""
import argparse
import json

import joblib

from pitwall.dashboard.predictions import ALERT_THRESHOLD
from pitwall.processing.features import INFERENCE_SESSIONS

from .backtest import MIN_TRAIN_RACES, add_gold_arguments, load_gold_seasons
from .baseline import TARGET
from .logistic import (
    DRY_COMPOUNDS, FEATURE_COLUMNS, coefficient_table, fit_logistic, predict_logistic,
)
from .reporting import run_walk_forward_and_write
from .store import MODEL_FILENAME, log_if_requested, publish_if_requested

MODEL = "logistic_v1"
C = 1.0


def run_logistic(gold, year, *, out_root="reports/logistic_v1", threshold=ALERT_THRESHOLD,
                 min_train_races=MIN_TRAIN_RACES, holdout=frozenset(INFERENCE_SESSIONS),
                 C=C, source=None):
    year = int(year)
    holdout = frozenset(holdout)

    def predict_fn(train_df, test_df):
        return predict_logistic(fit_logistic(train_df, C=C), test_df)

    training = gold[(gold["season"] <= year) & ~gold["session_key"].isin(holdout)]
    final_model = fit_logistic(training, C=C)
    return run_walk_forward_and_write(
        gold, year, predict_fn, MODEL,
        out_root=out_root, threshold=threshold, min_train_races=min_train_races, holdout=holdout,
        source=source,
        params={
            "season": year, "target": TARGET, "features": list(FEATURE_COLUMNS),
            "dry_compounds": list(DRY_COMPOUNDS), "dry_only_training": True, "C": C,
            "class_weight": None, "alert_threshold": threshold,
            "min_train_races": min_train_races,
            "holdout_sessions": sorted(int(s) for s in holdout),
            "excluded_from_scoring": ["SC", "VSC"],
        },
        frozen_model={
            "trained_on_sessions": sorted(int(s) for s in training["session_key"].unique()),
            "coefficients": coefficient_table(final_model).to_dict(orient="records"),
            "intercept": float(final_model.pipeline.named_steps["clf"].intercept_[0]),
        },
        save_model=lambda path: joblib.dump(final_model, path),
        model_filename=MODEL_FILENAME,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int)
    add_gold_arguments(parser)
    parser.add_argument("--out", default="reports/logistic_v1", help="Folder for the run folders")
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)
    parser.add_argument("--min-train-races", type=int, default=MIN_TRAIN_RACES)
    parser.add_argument("--C", type=float, default=C, help="Inverse regularization strength")
    parser.add_argument("--bucket", help="Publish this run to s3://BUCKET/models/logistic_v1/")
    parser.add_argument("--mlflow", action="store_true", help="Log the run and register the model in MLflow")
    args = parser.parse_args(argv)

    gold_df, source = load_gold_seasons(
        max_year=args.year,
        seasons=args.seasons,
        gold_path=args.gold,
    )
    run_dir = run_logistic(
        gold_df, args.year, out_root=args.out, threshold=args.threshold,
        min_train_races=args.min_train_races, C=args.C, source=source,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    pooled = summary["pooled"]
    print(f"{summary['test_races']} test races, {pooled['rows']} scored laps")
    print(f"positive rate {pooled['positive_rate']:.4f} | PR-AUC {pooled['pr_auc']:.4f} "
          f"(lift {pooled['pr_auc_lift']:.2f}) | Brier {pooled['brier']:.4f} (skill {pooled['brier_skill']:.3f})")
    print("Written to", run_dir)
    publish_if_requested(args.bucket, run_dir)
    log_if_requested(args.mlflow, run_dir)


if __name__ == "__main__":
    main()
