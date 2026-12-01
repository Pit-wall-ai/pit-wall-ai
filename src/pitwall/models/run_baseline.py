"""Walk-forward evaluation of the tyre baseline, with its predictions and metrics recorded.

Trains on all available seasons up to YEAR (2023-2026 by default) while
evaluating strictly in walk-forward order on YEAR.

Usage:
    python -m pitwall.models.run_baseline 2026 [--seasons 2023 2024 2025 2026]
        [--gold PATH] [--out DIR] [--threshold 0.15] [--min-train-races N]
        [--bucket BUCKET] [--mlflow]

Reads  <PITWALL_DATA_DIR>/gold/openf1/<season>/features_matrix.csv (or --gold)
Writes <out>/<run_id>/:
    predictions.csv      one row per test lap (dashboard CSV contract + label and alert)
    metrics_per_race.csv one row per test race
    model.joblib         fitted TyreHazard
    summary.json         pooled metrics; compound rates live in frozen_model

Main metrics are PR-AUC and Brier, reported with the positive rate of the same rows (the
no-skill level of PR-AUC). Alert metrics depend on the threshold and are secondary.
"""
import argparse
import json

import joblib

from pitwall.dashboard.predictions import ALERT_THRESHOLD
from pitwall.processing.features import INFERENCE_SESSIONS

from .backtest import MIN_TRAIN_RACES, add_gold_arguments, load_gold_seasons
from .baseline import AGE_CAP, PRIOR_STRENGTH, TARGET, fit_tyre_hazard, tyre_baseline
from .reporting import run_walk_forward_and_write
from .store import MODEL_FILENAME, log_if_requested, publish_if_requested

MODEL = "baseline_tyre"


def run_baseline(gold, year, *, out_root="reports/baseline_tyre", threshold=ALERT_THRESHOLD,
                 min_train_races=MIN_TRAIN_RACES, holdout=frozenset(INFERENCE_SESSIONS), source=None):
    """Run the walk-forward, fit the frozen baseline and record everything in a new run folder."""
    year = int(year)
    holdout = frozenset(holdout)
    training = gold[(gold["season"] <= year) & ~gold["session_key"].isin(holdout)]
    final_model = fit_tyre_hazard(training)
    return run_walk_forward_and_write(
        gold, year, tyre_baseline, MODEL,
        out_root=out_root, threshold=threshold, min_train_races=min_train_races, holdout=holdout,
        source=source,
        params={
            "season": year, "target": TARGET, "age_cap": AGE_CAP, "prior_strength": PRIOR_STRENGTH,
            "monotonic": True, "alert_threshold": threshold, "min_train_races": min_train_races,
            "holdout_sessions": sorted(int(s) for s in holdout),
            "excluded_from_scoring": ["SC", "VSC"],
        },
        frozen_model={
            "trained_on_sessions": sorted(int(s) for s in training["session_key"].unique()),
            "global_rate": final_model.global_rate,
            "compound_rates": final_model.compound_rates,
        },
        save_model=lambda path: joblib.dump(final_model, path),
        model_filename=MODEL_FILENAME,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int)
    add_gold_arguments(parser)
    parser.add_argument("--out", default="reports/baseline_tyre", help="Folder for the run folders")
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD, help="Alert threshold")
    parser.add_argument("--min-train-races", type=int, default=MIN_TRAIN_RACES)
    parser.add_argument("--bucket", help="Publish this run to s3://BUCKET/models/baseline_tyre/")
    parser.add_argument("--mlflow", action="store_true", help="Log the run and register the model in MLflow")
    args = parser.parse_args(argv)

    gold_df, source = load_gold_seasons(
        max_year=args.year,
        seasons=args.seasons,
        gold_path=args.gold,
    )
    run_dir = run_baseline(
        gold_df, args.year, out_root=args.out, threshold=args.threshold,
        min_train_races=args.min_train_races, source=source,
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
