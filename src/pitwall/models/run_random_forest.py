"""Walk-forward evaluation of the random forest, recorded like the other models.

Trains on all available seasons up to YEAR (2023-2026 by default) while
evaluating strictly in walk-forward order on YEAR.

Usage:
    python -m pitwall.models.run_random_forest 2026 [--seasons 2023 2024 2025 2026]
        [--gold PATH] [--out DIR] [--threshold 0.15] [--min-train-races N]
        [--features base|extended|extended_rivals] [--extra-features CSV] [--all-compounds] [--seed 0]
        [--n-estimators 300] [--min-samples-leaf 30] [--bucket BUCKET] [--mlflow]

Writes the same four files as the tyre baseline, the logistic model and XGBoost:
predictions.csv, metrics_per_race.csv, summary.json and model.joblib, a forest fitted on every
training race (Las Vegas held out). summary.json also holds, under frozen_model, the permutation
importance measured on the season's last IMPORTANCE_RACES races by a forest trained only on the
races before them. Descriptive only: choosing inputs from it would tune on test races.

Model name: random_forest_v1 with the logistic model's five inputs, random_forest_extended_v1 with
the XGBoost columns, random_forest_extended_rivals_v1 with those columns plus rival stops. The name is
the run folder, the S3 prefix and the MLflow experiment.

--extra-features CSV adds columns built outside the Gold pipeline (keyed by session_key, driver_number,
lap_number), such as data/extra/rival_stops.csv from pitwall.processing.rival_stops; its path, sha256
and columns are recorded in summary.json under params.extra_features.
One seed per run: run seeds 0, 1 and 2 to see how much the scores move with the seed alone.
"""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

import joblib
import pandas as pd

from pitwall.dashboard.predictions import ALERT_THRESHOLD
from pitwall.processing.features import INFERENCE_SESSIONS

from .backtest import MIN_TRAIN_RACES, add_gold_arguments, load_gold_seasons
from .baseline import TARGET
from .random_forest import (
    FEATURE_SETS, MAX_FEATURES, MIN_SAMPLES_LEAF, N_ESTIMATORS,
    feature_columns, fit_random_forest, importance_table, make_predict_fn,
)
from .reporting import run_walk_forward_and_write
from .store import MODEL_FILENAME, log_if_requested, publish_if_requested

MODEL = "random_forest_v1"
IMPORTANCE_RACES = 5
KEYS = ["session_key", "driver_number", "lap_number"]


def model_name(feature_set="base"):
    """random_forest_v1 for the five logistic inputs, random_forest_<set>_v1 otherwise."""
    return MODEL if feature_set == "base" else f"random_forest_{feature_set}_v1"


def merge_extra_features(gold, path):
    """Add columns built outside the Gold pipeline: a CSV keyed by session_key, driver_number, lap_number.

    Returns the merged frame and what summary.json records: path, sha256 and the added columns.
    """
    path = Path(path)
    extra = pd.read_csv(path)
    missing = [key for key in KEYS if key not in extra.columns]
    if missing:
        raise ValueError(f"{path} lacks the key columns {missing}")
    columns = [column for column in extra.columns if column not in KEYS]
    clash = [column for column in columns if column in gold.columns]
    if clash:
        raise ValueError(f"{path} repeats Gold columns {clash}")
    merged = gold.merge(extra, on=KEYS, how="left", validate="one_to_one")
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    return merged, {"path": str(path), "sha256": digest, "columns": columns}


def season_races(gold, year, holdout):
    """The season's race keys in date order, holdout races left out."""
    season = gold[(gold["season"] == year) & ~gold["session_key"].isin(holdout)]
    return (season[["session_key", "race_date"]].drop_duplicates()
            .sort_values(["race_date", "session_key"])["session_key"].tolist())


def run_random_forest(gold, year, *, out_root=None, threshold=ALERT_THRESHOLD,
                      min_train_races=MIN_TRAIN_RACES, holdout=frozenset(INFERENCE_SESSIONS),
                      feature_set="base", dry_only=True, seed=0, n_estimators=N_ESTIMATORS,
                      min_samples_leaf=MIN_SAMPLES_LEAF, importance_races=IMPORTANCE_RACES, source=None,
                      extra_features=None):
    year = int(year)
    holdout = frozenset(holdout)
    name = model_name(feature_set)
    out_root = out_root or f"reports/{name}"
    settings = dict(feature_set=feature_set, dry_only=dry_only, n_estimators=n_estimators,
                    min_samples_leaf=min_samples_leaf, random_state=seed)

    # The saved model: one forest on every training race, as for the logistic model and XGBoost.
    known = ~gold["session_key"].isin(holdout)
    training = gold[(gold["season"] <= year) & known]
    final_model = fit_random_forest(training, **settings)

    # Importance: a forest trained on the races before the season's last `importance_races`
    # races (earlier seasons included, if the Gold file holds them), measured on those races.
    races = season_races(gold, year, holdout)
    if len(races) <= importance_races:
        raise ValueError(f"Need more than {importance_races} {year} races to measure importance")
    eval_races = races[-importance_races:]
    before = gold[known & ((gold["season"] < year) | gold["session_key"].isin(races[:-importance_races]))]
    importance = importance_table(fit_random_forest(before, **settings),
                                  gold[gold["session_key"].isin(eval_races)], random_state=seed)

    return run_walk_forward_and_write(
        gold, year, make_predict_fn(**settings), name,
        out_root=out_root, threshold=threshold, min_train_races=min_train_races, holdout=holdout,
        source=source,
        params={
            "season": year, "target": TARGET, "feature_set": feature_set,
            "features": feature_columns(feature_set), "dry_only_training": dry_only,
            "n_estimators": n_estimators, "min_samples_leaf": min_samples_leaf,
            "max_features": MAX_FEATURES, "class_weight": None, "random_state": seed,
            "alert_threshold": threshold, "min_train_races": min_train_races,
            "holdout_sessions": sorted(int(s) for s in holdout),
            "excluded_from_scoring": ["SC", "VSC"],
            "extra_features": extra_features,
        },
        frozen_model={
            "trained_on_sessions": sorted(int(s) for s in training["session_key"].unique()),
            "model_columns": final_model.feature_names,
            "importance": {
                "trained_on_sessions": sorted(int(s) for s in before["session_key"].unique()),
                "measured_on_sessions": [int(s) for s in eval_races],
                "metric": "drop in average precision when the input is shuffled (5 repeats)",
                "table": importance.to_dict(orient="records"),
            },
        },
        save_model=lambda path: joblib.dump(final_model, path),
        model_filename=MODEL_FILENAME,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int)
    add_gold_arguments(parser)
    parser.add_argument("--out", help="Folder for the run folders (default: reports/<model name>)")
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)
    parser.add_argument("--min-train-races", type=int, default=MIN_TRAIN_RACES)
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default="base",
                        help="base = the logistic model's 5 inputs; extended = the XGBoost columns; "
                             "extended_rivals = extended + rival stops (needs --extra-features)")
    parser.add_argument("--extra-features",
                        help="CSV of extra columns keyed by session_key, driver_number, lap_number "
                             "(e.g. data/extra/rival_stops.csv)")
    parser.add_argument("--all-compounds", action="store_true",
                        help="Train on every compound (default: dry compounds only, like the logistic model)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-estimators", type=int, default=N_ESTIMATORS)
    parser.add_argument("--min-samples-leaf", type=int, default=MIN_SAMPLES_LEAF)
    parser.add_argument("--bucket", help="Publish this run to s3://BUCKET/models/<model name>/")
    parser.add_argument("--mlflow", action="store_true", help="Log model.joblib and summary.json to MLFLOW_TRACKING_URI")
    args = parser.parse_args(argv)

    gold_df, source = load_gold_seasons(
        max_year=args.year,
        seasons=args.seasons,
        gold_path=args.gold,
    )
    extra = None
    if args.extra_features:
        gold_df, extra = merge_extra_features(gold_df, args.extra_features)
    if args.features != "base":
        missing = [column for column in feature_columns(args.features) if column not in gold_df.columns]
        if missing:
            parser.error(f"--features {args.features} needs {missing}: add them with --extra-features")
    run_dir = run_random_forest(
        gold_df, args.year, out_root=args.out, threshold=args.threshold,
        min_train_races=args.min_train_races, feature_set=args.features,
        dry_only=not args.all_compounds, seed=args.seed, n_estimators=args.n_estimators,
        min_samples_leaf=args.min_samples_leaf, source=source, extra_features=extra,
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    pooled = summary["pooled"]
    print(f"{summary['test_races']} test races, {pooled['rows']} scored laps")
    print(f"positive rate {pooled['positive_rate']:.4f} | PR-AUC {pooled['pr_auc']:.4f} "
          f"(lift {pooled['pr_auc_lift']:.2f}) | Brier {pooled['brier']:.4f} (skill {pooled['brier_skill']:.3f})")
    table = summary.get("frozen_model", {}).get("importance", {}).get("table", [])
    if table:
        print("Most important inputs (drop in average precision when shuffled):")
        for row in table[:5]:
            print(f"  {row['feature']:26s} {row['ap_drop_mean']:+.4f} ± {row['ap_drop_std']:.4f}")
    print("Written to", run_dir)
    publish_if_requested(args.bucket, run_dir)
    log_if_requested(args.mlflow, run_dir)
    return run_dir


if __name__ == "__main__":
    main()
