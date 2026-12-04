"""Chronological GridSearchCV for XGBoost optimizing PR-AUC on walk-forward splits."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

from pitwall.processing.features import INFERENCE_SESSIONS

from .backtest import MIN_TRAIN_RACES, add_gold_arguments, load_gold_seasons, scored_mask
from .xgboost_model import COLUMNS, LABEL, prepare, select_training_rows


def build_walk_forward_cv(df: pd.DataFrame, target_season: int = 2026, min_train_races: int = MIN_TRAIN_RACES):
    """Yield (train_idx, val_idx) positional indices grouped chronologically by race."""
    races = (
        df[df["season"] == target_season][["session_key", "race_date"]]
        .drop_duplicates()
        .sort_values(["race_date", "session_key"])
        .reset_index(drop=True)
    )
    historical_mask = df["season"] < target_season

    splits = []
    for idx in range(min_train_races, len(races)):
        val_session = int(races.iloc[idx]["session_key"])
        past_sessions = set(races.iloc[:idx]["session_key"])

        train_mask = historical_mask | df["session_key"].isin(past_sessions)
        # Evaluate only on green-flag / non-neutralized laps, matching backtest.scored_mask
        val_mask = (df["session_key"] == val_session) & pd.Series(
            scored_mask(df, LABEL, exclude_sc_stops=True), index=df.index
        )

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        if len(train_idx) > 0 and len(val_idx) > 0 and df.iloc[val_idx][LABEL].nunique() >= 2:
            splits.append((train_idx, val_idx))

    if not splits:
        raise ValueError(f"No valid walk-forward splits built for season {target_season}")
    return splits


def run_grid_search(gold_df: pd.DataFrame, year: int = 2026, min_train_races: int = MIN_TRAIN_RACES) -> pd.DataFrame:
    """Run GridSearchCV over chronological race folds optimizing average_precision (PR-AUC)."""
    holdout = frozenset(INFERENCE_SESSIONS)
    eligible = gold_df[(gold_df["season"] <= year) & ~gold_df["session_key"].isin(holdout)].copy()

    # Apply the same row exclusions used during training (pit-in laps, red flags, missing labels)
    clean_df = select_training_rows(eligible, LABEL).reset_index(drop=True)
    prepared = prepare(clean_df)

    X = prepared[COLUMNS]
    y = prepared[LABEL].astype(int).to_numpy()

    cv_splits = build_walk_forward_cv(clean_df, target_season=year, min_train_races=min_train_races)

    positives = max(int(y.sum()), 1)
    negatives = len(y) - positives
    pos_ratio = negatives / positives

    base_estimator = XGBClassifier(
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    param_grid = {
        "n_estimators": [120, 200, 300, 400, 500],
        "max_depth": [2, 3, 4],
        "min_child_weight": [15, 25, 40],
        "learning_rate": [0.03, 0.05],
        "subsample": [0.8],
        "colsample_bytree": [0.7, 0.9],
        "reg_lambda": [1.0, 3.0],
        "scale_pos_weight": [1.0, pos_ratio],
    }

    total_candidates = len(list(product(*param_grid.values())))
    print(f"Running GridSearchCV: {total_candidates} candidates x {len(cv_splits)} walk-forward folds...")

    search = GridSearchCV(
        estimator=base_estimator,
        param_grid=param_grid,
        scoring="average_precision",  # exact PR-AUC
        cv=cv_splits,
        refit=False,
        n_jobs=1,  # XGBoost already uses n_jobs=-1 internally
        verbose=1,
    )
    search.fit(X, y)

    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    cols = ["rank_test_score", "mean_test_score", "std_test_score"] + [
        c for c in results.columns if c.startswith("param_")
    ]
    return results[cols]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, default=2026, nargs="?")
    add_gold_arguments(parser)
    parser.add_argument("--min-train-races", type=int, default=MIN_TRAIN_RACES)
    parser.add_argument("--top", type=int, default=10, help="Number of top parameter sets to display")
    args = parser.parse_args(argv)

    gold_df, _ = load_gold_seasons(max_year=args.year, seasons=args.seasons, gold_path=args.gold)
    results = run_grid_search(gold_df, year=args.year, min_train_races=args.min_train_races)

    print(f"\nTop {args.top} hyperparameter combinations by walk-forward PR-AUC:")
    print(results.head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
