"""Evaluate XGBoost against the tyre rule, walk-forward (script version of the simple notebook).


Trains once per tested race (about 1 to 2 minutes for 20 races).
Prints: PR-AUC per race (notebook calculation: all rows) and the team backtest metrics.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

if __package__:
    from .backtest import run_backtest
    from .xgboost_model import LABEL, predict_xgboost
else:
    from backtest import run_backtest
    from xgboost_model import LABEL, predict_xgboost

THRESHOLD = 0.15   # provisional alert threshold, same for both models


def tyre_rule(train_df, test_df):
    """Reference: the more worn the tyre is compared with the usual stop age, the likelier a stop."""
    return np.clip(THRESHOLD * test_df["tyre_age_compound"].fillna(0).to_numpy(), 0, 1)


def main(csv, nb_courses=20, first_test_race=5):
    gold = pd.read_csv(csv, parse_dates=["race_date"])
    gold = gold[gold["split"] == "train"]                      # Las Vegas is kept aside
    races = (gold[["session_key", "race_date"]].drop_duplicates()
             .sort_values("race_date")["session_key"].tolist())[:nb_courses]
    gold = gold[gold["session_key"].isin(races)]
    print(len(races), "races,", len(gold), "rows")

    # keep each race's predictions so we can compute two kinds of PR-AUC
    cache = {}

    def xgboost_cached(train_df, test_df):
        key = int(test_df["session_key"].iloc[0])
        if key not in cache:
            cache[key] = predict_xgboost(train_df, test_df)
        return cache[key]

    report = run_backtest(
        gold_df=gold,
        models={"baseline": tyre_rule, "xgboost": xgboost_cached},
        target_season=2026,
        min_train_races=first_test_race - 1,
        threshold=THRESHOLD,
        output_csv=None,
    )

    # "notebook" PR-AUC (all rows with a known answer, stops under safety car included)
    records = []
    for i, session in enumerate(races, start=1):
        if i < first_test_race:
            continue
        laps = gold[gold["session_key"] == session]
        known = laps[LABEL].notna().to_numpy()
        y = laps.loc[known, LABEL].astype(int)
        records.append({
            "race no.": i,
            "never stops": average_precision_score(y, np.zeros(len(y))),
            "tyre wear rule": average_precision_score(y, laps.loc[known, "tyre_age_compound"].fillna(0)),
            "XGBoost": average_precision_score(y, cache[session][known]),
        })
    comparison = pd.DataFrame(records).set_index("race no.")
    comparison["gap"] = comparison["XGBoost"] - comparison["tyre wear rule"]

    print("\n== PR-AUC per race (notebook calculation) ==")
    print(comparison.round(3))
    print("\nmean:\n", comparison.mean().round(3))
    print("standard deviation:\n", comparison.std().round(3))
    print("XGBoost ahead in", int((comparison["gap"] > 0).sum()), "races out of", len(comparison))
    if len(comparison) > 6:
        print("\nRaces 5 to 10:", comparison.loc[5:10, "gap"].mean().round(3),
              "| races 11 to 20:", comparison.loc[11:20, "gap"].mean().round(3), "(gap XGBoost - rule)")

    print("\n== Team backtest (without stops under SC/VSC), threshold", THRESHOLD, "==")
    print(report.groupby("model")[["recall_stops", "mean_lead_laps", "false_alarms", "pr_auc",
                                   "brier_score"]].mean().round(3))
    per_race = report.pivot(index="session_key", columns="model", values="pr_auc")
    gap = per_race["xgboost"] - per_race["baseline"]
    print("XGBoost ahead in", int((gap > 0).sum()), "races out of", len(gap),
          "| mean gap", round(gap.mean(), 3), "| standard error", round(gap.std() / np.sqrt(len(gap)), 3))
    return report, comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=os.path.join(os.environ.get("PITWALL_DATA_DIR", "data"),
                                                     "gold", "openf1", "2026", "features_matrix.csv"))
    parser.add_argument("--nb-courses", type=int, default=20)
    parser.add_argument("--first-test", type=int, default=5, help="rank of the first tested race")
    args = parser.parse_args()
    main(args.csv, args.nb_courses, args.first_test)
