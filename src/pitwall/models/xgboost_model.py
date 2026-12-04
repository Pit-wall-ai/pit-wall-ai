"""XGBoost to predict a pit stop within the next 2 laps (label stop_k2).

Usage with the team backtest:
    from pitwall.models.xgboost_model import predict_xgboost
    run_backtest(gold_df, models={"xgboost": predict_xgboost}, ...)

predict_xgboost(train_df, test_df) returns ONE calibrated probability per row of test_df.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from .baseline import training_rows

LABEL = "stop_k2"

# Gold columns the model is allowed to read (FEATURES list from features.py)
FEATURES = [
    "is_pit_out_lap", "stint_number", "compound", "lap_number_stint", "pit_stops_so_far",
    "track_status", "rainfall", "track_temperature", "air_temperature", "humidity", "pressure",
    "wind_speed", "wind_direction", "team_radio", "position", "gap_to_leader", "gap_to_ahead",
    "started_raining", "stopped_raining", "lap_speed_variation", "lap_delta_to_stint_best",
    "race_completed_pct", "laps_remaining", "total_tyre_age", "tyre_age_compound", "lap_delta_to_ahead",
]
# Removed: possible leakage (pit_stops_so_far) or columns that identify the race (weather)
EXCLUDED = [
    "pit_stops_so_far",
    "pressure",
    "humidity",
    "wind_speed",
    "wind_direction",
    "air_temperature",
    "track_temperature",
    "started_raining",
    "stopped_raining",
]

# Possible values of the text columns (fixed in advance: same columns in every fold)
CATEGORIES = {
    "compound": ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"],
    "track_status": ["GREEN", "YELLOW", "SC", "VSC", "RED"],
}
BOOLEAN_FEATURES = ("is_pit_out_lap", "rainfall", "team_radio", "started_raining", "stopped_raining")


def column_list():
    """The columns read by the model, in a fixed order (29 columns)."""
    columns = []
    for c in FEATURES:
        if c in EXCLUDED:
            continue
        if c in CATEGORIES:
            columns += [f"{c}_{v}" for v in CATEGORIES[c]]
        else:
            columns.append(c)
    return columns


COLUMNS = column_list()


@dataclass(frozen=True)
class FittedXGBoost:
    classifier: XGBClassifier
    calibration: LogisticRegression
    feature_columns: tuple[str, ...]

    def predict(self, frame):
        # Use the saved feature order even when the input columns arrive in a different order.
        features = prepare(frame).loc[:, list(self.feature_columns)]
        probabilities = self.classifier.predict_proba(features)[:, 1]
        return self.calibration.predict_proba(logit(probabilities))[:, 1]


def _encode_boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(int)
    # CSV inference can produce an object column containing booleans and NaN.
    values = series.astype("string").str.strip().str.lower()
    encoded = values.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    invalid = values.notna() & values.ne("") & encoded.isna()
    if invalid.any():
        raise ValueError(f"Invalid boolean value in {series.name}: {series.loc[invalid].iloc[0]!r}")
    return encoded.fillna(0).astype(int)


def prepare(d):
    """Copy of the Gold data with text columns one-hot encoded (0/1) and booleans as 0/1."""
    d = d.copy()
    for c, values in CATEGORIES.items():
        for v in values:
            d[f"{c}_{v}"] = (d[c] == v).astype(int)
    for c in BOOLEAN_FEATURES:
        d[c] = _encode_boolean(d[c])
    return d


def create_model(y_train):
    positives = max(int(np.sum(y_train)), 1)
    negatives = len(y_train) - positives
    return XGBClassifier(
        n_estimators=300, max_depth=3, min_child_weight=40, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.9, reg_lambda=1.0,
        scale_pos_weight=negatives / positives,
        eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=42,
    )

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def select_training_rows(train_df, label=LABEL):
    """Apply the shared training exclusions while retaining wet and intermediate tyres.

    Known label, not a red-flag lap, and not the lap of the stop itself.
    """
    return training_rows(train_df, label)


def fit_xgboost(train_df, label=LABEL):
    """Fit the classifier and its Platt calibration. The result can be saved with joblib."""
    train_rows = select_training_rows(train_df, label)
    if train_rows.empty or train_rows[label].nunique() < 2:
        raise ValueError("Not enough labelled rows to fit the XGBoost model")
    train = prepare(train_rows)

    # training races, from oldest to most recent
    order = (train[["session_key", "race_date"]].drop_duplicates()
             .sort_values("race_date")["session_key"].tolist())

    def rows(race_list):
        return pd.concat([train[train["session_key"] == c] for c in race_list])

    # Fit the calibrator on out-of-sample predictions across recent training races (up to 10)
    # so a single low-stop race does not depress probabilities on unseen circuits.
    cal_start = max(2, len(order) - 10)
    y_val, p_val = [], []
    for j in range(cal_start, len(order)):
        before, val_race = rows(order[:j]), rows([order[j]])
        if val_race[label].nunique() < 2:
            continue
        model = create_model(before[label].astype(int).values)
        model.fit(before[COLUMNS], before[label].astype(int))
        p_val.append(model.predict_proba(val_race[COLUMNS])[:, 1])
        y_val.append(val_race[label].astype(int).values)
    y_val, p_val = np.concatenate(y_val), np.concatenate(p_val)
    calibration = LogisticRegression(C=1.0).fit(logit(p_val), y_val)

    # the real model, then the calibrated probabilities on the test race
    model = create_model(train[label].astype(int).values)
    model.fit(train[COLUMNS], train[label].astype(int))
    return FittedXGBoost(model, calibration, tuple(COLUMNS))


def predict_xgboost(train_df, test_df, label=LABEL):
    """Train on train_df, return the calibrated probabilities for each row of test_df."""
    return fit_xgboost(train_df, label).predict(test_df)
