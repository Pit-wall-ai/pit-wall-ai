"""Random forest predicting a pit stop within the next two laps (label stop_k2).

Built like the logistic model so the two compare on the same rows, with one of two input sets,
chosen per run and recorded in the run's parameters:
  base      the logistic model's five inputs, from the same feature_frame: a difference with the
            logistic regression then comes from the algorithm alone
  extended  the 21 Gold columns of the XGBoost evaluation (29 model columns once compound and
            track_status are one-hot encoded): a difference with XGBoost then comes from the
            algorithm alone

Training uses the shared training_rows (known label, outside red flags, not the stop lap
itself), dry-compound rows only by default, like the logistic model. Trees ignore scale and
accept empty values (scikit-learn 1.4 and later), so the only preparation is a one-hot encoding
of the text columns with fixed categories (same columns in every walk-forward step).

A fitted RandomForestPitModel can be saved with joblib (run_random_forest writes model.joblib)
and scored with store.predict or its own .predict(frame).
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import logistic
from .backtest import scored_mask
from .baseline import TARGET, training_rows

N_ESTIMATORS = 300
MIN_SAMPLES_LEAF = 30    # at least 30 laps per leaf: leaves give rates, not 0 % or 100 %
MAX_FEATURES = "sqrt"    # scikit-learn's default for classification, written down for the record

COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
TRACK_STATUSES = ("GREEN", "YELLOW", "SC", "VSC", "RED")

# The XGBoost evaluation's Gold columns, without pit_stops_so_far (possible leak) and the
# pressure / humidity / wind columns (they mostly identify the race).
EXTENDED_NUMERIC = [
    "stint_number", "lap_number_stint", "track_temperature", "air_temperature", "position",
    "gap_to_leader", "gap_to_ahead", "lap_speed_variation", "lap_delta_to_stint_best",
    "race_completed_pct", "laps_remaining", "total_tyre_age", "tyre_age_compound",
    "lap_delta_to_ahead",
]
EXTENDED_BINARY = ["is_pit_out_lap", "rainfall", "team_radio", "started_raining", "stopped_raining"]

FEATURE_SETS = {
    "base": {
        "numeric": list(logistic.NUMERIC),
        "binary": list(logistic.BINARY),
        "categorical": {"compound": logistic.DRY_COMPOUNDS},
    },
    "extended": {
        "numeric": EXTENDED_NUMERIC,
        "binary": EXTENDED_BINARY,
        "categorical": {"compound": COMPOUNDS, "track_status": TRACK_STATUSES},
    },
    # The extended set plus rival stops (other cars that stopped during this car's last two laps).
    # Not in Gold yet: built by pitwall.processing.rival_stops, merged by run_random_forest --extra-features.
    "extended_rivals": {
        "numeric": EXTENDED_NUMERIC + ["rivals_stopped_2laps"],
        "binary": EXTENDED_BINARY,
        "categorical": {"compound": COMPOUNDS, "track_status": TRACK_STATUSES},
    },
}

# Rows whose text value is outside the fixed categories (wet tyres in the base set, missing or
# UNKNOWN compound) get zeros in every dummy column, as in the logistic model.
_UNKNOWN_CATEGORY_WARNING = "Found unknown categories"


@dataclass
class RandomForestPitModel:
    pipeline: Pipeline
    feature_set: str
    feature_names: list[str]
    dry_only: bool

    def predict(self, frame):
        """Probability of a stop within the next two laps, one per row (same as predict_random_forest)."""
        return predict_random_forest(self, frame)


def feature_columns(feature_set="base"):
    """The input columns of a feature set, in the order the model reads them."""
    spec = FEATURE_SETS[feature_set]
    return spec["numeric"] + spec["binary"] + list(spec["categorical"])


def _as_number(series):
    """Numbers and True/False (bool or text) as float64; anything else becomes empty (NaN)."""
    if not (pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series)):
        series = series.astype("string").str.lower().map({"true": 1.0, "false": 0.0})
    values = pd.array(series, dtype="Float64").to_numpy(dtype="float64", na_value=np.nan)
    return pd.Series(values, index=series.index)


def feature_frame(df, feature_set="base"):
    """Build the model inputs from a Gold / Silver-like frame."""
    if feature_set == "base":
        return logistic.feature_frame(df)
    spec = FEATURE_SETS[feature_set]
    out = {column: _as_number(df[column]) for column in spec["numeric"] + spec["binary"]}
    for column, values in spec["categorical"].items():
        text = df[column].astype("string")
        out[column] = text.where(text.isin(values), other=pd.NA)
    return pd.DataFrame(out, index=df.index)


def fit_random_forest(train_df, target=TARGET, *, feature_set="base", dry_only=True,
                      n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
                      random_state=0, n_jobs=-1):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}: choose from {sorted(FEATURE_SETS)}")
    rows = training_rows(train_df, target)
    if dry_only:
        rows = rows[rows["compound"].astype("string").isin(logistic.DRY_COMPOUNDS)]
    if rows.empty or rows[target].nunique() < 2:
        raise ValueError("Not enough labelled rows with both outcomes to fit the random forest")

    spec = FEATURE_SETS[feature_set]
    x = feature_frame(rows, feature_set)
    y = rows[target].astype(int).to_numpy()
    pipeline = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", spec["numeric"] + spec["binary"]),
            ("cat", OneHotEncoder(categories=[list(v) for v in spec["categorical"].values()],
                                  handle_unknown="ignore", sparse_output=False),
             list(spec["categorical"])),
        ])),
        # class_weight=None keeps the observed stop rate, so the outputs stay usable as percentages.
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features=MAX_FEATURES,
            class_weight=None, n_jobs=n_jobs, random_state=random_state,
        )),
    ])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNKNOWN_CATEGORY_WARNING)
        pipeline.fit(x, y)
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    return RandomForestPitModel(pipeline=pipeline, feature_set=feature_set, feature_names=names,
                                dry_only=dry_only)


def predict_random_forest(model, df):
    """Probability of a stop within the next two laps, one per row of df."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNKNOWN_CATEGORY_WARNING)
        return model.pipeline.predict_proba(feature_frame(df, model.feature_set))[:, 1]


def make_predict_fn(**settings):
    """Adapter for backtest.run_backtest / reporting.walk_forward: predict_fn(train_df, test_df).

    A new forest is fitted at every walk-forward step, on that step's training races only.
    """
    def predict_fn(train_df, test_df):
        return predict_random_forest(fit_random_forest(train_df, **settings), test_df)
    return predict_fn


def _input_of(column, categorical):
    """'num__total_tyre_age' -> 'total_tyre_age'; 'cat__compound_SOFT' -> 'compound'."""
    name = column.split("__", 1)[1]
    for category_column in categorical:
        if name.startswith(f"{category_column}_"):
            return category_column
    return name


def importance_table(model, eval_df, target=TARGET, *, n_repeats=5, random_state=0):
    """How much each input matters, measured on laps the model never saw.

    ap_drop_mean / ap_drop_std: drop in average precision when that input is shuffled
    (permutation importance; compound counts as one input). Measured on the scored laps of
    eval_df (labelled, outside SC/VSC), like the walk-forward scores. An input that never varies
    on those laps shows 0 by construction: is_neutralised is always 0 there, since SC/VSC laps
    are not scored.
    impurity_importance: the forest's built-in importance, summed per input. It favours
    columns with many distinct values, so it is indicative only.
    """
    rows = eval_df[scored_mask(eval_df, target)]
    x = feature_frame(rows, model.feature_set)
    y = rows[target].astype(int).to_numpy()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNKNOWN_CATEGORY_WARNING)
        result = permutation_importance(model.pipeline, x, y, scoring="average_precision",
                                        n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    categorical = FEATURE_SETS[model.feature_set]["categorical"]
    impurity = pd.Series(model.pipeline.named_steps["clf"].feature_importances_,
                         index=[_input_of(name, categorical) for name in model.feature_names])
    table = pd.DataFrame({
        "feature": list(x.columns),
        "ap_drop_mean": result.importances_mean,
        "ap_drop_std": result.importances_std,
    })
    table["impurity_importance"] = table["feature"].map(impurity.groupby(level=0).sum()).fillna(0.0)
    return table.sort_values("ap_drop_mean", ascending=False, ignore_index=True)
