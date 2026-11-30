"""Logistic Regression on five causal features.

Features:
  1. compound (dry tyre one-hot: SOFT / MEDIUM / HARD)
  2. total_tyre_age
  3. laps_remaining
  4. stint_number
  5. is_neutralised (SC / VSC)

Training uses only dry-compound rows with a known label, outside red flags and outside the
stop lap itself. Wet / unknown compounds keep all compound dummies at 0 at prediction time.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baseline import TARGET, training_rows, tyre_age

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
NUMERIC = ["total_tyre_age", "laps_remaining", "stint_number"]
BINARY = ["is_neutralised"]
CATEGORICAL = ["compound"]
FEATURE_COLUMNS = NUMERIC + BINARY + CATEGORICAL


@dataclass
class LogisticPitModel:
    pipeline: Pipeline
    feature_names: list[str]
    dry_only: bool
    C: float


def feature_frame(df):
    """Build the five model inputs from a Gold / Silver-like frame."""
    compound = df["compound"].astype("string")
    # The encoder maps wet and unknown compounds to zeros across the three dry-tyre columns.
    compound = compound.where(compound.isin(DRY_COMPOUNDS), other=pd.NA)
    return pd.DataFrame({
        # Share the baseline's age cap and use stint laps when total tyre age is missing.
        "total_tyre_age": tyre_age(df),
        "laps_remaining": pd.to_numeric(df["laps_remaining"], errors="coerce").astype("float64"),
        "stint_number": pd.to_numeric(df["stint_number"], errors="coerce").astype("float64"),
        "is_neutralised": df["track_status"].isin(["SC", "VSC"]).astype("float64").to_numpy(),
        "compound": compound,
    }, index=df.index)


def fit_logistic(train_df, target=TARGET, *, C=1.0, dry_only=True, random_state=0):
    rows = training_rows(train_df, target)
    if dry_only:
        rows = rows[rows["compound"].astype("string").isin(DRY_COMPOUNDS)]
    if rows.empty or rows[target].nunique() < 2:
        raise ValueError("Not enough labelled dry-compound rows to fit the logistic model")

    x = feature_frame(rows)
    y = rows[target].astype(int).to_numpy()
    pipeline = Pipeline([
        ("prep", ColumnTransformer([
            # Learn medians and scaling from the training fold and reuse them at prediction time.
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(categories=[list(DRY_COMPOUNDS)], handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL),
        ])),
        # Keep the observed class balance when fitting probabilities for the rare stop outcome.
        ("clf", LogisticRegression(
            C=C, max_iter=1000, solver="lbfgs", random_state=random_state,
        )),
    ])
    pipeline.fit(x, y)
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    return LogisticPitModel(pipeline=pipeline, feature_names=names, dry_only=dry_only, C=C)


def predict_logistic(model, df):
    # Select the probability for label 1, meaning a pit stop within the next two laps.
    return model.pipeline.predict_proba(feature_frame(df))[:, 1]


def logistic_baseline(train_df, test_df):
    """Adapter for backtest.run_backtest / reporting.walk_forward."""
    return predict_logistic(fit_logistic(train_df), test_df)


def coefficient_table(model):
    """Readable coefficients after the feature pipeline (one row per transformed feature)."""
    clf = model.pipeline.named_steps["clf"]
    return pd.DataFrame({
        "feature": model.feature_names,
        "coefficient": clf.coef_.ravel(),
    }).assign(intercept=float(clf.intercept_[0]))
