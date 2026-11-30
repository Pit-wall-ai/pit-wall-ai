"""Tyre baseline: empirical pit-stop rate by compound and tyre age.

The probability of a stop in the next two laps is read from a table built on the training
races: one cell per compound and per lap of tyre age. Each cell is smoothed towards the rate
of its compound, and the rate of a compound never decreases as the tyre gets older.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

KEYS = ["session_key", "driver_number", "lap_number"]
TARGET = "stop_k2"
AGE_CAP = 40             # older tyres share the last cell
PRIOR_STRENGTH = 15.0    # equivalent training laps added from the prior at each smoothing step


@dataclass
class TyreHazard:
    # Each compound/age cell stores n eligible laps, k positive labels, and final probability p.
    table: pd.DataFrame
    compound_rates: dict[str, float]
    global_rate: float
    age_cap: int


def tyre_age(df, age_cap=AGE_CAP):
    """Laps on the tyre set including prior use (stint laps if unknown), capped at age_cap."""
    age = pd.to_numeric(df["total_tyre_age"], errors="coerce").astype("float64")
    stint = pd.to_numeric(df["lap_number_stint"], errors="coerce").astype("float64")
    return age.fillna(stint).clip(upper=age_cap)


def training_rows(df, target=TARGET):
    """Rows with a known label, outside red flags, and not the stop lap itself."""
    # A positive stop_k1 on lap N identifies a stop on lap N+1 for the same driver and race.
    stop_laps = df.loc[df["stop_k1"].eq(1).to_numpy(dtype=bool, na_value=False), KEYS].copy()
    stop_laps["lap_number"] += 1
    is_stop_lap = (
        df[KEYS].merge(stop_laps.assign(stop_lap=True), on=KEYS, how="left")["stop_lap"]
        .notna().to_numpy()
    )
    known = df[target].notna().to_numpy(dtype=bool, na_value=False)
    not_red = df["track_status"].ne("RED").to_numpy(dtype=bool, na_value=True)
    return df[known & not_red & ~is_stop_lap]


def fit_tyre_hazard(train_df, target=TARGET, *, age_cap=AGE_CAP, prior_strength=PRIOR_STRENGTH,
                    monotonic=True):
    rows = training_rows(train_df, target)
    data = pd.DataFrame({
        "compound": rows["compound"].astype("string"),
        "tyre_age": tyre_age(rows, age_cap),
        "y": rows[target].astype("float64"),
    })
    global_rate = float(data["y"].mean()) if len(data) else 0.0

    known_compound = data[data["compound"].notna()]
    by_compound = known_compound.groupby("compound")["y"].agg(["size", "sum"])
    # Pool all ages for each compound and shrink its rate towards the global average.
    compound_rates = {
        str(name): float((row["sum"] + prior_strength * global_rate) / (row["size"] + prior_strength))
        for name, row in by_compound.iterrows()
    }

    cells = (
        known_compound.dropna(subset=["tyre_age"]).astype({"tyre_age": "int64"})
        .groupby(["compound", "tyre_age"])["y"].agg(n="size", k="sum")
    )
    grid = pd.MultiIndex.from_product([sorted(compound_rates), range(1, age_cap + 1)],
                                      names=["compound", "tyre_age"])
    table = cells.reindex(grid, fill_value=0).reset_index().astype({"n": "int64", "k": "int64"})
    # Shrink each age cell towards its compound rate. Unseen ages start at that rate.
    prior = table["compound"].map(compound_rates).astype("float64")
    weight = table["n"] + prior_strength
    table["p"] = ((table["k"] + prior_strength * prior) / weight.where(weight > 0)).fillna(prior)

    if monotonic:
        # Enforce non-decreasing risk by age within each compound, giving denser cells more weight.
        for _, cell in table.groupby("compound"):
            iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0)
            table.loc[cell.index, "p"] = iso.fit_transform(
                cell["tyre_age"], cell["p"], sample_weight=np.maximum(weight[cell.index], 1e-6))

    return TyreHazard(table=table, compound_rates=compound_rates, global_rate=global_rate, age_cap=age_cap)


def predict_tyre_hazard(model, df):
    """Cell rate; compound rate when the age is unknown; global rate for an unseen compound."""
    keys = pd.DataFrame({
        "compound": df["compound"].astype("string").fillna("").to_numpy(),
        "tyre_age": tyre_age(df, model.age_cap).fillna(0).astype("int64").to_numpy(),
    })
    table = model.table[["compound", "tyre_age", "p"]].astype({"compound": "string"})
    p = keys.merge(table, on=["compound", "tyre_age"], how="left")["p"]
    p = p.fillna(keys["compound"].map(model.compound_rates)).fillna(model.global_rate)
    return p.to_numpy(dtype="float64")


def tyre_baseline(train_df, test_df):
    """Adapter for backtest.run_backtest: fit on the training races, predict the test race."""
    return predict_tyre_hazard(fit_tyre_hazard(train_df), test_df)
