"""Gold: lap_state.csv (Silver) -> features_matrix (one row per driver and per lap).

Usage:
    python src/processing/features.py 2026

Reads  <PITWALL_DATA_DIR>/silver/openf1/<year>/lap_state.csv
Writes <PITWALL_DATA_DIR>/gold/openf1/<year>/features_matrix.csv

Golden rule: a feature of lap N only uses information known at the end of lap N (never the future).
Only the labels look ahead, and they live in their own function.
The `add_*` functions are the same for training (batch) and for replay: no gap between the two.
"""
import os
import sys
from pathlib import Path

import pandas as pd

if __package__:
    from .schema_lap_state import read_lap_state_csv
else:
    from schema_lap_state import read_lap_state_csv

KEYS = ["session_key", "driver_number", "lap_number"]
DRIVER = ["session_key", "driver_number"]

# Race kept aside: the model never sees it during training (Las Vegas 2026).
INFERENCE_SESSIONS = [11420]

# Columns the model is allowed to read (no identifiers, no season, no labels).
FEATURES = [
    "is_pit_out_lap", "stint_number", "compound", "lap_number_stint", "pit_stops_so_far",
    "track_status", "rainfall", "track_temperature", "air_temperature", "humidity", "pressure",
    "wind_speed", "wind_direction", "team_radio", "position", "gap_to_leader", "gap_to_ahead",
    "started_raining", "stopped_raining", "lap_speed_variation", "lap_delta_to_stint_best",
    "race_completed_pct", "laps_remaining", "total_tyre_age", "tyre_age_compound", "lap_delta_to_ahead",
]
LABELS = ["stop_k1", "stop_k2", "stop_k3"]


# ---------------------------------------------------------------------------
# 1. Simple features (computed from lap N only)
# ---------------------------------------------------------------------------
def add_simple_features(df):
    # lap_number_stint comes from Silver (laps done on the current tyre set, 1 on its first lap)
    # total tyre age = age when fitted + laps done in this stint (the age at the start is counted once)
    df["total_tyre_age"] = df["tyre_age_at_start"] + df["lap_number_stint"]
    # race progress (total_laps = SCHEDULED number of laps, known before the start)
    df["race_completed_pct"] = df["lap_number"] / df["total_laps"] * 100
    df["laps_remaining"] = df["total_laps"] - df["lap_number"]
    return df


# ---------------------------------------------------------------------------
# 2. Rain: compare with the previous lap of the same driver
# ---------------------------------------------------------------------------
def add_rain_features(df):
    df = df.sort_values(KEYS)
    before = df.groupby(DRIVER)["rainfall"].shift(1)
    # fillna(False): if the weather is unknown (empty), the rain did not "start" or "stop"
    df["started_raining"] = ((df["rainfall"] == True) & (before == False)).fillna(False).astype(bool)    # noqa: E712
    df["stopped_raining"] = ((df["rainfall"] == False) & (before == True)).fillna(False).astype(bool)    # noqa: E712
    return df


# ---------------------------------------------------------------------------
# 3. Pace over the current stint. Empty while the stint has 5 laps or fewer.
# ---------------------------------------------------------------------------
def add_pace_features(df):
    df = df.sort_values(KEYS)
    by_stint = df.groupby(DRIVER + ["stint_number"])["lap_duration_sec"]

    # lap_speed_variation: average of the last 3 laps (N-2, N-1, N)
    # minus the same average two laps earlier (N-4, N-3, N-2). So it needs 5 laps in the stint.
    average_3_laps = by_stint.transform(lambda laps: laps.rolling(3).mean())
    average_2_laps_ago = average_3_laps.groupby([df["session_key"], df["driver_number"], df["stint_number"]]).shift(2)
    df["lap_speed_variation"] = average_3_laps - average_2_laps_ago

    # lap_delta_to_stint_best: best lap of the stint UP TO this lap (cummin), never the future
    best_so_far = by_stint.cummin()
    df["lap_delta_to_stint_best"] = df["lap_duration_sec"] - best_so_far

    too_early = (df["lap_number_stint"] <= 5).fillna(False).astype(bool)   # unknown stint: no mask
    df.loc[too_early, ["lap_speed_variation", "lap_delta_to_stint_best"]] = float("nan")
    return df


# ---------------------------------------------------------------------------
# 4. Pace compared with the car in front (same lap, position - 1)
# ---------------------------------------------------------------------------
def add_delta_to_ahead(df):
    ahead = df[["session_key", "lap_number", "position", "lap_duration_sec"]].copy()
    ahead["position"] = ahead["position"] + 1          # the P3 car becomes "the car in front" of P4
    ahead = ahead.rename(columns={"lap_duration_sec": "ahead_lap_duration"})
    df = df.merge(ahead, on=["session_key", "lap_number", "position"], how="left")
    df["lap_delta_to_ahead"] = df["lap_duration_sec"] - df["ahead_lap_duration"]   # empty for P1
    return df.drop(columns="ahead_lap_duration")


# ---------------------------------------------------------------------------
# 5. Tyre age compared with the usual age at a stop, computed from EARLIER RACES only
# ---------------------------------------------------------------------------
def add_tyre_age_compound(df):
    stops = df[df["is_pit_lap"] & df["compound"].notna()]
    df["tyre_age_compound"] = float("nan")
    for session, date in df.groupby("session_key")["race_date"].first().items():
        earlier = stops[stops["race_date"] < date]                  # strictly before this race
        average_age = earlier.groupby("compound")["total_tyre_age"].mean().astype("float64")
        rows = df["session_key"] == session
        age = df.loc[rows, "total_tyre_age"].astype("float64")
        df.loc[rows, "tyre_age_compound"] = age / df.loc[rows, "compound"].map(average_age).astype("float64")
    return df


# ---------------------------------------------------------------------------
# 6. Labels (the only ones that look ahead): will there be a stop in the next k laps?
# ---------------------------------------------------------------------------
def add_labels(df):
    """stop_kK = is there a stop in the next K laps (laps N+1 ... N+K)?
    - 1 if a stop is confirmed in the window (even if the window is incomplete)
    - 0 if ALL laps of the window exist and none of them is a stop
    - empty (NaN) otherwise (a lap is missing and no stop is confirmed)
    We look at the real lap numbers (not "the next row") and we use every row,
    even those without tyre info: a stop lap without tyre info still labels the laps before it."""
    for j in (1, 2, 3):
        future = df[KEYS + ["is_pit_lap"]].copy()
        future["lap_number"] = future["lap_number"] - j          # lap N+j is attached to lap N
        df = df.merge(future.rename(columns={"is_pit_lap": f"pit_in_{j}"}), on=KEYS, how="left")

    for k in (1, 2, 3):
        window = df[[f"pit_in_{j}" for j in range(1, k + 1)]]
        stop_found = (window == True).any(axis=1)                # noqa: E712
        all_laps_seen = window.notna().all(axis=1)
        df[f"stop_k{k}"] = float("nan")
        df.loc[all_laps_seen, f"stop_k{k}"] = 0.0
        df.loc[stop_found, f"stop_k{k}"] = 1.0
    return df.drop(columns=["pit_in_1", "pit_in_2", "pit_in_3"])


# ---------------------------------------------------------------------------
# 7. Split and race date (for the walk-forward)
# ---------------------------------------------------------------------------
def add_split(df):
    df["race_date"] = df.groupby("session_key")["date_start"].transform("min").dt.date
    df["split"] = "train"
    df.loc[df["session_key"].isin(INFERENCE_SESSIONS), "split"] = "inference"
    return df


# ---------------------------------------------------------------------------
# Put everything together
# ---------------------------------------------------------------------------
def build_features(lap_state, include_labels: bool = True):
    """Silver -> Gold (all the races of the file)."""
    int_cols = ["stint_number", "lap_number_stint", "total_tyre_age", "laps_remaining"]

    df = lap_state.copy()
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True)
    df = add_split(df)
    df = add_simple_features(df)
    df = add_rain_features(df)
    df = add_pace_features(df)
    df = add_tyre_age_compound(df)
    df = add_delta_to_ahead(df)

    if include_labels:
        df = add_labels(df)
        int_cols = LABELS + int_cols

    # Nullable integers (Int64): 0 or 1 instead of 0.0 or 1.0, and empty values stay empty
    for column in int_cols:
        df[column] = df[column].astype("Int64")

    output_labels = LABELS if include_labels else []
    columns = KEYS + ["season", "race_date", "split"] + FEATURES + output_labels
    return df[columns].sort_values(KEYS).reset_index(drop=True)

def main(year):
    root = Path(os.environ.get("PITWALL_DATA_DIR", "data"))
    silver_file = root / "silver" / "openf1" / str(year) / "lap_state.csv"
    gold_folder = root / "gold" / "openf1" / str(year)
    gold_folder.mkdir(parents=True, exist_ok=True)

    features = build_features(read_lap_state_csv(silver_file))   # same types as the Silver contract

    features.to_csv(gold_folder / "features_matrix.csv", index=False)
    print(len(features), "rows written to", gold_folder)
    print(features.groupby("split").size())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
