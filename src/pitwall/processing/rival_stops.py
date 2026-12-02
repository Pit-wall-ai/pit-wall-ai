"""Rival stops: how many other cars stopped during this car's last two laps.

`rivals_stopped_2laps` on lap N counts the other cars of the race whose stop lap (in-lap) ended during
this car's last two laps, on the clock: in (t_end(N-2), t_end(N)], where t_end is the time the car
finished the lap (start of its next lap in OpenF1 `laps.json`, else start + lap duration). On laps 1
and 2 the window starts at the race start. Everything counted is known when the car crosses the line
at the end of lap N. A car's stop on lap L is read from Gold (`stop_k1 == 1` on lap L - 1), an event
that is over once lap L has ended. Empty when a lap end time is missing or the race has no `laps.json`.

Not part of the Gold pipeline yet: written to its own CSV, merged by
`pitwall.models.run_random_forest --extra-features`.

Usage:
    python -m pitwall.processing.rival_stops --bronze DIR [--seasons 2023 2024 2025 2026]
        [--out data/extra/rival_stops.csv]

DIR holds the bronze layout <year>/<session_key>_<slug>/laps.json, for example after
    aws s3 sync s3://pitwall-ai-data/bronze/openf1/ DIR --exclude "*" --include "*/laps.json"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["session_key", "driver_number", "lap_number"]
COLUMN = "rivals_stopped_2laps"


def lap_end_times(laps: pd.DataFrame) -> pd.DataFrame:
    """Clock time (seconds since 1970, UTC) at which each car finished each lap."""
    laps = laps[["driver_number", "lap_number", "date_start", "lap_duration"]].copy()
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    laps = laps.sort_values(["driver_number", "lap_number"])
    next_start = laps.groupby("driver_number")["date_start"].shift(-1)
    next_lap = laps.groupby("driver_number")["lap_number"].shift(-1)
    next_start = next_start.where(next_lap == laps["lap_number"] + 1)
    end = next_start.fillna(laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s"))
    laps["t_end"] = (end - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    return laps[["driver_number", "lap_number", "t_end"]]


def race_rival_stops(race: pd.DataFrame, ends: pd.DataFrame) -> pd.Series:
    """`rivals_stopped_2laps` for the Gold rows of one race, sorted by driver and lap."""
    g = race[KEYS + ["stop_k1"]].copy()
    g["stopped_this_lap"] = (g["stop_k1"].eq(1).groupby(g["driver_number"])
                             .shift(1, fill_value=False).astype(bool))
    g = g.merge(ends, on=["driver_number", "lap_number"], how="left")     # keeps the row order
    g["t_before"] = g.groupby("driver_number")["t_end"].shift(2)          # end of lap N-2
    g.loc[g["lap_number"] <= 2, "t_before"] = -np.inf                     # laps 1-2: from the start
    events = np.sort(g.loc[g["stopped_this_lap"] & g["t_end"].notna(), "t_end"].to_numpy())
    total = (np.searchsorted(events, g["t_end"].fillna(np.inf).to_numpy(), side="right")
             - np.searchsorted(events, g["t_before"].fillna(np.inf).to_numpy(), side="right"))
    own = (g["stopped_this_lap"].astype(int)
           + g.groupby("driver_number")["stopped_this_lap"].shift(1, fill_value=False).astype(int))
    value = (total - own.to_numpy()).astype("float64")
    value[(g["t_end"].isna() | g["t_before"].isna()).to_numpy()] = np.nan
    return pd.Series(value, index=race.index, name=COLUMN)


def laps_files(bronze) -> dict:
    """{session_key: path of its laps.json} under a bronze folder."""
    return {int(path.parent.name.split("_")[0]): path for path in Path(bronze).glob("*/*_*/laps.json")}


def build(gold: pd.DataFrame, bronze) -> pd.DataFrame:
    """One row per Gold row: the three keys and `rivals_stopped_2laps`."""
    gold = gold.sort_values(KEYS).reset_index(drop=True)
    files = laps_files(bronze)
    values = pd.Series(np.nan, index=gold.index, name=COLUMN)
    for session, race in gold.groupby("session_key", sort=False):
        if session in files:
            ends = lap_end_times(pd.DataFrame(json.loads(files[session].read_text(encoding="utf-8"))))
            values.loc[race.index] = race_rival_stops(race, ends)
    return gold[KEYS].assign(**{COLUMN: values})


def main(argv=None):
    from pitwall.models.backtest import load_gold_seasons

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bronze", required=True, help="Folder with <year>/<session_key>_<slug>/laps.json")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--out", default="data/extra/rival_stops.csv")
    args = parser.parse_args(argv)

    gold, _ = load_gold_seasons(seasons=args.seasons)
    table = build(gold, args.bronze)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"{len(table)} rows written to {out} ({table[COLUMN].notna().mean():.1%} filled)")
    without = sorted(set(table["session_key"]) - set(laps_files(args.bronze)))
    if without:
        print("Races without laps.json (column left empty):", without)
    return out


if __name__ == "__main__":
    main()
