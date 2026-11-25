"""Silver OpenF1: Bronze (JSON) -> lap_state.csv (one row per driver and per lap).

Usage:
    python silver.py 2026

Data is read from  <PITWALL_DATA_DIR>/bronze/openf1/<year>/<race>/*.json
and written to     <PITWALL_DATA_DIR>/silver/openf1/<year>/:
    lap_state.csv, pit_rejected.csv, quality_report_<year>.csv
PITWALL_DATA_DIR defaults to "data".
"""
import os
import sys
from pathlib import Path

import pandas as pd

KEYS = ["session_key", "driver_number", "lap_number"]    # one row = one driver on one lap
DRIVER = ["session_key", "driver_number"]
PIT_MAX_SEC = 60                                          # a longer stop = red flag
WEATHER = ["rainfall", "track_temperature", "air_temperature", "humidity", "pressure", "wind_speed",
           "wind_direction"]
COLUMNS = ["course", "season", "session_key", "driver_number", "lap_number", "date_start", "lap_duration_sec",
           "total_laps", "is_pit_out_lap", "stint_number", "compound", "tyre_age_laps", "tyre_age_at_start",
           "pit_stops_so_far", "track_status"] + WEATHER + ["team_radio", "is_pit_lap", "position",
           "gap_to_leader", "gap_to_ahead", "gap_to_behind"]

# Known status of the races (any other race = "ok")
STATUS_BY_YEAR = {
    "2026": {
        "11299_monaco-grand-prix":      "special_regime: red flag late in the race, stops > 60 s rejected",
        "11353_dutch-grand-prix":       "special_regime: red flag, stops > 60 s rejected",
        "11361_italian-grand-prix":     "special_regime: red flag on lap 3, stops > 60 s rejected",
        "11404_mexico-city-grand-prix": "special_regime: red flag, stops > 60 s rejected",
        "11234_australian-grand-prix":  "ok: inconsistent pit.json, 14 stops recovered from laps.json",
    },
}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_bronze(folder, filename):
    """Read one Bronze JSON file. Missing file = empty table."""
    path = Path(folder) / filename
    return pd.read_json(path) if path.exists() else pd.DataFrame()


def to_datetime(column):
    return pd.to_datetime(column, utc=True, format="ISO8601").astype("datetime64[ns, UTC]")


# ---------------------------------------------------------------------------
# 1. Laps
# ---------------------------------------------------------------------------
def prepare_laps(laps, year):
    """One row per finished lap, with date_end (start + duration, otherwise start of the next lap)."""
    laps = laps.drop_duplicates(KEYS)
    out = laps[KEYS + ["date_start", "lap_duration", "is_pit_out_lap"]].copy()
    out["is_pit_out_lap"] = out["is_pit_out_lap"].fillna(False).astype(bool)
    out["date_start"] = to_datetime(out["date_start"])
    out = out.rename(columns={"lap_duration": "lap_duration_sec"}).astype({k: "int64" for k in KEYS})
    out = out.sort_values(KEYS)
    end = out["date_start"] + pd.to_timedelta(out["lap_duration_sec"], unit="s")
    out["date_end"] = end.fillna(out.groupby(DRIVER)["date_start"].shift(-1))
    out = out[out["date_end"].notna()].reset_index(drop=True)
    out["season"] = int(year)
    out["total_laps"] = out["lap_number"].max()
    return out


# ---------------------------------------------------------------------------
# 2. Stints
# ---------------------------------------------------------------------------
def find_stints(stints):
    """Keep the real stints: remove "ghost" stints (same compound as the previous one and shorter than 3 laps)."""
    stints = stints[stints["lap_start"] <= stints["lap_end"]].sort_values(DRIVER + ["lap_start"]).copy()
    if "tyre_age_at_start" not in stints.columns:
        stints["tyre_age_at_start"] = 0
    stints["length"] = stints["lap_end"] - stints["lap_start"] + 1
    previous_compound = stints.groupby(DRIVER)["compound"].shift(1)
    previous_length = stints.groupby(DRIVER)["length"].shift(1)
    is_real = (previous_compound.isna() | (stints["compound"] != previous_compound)
               | ((previous_length >= 3) & (stints["length"] >= 3)))
    stints = stints[is_real].copy()
    stints["stint_number"] = stints.groupby(DRIVER).cumcount() + 1
    stints["stint_start"] = stints["lap_start"].astype("int64")
    return stints[DRIVER + ["stint_start", "stint_number", "compound", "tyre_age_at_start"]]


def add_stints(laps, stints):
    """Stint of each lap = the last stint started before this lap."""
    laps = pd.merge_asof(laps.sort_values("lap_number"), stints.sort_values("stint_start"),
                         left_on="lap_number", right_on="stint_start", by=DRIVER)
    laps["tyre_age_laps"] = laps["lap_number"] - laps["stint_start"] + 1
    return laps.drop(columns="stint_start").sort_values(KEYS).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Pit stops
# ---------------------------------------------------------------------------
def find_pit_stops(pit, stints):
    """A stop from pit.json is real if it matches the start of a real stint.
    Otherwise it is rejected, with the reason in the reject_reason column."""
    stops = pit.drop_duplicates(KEYS).copy()
    starts = stints[stints["stint_number"] > 1]
    merged = stops.merge(starts, on=DRIVER, how="left")
    merged["matches_stint"] = (merged["stint_start"] - merged["lap_number"]).isin([0, 1])  # stop on the start lap or just before
    stops = stops.join(merged.groupby(KEYS)["matches_stint"].any(), on=KEYS)
    duration = stops["pit_duration"] if "pit_duration" in stops else stops["lane_duration"]
    stops["reject_reason"] = ""
    stops.loc[~stops["matches_stint"], "reject_reason"] = "not a real stint change"
    stops.loc[duration > PIT_MAX_SEC, "reject_reason"] = "stop too long (red flag?)"
    stops.loc[stops["lap_number"] == 1, "reject_reason"] = "stop on lap 1"
    return stops


def recover_missing_pit_stops(stops, stints, laps):
    """pit.json is sometimes wrong or incomplete. If a real stint has no stop (on its start lap or just
    before), we confirm it with laps.json: the pit out lap (is_pit_out_lap)."""
    starts = stints[stints["stint_number"] > 1]
    out_laps = laps[laps["is_pit_out_lap"]]
    recovered = []
    for _, row in starts.iterrows():
        session, driver, start = row["session_key"], row["driver_number"], row["stint_start"]
        driver_stops = stops[(stops["session_key"] == session) & (stops["driver_number"] == driver)]
        if (start - driver_stops["lap_number"]).isin([0, 1]).any():
            continue
        out = out_laps[(out_laps["driver_number"] == driver) & out_laps["lap_number"].isin([start, start + 1])]
        if len(out):
            stop_lap = int(out["lap_number"].min()) - 1
            recovered.append({"session_key": session, "driver_number": driver, "lap_number": stop_lap,
                              "matches_stint": True, "reject_reason": "stop on lap 1" if stop_lap == 1 else ""})
    if recovered:
        print(f"   {len(recovered)} stop(s) recovered from laps.json (missing from pit.json)")
        stops = pd.concat([stops, pd.DataFrame(recovered)], ignore_index=True)
    return stops


def add_pit_stops(laps, stops):
    """is_pit_lap = real stop on this lap. pit_stops_so_far = number of real stops made until then."""
    real = stops[stops["reject_reason"] == ""][KEYS].drop_duplicates().assign(is_pit_lap=True)
    laps = laps.merge(real, on=KEYS, how="left").sort_values(KEYS)
    laps["is_pit_lap"] = laps["is_pit_lap"].fillna(False).astype(bool)
    laps["pit_stops_so_far"] = laps.groupby(DRIVER)["is_pit_lap"].cumsum()
    return laps.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Track status: GREEN < YELLOW < VSC < SC < RED
# ---------------------------------------------------------------------------
def neutralisation_windows(starts, ends, greens, race_end):
    """(start, end) of each neutralisation. With no end message: until the next green flag."""
    windows = []
    for start in starts:
        end = next((x for x in ends if x > start), None)
        if end is None:
            end = next((x for x in greens if x > start), race_end)
            print("   WARNING: neutralisation without an end message at", start)
        windows.append((start, end))
    return windows


def add_track_status(laps, race_control):
    laps["track_status"] = "GREEN"
    if race_control.empty:
        return laps
    rc = race_control.copy()
    rc["date"] = to_datetime(rc["date"])
    rc["message"] = rc["message"].fillna("")
    rc = rc.sort_values("date")
    race_end = rc["date"].max()
    greens = rc[(rc["category"] == "Flag") & (rc["scope"] == "Track") & rc["flag"].isin(["GREEN", "CLEAR"])]["date"].tolist()
    safety_car = rc[rc["category"] == "SafetyCar"]

    def messages(texts):
        return safety_car[safety_car["message"].isin(texts)]["date"].tolist()

    yellows = []                                         # yellow flag in a sector, until its CLEAR
    for _, events in rc[(rc["category"] == "Flag") & (rc["scope"] == "Sector")].groupby("sector"):
        start = None
        for date, flag in zip(events["date"], events["flag"]):
            if flag in ("YELLOW", "DOUBLE YELLOW") and start is None:
                start = date
            elif flag == "CLEAR" and start is not None:
                yellows.append((start, date))
                start = None
        if start is not None:
            yellows.append((start, race_end))

    reds = rc[(rc["flag"] == "RED") | rc["message"].str.upper().str.startswith("RED FLAG")]["date"].tolist()
    vsc = neutralisation_windows(messages(["VIRTUAL SAFETY CAR DEPLOYED", "VSC DEPLOYED"]),
                                 messages(["VIRTUAL SAFETY CAR ENDING", "VSC ENDING"]), greens, race_end)
    sc = neutralisation_windows(messages(["SAFETY CAR DEPLOYED"]), messages(["SAFETY CAR IN THIS LAP"]),
                                greens, race_end)
    red = neutralisation_windows(reds, greens, greens, race_end)

    for status, windows in [("YELLOW", yellows), ("VSC", vsc), ("SC", sc), ("RED", red)]:   # the last one wins
        for start, end in windows:
            in_window = (laps["date_end"] >= start) & (laps["date_start"] <= end)
            laps.loc[in_window, "track_status"] = status
    return laps


# ---------------------------------------------------------------------------
# 5. Weather, 6. Radio
# ---------------------------------------------------------------------------
def add_weather(laps, weather):
    """Last known weather measure at the end of the lap (10 minutes old at most)."""
    if weather.empty:
        for column in WEATHER:
            laps[column] = float("nan")
    else:
        weather = weather.copy()
        weather["date"] = to_datetime(weather["date"])
        weather = weather.reindex(columns=["date"] + WEATHER).sort_values("date")
        laps = pd.merge_asof(laps.sort_values("date_end"), weather, left_on="date_end", right_on="date",
                             direction="backward", tolerance=pd.Timedelta("10min")).drop(columns="date")
        laps = laps.sort_values(KEYS).reset_index(drop=True)
    laps["rainfall"] = laps["rainfall"].fillna(0) > 0
    laps["wind_direction"] = laps["wind_direction"] % 360
    return laps


def add_radio(laps, radio):
    """team_radio = the driver had at least one radio message during the lap."""
    laps["team_radio"] = False
    if radio.empty:
        return laps
    radio = radio.copy()
    radio["date"] = to_datetime(radio["date"])
    for driver, driver_laps in laps.groupby("driver_number"):
        dates = radio[radio["driver_number"] == driver]["date"]
        laps.loc[driver_laps.index, "team_radio"] = [((dates >= start) & (dates < end)).any()
                                                     for start, end in zip(driver_laps["date_start"],
                                                                           driver_laps["date_end"])]
    return laps


# ---------------------------------------------------------------------------
# 7. Position and gaps (in ms)
# ---------------------------------------------------------------------------
def add_ranking(laps):
    """Order of arrival on the line at each lap. gap_to_leader is empty for a lapped driver."""
    laps = laps.copy()
    laps["end_sec"] = (laps["date_end"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    laps = laps.sort_values(["lap_number", "end_sec"])
    per_lap = laps.groupby("lap_number")["end_sec"]
    laps["position"] = per_lap.rank(method="first").astype("Int64")
    laps["gap_to_leader"] = (laps["end_sec"] - per_lap.transform("min")) * 1000
    laps["gap_to_ahead"] = per_lap.diff() * 1000
    laps["gap_to_behind"] = (per_lap.shift(-1) - laps["end_sec"]) * 1000
    leader_lap = laps[laps["position"] == 1].set_index("lap_number")["lap_duration_sec"]
    lapped = laps["gap_to_leader"] > laps["lap_number"].map(leader_lap) * 1000
    laps.loc[lapped, "gap_to_leader"] = float("nan")
    return laps.drop(columns="end_sec")


# ---------------------------------------------------------------------------
# One race, then one year
# ---------------------------------------------------------------------------
def process_race(folder, year):
    """Bronze -> lap_state of one race. Returns (lap_state, stops)."""
    folder = Path(folder)
    laps = prepare_laps(read_bronze(folder, "laps.json"), year)

    stints = find_stints(read_bronze(folder, "stints.json"))
    laps = add_stints(laps, stints)

    stops = find_pit_stops(read_bronze(folder, "pit.json"), stints)
    stops = recover_missing_pit_stops(stops, stints, laps)
    stops["is_real_stop"] = stops["reject_reason"] == ""
    laps = add_pit_stops(laps, stops)

    laps = add_track_status(laps, read_bronze(folder, "race_control.json"))
    laps = add_weather(laps, read_bronze(folder, "weather.json"))
    laps = add_radio(laps, read_bronze(folder, "team_radio.json"))
    laps = add_ranking(laps)

    laps["tyre_age_at_start"] = laps["tyre_age_at_start"].fillna(0).astype("int64")
    laps["stint_number"] = laps["stint_number"].astype("Int64")
    laps["tyre_age_laps"] = laps["tyre_age_laps"].astype("Int64")
    laps["course"] = folder.name
    return laps[COLUMNS].sort_values(KEYS).reset_index(drop=True), stops


def main(year):
    root = Path(os.environ.get("PITWALL_DATA_DIR", "data"))
    bronze = root / "bronze" / "openf1" / year
    silver = root / "silver" / "openf1" / year
    silver.mkdir(parents=True, exist_ok=True)
    statuses = STATUS_BY_YEAR.get(year, {})
    races = sorted(p for p in bronze.iterdir() if p.is_dir())
    print(len(races), "races in", bronze)

    report, all_laps, all_rejected = [], [], []
    for folder in races:
        course = folder.name
        status = statuses.get(course, "ok")
        try:
            lap_state, stops = process_race(folder, year)
        except Exception as error:
            print("ERROR", course, error)
            report.append({"course": course, "status": f"error: {error}"})
            continue
        n_drivers = lap_state["driver_number"].nunique()
        n_stops = int(lap_state["is_pit_lap"].sum())
        report.append({
            "course": course, "drivers": n_drivers, "laps": len(lap_state), "raw_stops": len(stops),
            "real_stops": n_stops, "real_stops_per_driver": round(n_stops / n_drivers, 2),
            "neutralised_laps": int(lap_state["track_status"].isin(["SC", "VSC"]).sum()),
            "red_flag_laps": int((lap_state["track_status"] == "RED").sum()),
            "laps_without_weather": int(lap_state["air_temperature"].isna().sum()),
            "status": status})
        if status.startswith("truncated"):
            continue
        all_laps.append(lap_state)
        all_rejected.append(stops[~stops["is_real_stop"]].drop(columns=["is_real_stop", "matches_stint"])
                            .assign(course=course))

    pd.concat(all_laps, ignore_index=True).to_csv(silver / "lap_state.csv", index=False)
    pd.concat(all_rejected, ignore_index=True).to_csv(silver / "pit_rejected.csv", index=False)
    report = pd.DataFrame(report)
    report.to_csv(silver / f"quality_report_{year}.csv", index=False)
    print(report.to_string(index=False))
    print("\nWritten to", silver)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
