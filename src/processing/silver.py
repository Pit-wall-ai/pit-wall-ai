"""Silver OpenF1: Bronze (JSON) -> lap_state.csv (one row per driver and per lap).

Usage:
    python silver.py 2026

Data is read from  <PITWALL_DATA_DIR>/bronze/openf1/<year>/<race>/*.json
and written to     <PITWALL_DATA_DIR>/silver/openf1/<year>/:
    lap_state.csv, replay_lap_state.csv, pit_rejected.csv, quality_report_<year>.csv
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
REPLAY_LAP_COLUMNS = ["season", *KEYS, "date_start", "date_end", "lap_duration_sec", "is_pit_out_lap"]
REPLAY_COLUMNS = ["course", *REPLAY_LAP_COLUMNS, "compound", "tyre_age_laps", "tyre_age_at_start",
                  "tyre_state_available_at", "position_at_lap_end", "position_observed_at",
                  "gap_to_ahead_sec", "gap_to_leader_sec", "interval_observed_at",
                  "interval_raw", "gap_to_leader_raw"]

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
    # TODO : change definition with static dict to ensure usability with replayer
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
# 7. Position and gaps (in seconds)
# ---------------------------------------------------------------------------
def add_ranking(laps):
    """Order of arrival and elapsed seconds between crossings on the same lap."""
    laps = laps.sort_values(["lap_number", "date_end"])
    per_lap = laps.groupby("lap_number")["date_end"]
    laps["position"] = per_lap.rank(method="first").astype("Int64")
    laps["gap_to_leader"] = (laps["date_end"] - per_lap.transform("min")).dt.total_seconds()
    laps["gap_to_ahead"] = per_lap.diff().dt.total_seconds()
    laps["gap_to_behind"] = (per_lap.shift(-1) - laps["date_end"]).dt.total_seconds()
    return laps


def replay_tyre_updates(laps, stints):
    """Emit fitted-tyre changes using only a stint start and observed out-laps.

    OpenF1's historical stints have no publication timestamps. Treat the
    opening set as known by the first timed lap and a new set as available at
    the end of its matching out-lap. Until that event, keep the last
    observed set. An out-lap without a unique match clears the state.
    """
    stints = stints.reindex(columns=[*DRIVER, "lap_start", "compound", "tyre_age_at_start"])
    updates = []
    for _, driver_laps in laps.groupby(DRIVER):
        first = driver_laps.iloc[0]
        driver_stints = stints[
            (stints["session_key"] == first["session_key"])
            & (stints["driver_number"] == first["driver_number"])
        ]
        starts = {number: group.to_dict("records") for number, group in driver_stints.groupby("lap_start")}
        opening = starts.get(1, [])
        fitted = (opening[0], 1, first["date_end"]) if len(opening) == 1 else None
        consumed = set()
        for lap in driver_laps.itertuples(index=False):
            number = lap.lap_number
            if number > 1 and lap.is_pit_out_lap:
                candidates = [
                    entry for start in (number - 1, number)
                    if start > 1 and start not in consumed
                    for entry in starts.get(start, [])
                ]
                fitted = None
                if len(candidates) == 1:
                    entry = candidates[0]
                    fitted = entry, number, lap.date_end
                    consumed.add(entry["lap_start"])
            snapshot = {"compound": None, "tyre_age_laps": None, "tyre_age_at_start": None,
                        "tyre_state_available_at": pd.NaT}
            if fitted is not None:
                entry, fitted_lap, available_at = fitted
                initial_age = entry.get("tyre_age_at_start")
                snapshot = {
                    "compound": entry["compound"],
                    "tyre_age_laps": initial_age + number - fitted_lap + 1 if pd.notna(initial_age) else None,
                    "tyre_age_at_start": initial_age,
                    "tyre_state_available_at": available_at,
                }
            updates.append(snapshot)
    return updates


def join_replay_feed(laps, feed, columns, observed_at, tolerance=None):
    """Get the latest record for this driver at or before the prediction time."""
    if feed.empty:
        return laps.assign(**dict.fromkeys(columns), **{observed_at: pd.NaT})
    feed = feed.reindex(columns=[*DRIVER, "date", *columns]).copy()
    feed[observed_at] = to_datetime(feed.pop("date"))
    feed = feed.dropna(subset=[observed_at]).sort_values(observed_at, kind="stable")
    return pd.merge_asof(
        laps, feed, left_on="date_end", right_on=observed_at, by=DRIVER,
        direction="backward", tolerance=tolerance,
    )


def make_replay_state(laps, stints, positions, intervals):
    """Build prediction snapshots without historical stop or classification columns."""
    # The historical next-lap fallback cannot establish when a row was observable.
    timed = laps.loc[laps["date_start"].notna() & laps["lap_duration_sec"].gt(0), REPLAY_LAP_COLUMNS]
    # Group iteration order matches the tyre snapshots with their lap rows.
    ordered = timed.sort_values([*DRIVER, "date_end", "lap_number"]).reset_index(drop=True)
    tyres = pd.DataFrame(
        replay_tyre_updates(ordered, stints), index=ordered.index,
        columns=["compound", "tyre_age_laps", "tyre_age_at_start", "tyre_state_available_at"],
    )
    replay = pd.concat([ordered, tyres], axis=1).sort_values("date_end", kind="stable")
    replay = join_replay_feed(replay, positions.rename(columns={"position": "position_at_lap_end"}),
                              ["position_at_lap_end"], "position_observed_at")
    replay = join_replay_feed(replay, intervals, ["interval", "gap_to_leader"],
                              "interval_observed_at", tolerance=pd.Timedelta(seconds=60))
    # Keep the raw values as well, including OpenF1's lap-down strings.
    replay["gap_to_ahead_sec"] = pd.to_numeric(replay["interval"], errors="coerce")
    replay["gap_to_leader_sec"] = pd.to_numeric(replay["gap_to_leader"], errors="coerce")
    return replay.rename(columns={"interval": "interval_raw", "gap_to_leader": "gap_to_leader_raw"})


# ---------------------------------------------------------------------------
# One race, then one year
# ---------------------------------------------------------------------------
def process_race_outputs(folder, year):
    """Build both Silver views and the stop audit for one session."""
    folder = Path(folder)
    laps = prepare_laps(read_bronze(folder, "laps.json"), year)
    if laps.empty or laps["session_key"].nunique() != 1:
        raise ValueError("Expected completed laps from exactly one session")
    expected_session = folder.name.split("_", 1)[0]
    if expected_session.isdigit() and int(expected_session) != laps["session_key"].iloc[0]:
        raise ValueError(f"Bronze folder {folder.name} contains a different session")
    raw_stints = read_bronze(folder, "stints.json")
    replay = make_replay_state(
        laps, raw_stints, read_bronze(folder, "position.json"), read_bronze(folder, "intervals.json")
    )

    stints = find_stints(raw_stints)
    laps = add_stints(laps, stints)

    if not (folder / "pit.json").is_file():
        raise ValueError("Missing pit.json")
    pit = read_bronze(folder, "pit.json")
    if pit.empty:
        pit = pd.DataFrame({key: pd.Series(dtype="int64") for key in KEYS})
        pit["pit_duration"] = pd.Series(dtype="float64")
    stops = find_pit_stops(pit, stints)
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
    replay["course"] = folder.name
    return laps[COLUMNS].sort_values(KEYS).reset_index(drop=True), stops, replay[REPLAY_COLUMNS]


def process_race(folder, year):
    """Return the historical lap state and stops for an existing caller."""
    laps, stops, _ = process_race_outputs(folder, year)
    return laps, stops


def main(year, *, root=None, strict=False):
    root = Path(root if root is not None else os.environ.get("PITWALL_DATA_DIR", "data"))
    year = str(year)
    bronze = root / "bronze" / "openf1" / year
    silver = root / "silver" / "openf1" / year
    silver.mkdir(parents=True, exist_ok=True)
    statuses = STATUS_BY_YEAR.get(year, {})
    races = sorted(p for p in bronze.iterdir() if p.is_dir())
    print(len(races), "races in", bronze)

    report, all_laps, all_rejected, all_replay = [], [], [], []
    failed = []
    seen_sessions = set()
    for folder in races:
        course = folder.name
        status = statuses.get(course, "ok")
        try:
            lap_state, stops, replay = process_race_outputs(folder, year)
            session = lap_state["session_key"].iloc[0]
            if session in seen_sessions:
                raise ValueError(f"Duplicate race session {session}")
            seen_sessions.add(session)
        except Exception as error:
            print("ERROR", course, error)
            report.append({"course": course, "status": f"error: {error}"})
            failed.append(course)
            continue
        n_drivers = lap_state["driver_number"].nunique()
        n_stops = int(lap_state["is_pit_lap"].sum())
        report.append({
            "course": course, "drivers": n_drivers, "laps": len(lap_state), "raw_stops": len(stops),
            "replay_laps": len(replay), "replay_laps_with_tyre_state": int(replay["compound"].notna().sum()),
            "real_stops": n_stops, "real_stops_per_driver": round(n_stops / n_drivers, 2),
            "neutralised_laps": int(lap_state["track_status"].isin(["SC", "VSC"]).sum()),
            "red_flag_laps": int((lap_state["track_status"] == "RED").sum()),
            "laps_without_weather": int(lap_state["air_temperature"].isna().sum()),
            "status": status})
        if status.startswith("truncated"):
            continue
        all_laps.append(lap_state)
        all_replay.append(replay)
        all_rejected.append(stops[~stops["is_real_stop"]].drop(columns=["is_real_stop", "matches_stint"])
                            .assign(course=course))

    report = pd.DataFrame(report) if report else pd.DataFrame(columns=["course", "status"])
    report_path = silver / f"quality_report_{year}.csv"
    report.to_csv(report_path, index=False)
    if strict and failed:
        raise ValueError(f"Silver processing failed for: {', '.join(failed)}")
    if not all_laps:
        raise ValueError(f"No usable race sessions in {bronze}")
    paths = [silver / "lap_state.csv", silver / "replay_lap_state.csv", silver / "pit_rejected.csv"]
    pd.concat(all_laps, ignore_index=True).to_csv(paths[0], index=False)
    pd.concat(all_replay, ignore_index=True).sort_values(["date_end", *KEYS]).to_csv(paths[1], index=False)
    pd.concat(all_rejected, ignore_index=True).to_csv(paths[2], index=False)
    print(report.to_string(index=False))
    print("\nWritten to", silver)
    return [*paths, report_path]


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
