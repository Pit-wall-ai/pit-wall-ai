"""Silver OpenF1: Bronze (JSON) -> lap_state.csv (one row per driver and per lap).

Usage:
    python -m pitwall.processing.silver 2026

Data is read from  <PITWALL_DATA_DIR>/bronze/openf1/<year>/<race>/*.json
and written to     <PITWALL_DATA_DIR>/silver/openf1/<year>/:
    lap_state.csv, pit_rejected.csv, quality_report_<year>.csv
PITWALL_DATA_DIR defaults to "data".
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .schema_lap_state import lap_state_schema, read_lap_state_csv
from .silver_validation import SCHEMAS, ValidationAudit

KEYS = ["session_key", "driver_number", "lap_number"]    # one row = one driver on one lap
DRIVER = ["session_key", "driver_number"]
PIT_MAX_SEC = 60                                          # a longer stop = red flag
WEATHER = ["rainfall", "track_temperature", "air_temperature", "humidity", "pressure", "wind_speed",
           "wind_direction"]
COLUMNS = list(lap_state_schema.columns)
TYRE_COLUMNS = ["stint_number", "compound", "lap_number_stint", "tyre_age_at_start"]

# Known status of the races (any other race = "ok")
STATUS_BY_YEAR = {
    "2023": {
        "7787_australian-grand-prix":   "special_regime: three red flags, stops > 60 s rejected",
        "9149_dutch-grand-prix":        "special_regime: late red flag due to heavy rain, stops > 60 s rejected",
        "9181_mexico-city-grand-prix":  "special_regime: mid-race red flag, stops > 60 s rejected",
        "9205_sao-paulo-grand-prix":    "special_regime: red flag on lap 1, stops > 60 s rejected",
    },
    "2024": {
        "9496_japanese-grand-prix":     "special_regime: red flag on lap 1, stops > 60 s rejected",
        "9523_monaco-grand-prix":       "special_regime: red flag on lap 1, stops > 60 s rejected",
        "9636_sao-paulo-grand-prix":    "special_regime: mid-race red flag due to rain, stops > 60 s rejected",
    },
    "2025": {
        "9963_canadian-grand-prix":     "special_regime: late red flag (to verify against race_control.json), stops > 60 s rejected",
    },
    "2026": {
        "11299_monaco-grand-prix":      "special_regime: red flag late in the race, stops > 60 s rejected",
        "11353_dutch-grand-prix":       "special_regime: red flag, stops > 60 s rejected",
        "11361_italian-grand-prix":     "special_regime: red flag on lap 3, stops > 60 s rejected",
        "11404_mexico-city-grand-prix": "special_regime: red flag, stops > 60 s rejected",
        "11234_australian-grand-prix":  "ok: inconsistent pit.json, 14 stops recovered from laps.json",
    },
}

# Scheduled number of laps of each race (known before the start).
# Source: highest lap in OpenF1 laps.json, checked against F1 DataWeb (f1-data.com) and official results.
SCHEDULED_LAPS = {
    # --- 2023 Season ---
    "7953_bahrain-grand-prix": 57,
    "7779_saudi-arabian-grand-prix": 50,
    "7787_australian-grand-prix": 58,
    "9070_azerbaijan-grand-prix": 51,
    "9078_miami-grand-prix": 57,
    "9094_monaco-grand-prix": 78,
    "9102_spanish-grand-prix": 66,
    "9110_canadian-grand-prix": 70,
    "9118_austrian-grand-prix": 71,
    "9126_british-grand-prix": 52,
    "9133_hungarian-grand-prix": 70,
    "9141_belgian-grand-prix": 44,
    "9149_dutch-grand-prix": 72,
    "9157_italian-grand-prix": 53,
    "9165_singapore-grand-prix": 62,
    "9173_japanese-grand-prix": 53,
    "9221_qatar-grand-prix": 57,
    "9213_united-states-grand-prix": 56,
    "9181_mexico-city-grand-prix": 71,
    "9205_sao-paulo-grand-prix": 71,
    "9189_las-vegas-grand-prix": 50,
    "9197_abu-dhabi-grand-prix": 58,
    # --- 2024 Season ---
    "9472_bahrain-grand-prix": 57,
    "9480_saudi-arabian-grand-prix": 50,
    "9488_australian-grand-prix": 58,
    "9496_japanese-grand-prix": 53,
    "9673_chinese-grand-prix": 56,
    "9507_miami-grand-prix": 57,
    "9515_emilia-romagna-grand-prix": 63,
    "9523_monaco-grand-prix": 78,
    "9531_canadian-grand-prix": 70,
    "9539_spanish-grand-prix": 66,
    "9550_austrian-grand-prix": 71,
    "9558_british-grand-prix": 52,
    "9566_hungarian-grand-prix": 70,
    "9574_belgian-grand-prix": 44,
    "9582_dutch-grand-prix": 72,
    "9590_italian-grand-prix": 53,
    "9598_azerbaijan-grand-prix": 51,
    "9606_singapore-grand-prix": 62,
    "9617_united-states-grand-prix": 56,
    "9625_mexico-city-grand-prix": 71,
    "9636_sao-paulo-grand-prix": 71,
    "9644_las-vegas-grand-prix": 50,
    "9655_qatar-grand-prix": 57,
    "9662_abu-dhabi-grand-prix": 58,
    # --- 2025 Season ---
    "9693_australian-grand-prix": 58,
    "9998_chinese-grand-prix": 56,
    "10006_japanese-grand-prix": 53,
    "10014_bahrain-grand-prix": 57,
    "10022_saudi-arabian-grand-prix": 50,
    "10033_miami-grand-prix": 57,
    "9987_emilia-romagna-grand-prix": 63,
    "9979_monaco-grand-prix": 78,
    "9971_spanish-grand-prix": 66,
    "9963_canadian-grand-prix": 70,
    "9955_austrian-grand-prix": 71,
    "9947_british-grand-prix": 52,
    "9939_belgian-grand-prix": 44,
    "9928_hungarian-grand-prix": 70,
    "9920_dutch-grand-prix": 72,
    "9912_italian-grand-prix": 53,
    "9904_azerbaijan-grand-prix": 51,
    "9896_singapore-grand-prix": 62,
    "9888_united-states-grand-prix": 56,
    "9877_mexico-city-grand-prix": 71,
    "9869_sao-paulo-grand-prix": 71,
    "9858_las-vegas-grand-prix": 50,
    "9850_qatar-grand-prix": 57,
    "9839_abu-dhabi-grand-prix": 58,
    # --- 2026 Season ---
    "11234_australian-grand-prix": 58,
    "11245_chinese-grand-prix": 56,
    "11253_japanese-grand-prix": 53,
    "11280_miami-grand-prix": 57,
    "11291_canadian-grand-prix": 70,
    "11299_monaco-grand-prix": 78,
    "11307_barcelona-grand-prix": 66,
    "11315_austrian-grand-prix": 71,
    "11326_british-grand-prix": 52,
    "11334_belgian-grand-prix": 44,
    "11342_hungarian-grand-prix": 70,
    "11353_dutch-grand-prix": 72,
    "11361_italian-grand-prix": 53,
    "11369_spanish-grand-prix": 57,
    "11377_azerbaijan-grand-prix": 51,
    "11388_singapore-grand-prix": 62,
    "11396_united-states-grand-prix": 56,
    "11404_mexico-city-grand-prix": 71,
    "11412_sao-paulo-grand-prix": 71,
    "11420_las-vegas-grand-prix": 50,
    "11428_qatar-grand-prix": 57,
    "11731_bahrain-grand-prix": 55,
}

def scheduled_total_laps(course, observed_max):
    """Scheduled number of laps of the race. If the race is unknown, use the highest lap seen."""
    if course in SCHEDULED_LAPS:
        return SCHEDULED_LAPS[course]
    print(f"   WARNING: no scheduled laps for {course}, using the highest lap number ({observed_max})")
    return observed_max


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def to_datetime(column):
    return pd.to_datetime(column, utc=True, format="ISO8601").astype("datetime64[ns, UTC]")


# ---------------------------------------------------------------------------
# 1. Laps
# ---------------------------------------------------------------------------
def prepare_laps(laps, year):
    """One row per finished lap, with date_end (start + duration, otherwise start of the next lap)."""
    laps = laps.drop_duplicates(KEYS)
    out = laps[KEYS + ["date_start", "lap_duration", "is_pit_out_lap"]].copy()
    out["is_pit_out_lap"] = out["is_pit_out_lap"].astype("boolean")
    out["date_start"] = to_datetime(out["date_start"])
    out = out.rename(columns={"lap_duration": "lap_duration_sec"}).astype({k: "int64" for k in KEYS})
    out = out.sort_values(KEYS)
    end = out["date_start"] + pd.to_timedelta(out["lap_duration_sec"], unit="s")
    following = out.groupby(DRIVER)[["date_start", "lap_number"]].shift(-1)
    consecutive_start = following["date_start"].where(following["lap_number"] == out["lap_number"] + 1)
    out["date_end"] = end.fillna(consecutive_start)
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
    # Historical filtering needs an ending lap. Replay works from the original
    # stint starts and the observed out-laps instead.
    stints = stints.dropna(subset=["lap_end"])
    stints = stints[stints["lap_start"] <= stints["lap_end"]]
    stints = stints.sort_values(DRIVER + ["lap_start"]).copy()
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
    duration = stops.get("pit_duration", pd.Series(index=stops.index, dtype="float64"))
    if "lane_duration" in stops:
        duration = duration.fillna(stops["lane_duration"])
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
    rainfall = pd.to_numeric(laps["rainfall"], errors="coerce").astype("Float64")
    laps["rainfall"] = rainfall.gt(0)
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
    return laps


def directly_timed(laps):
    return laps["date_start"].notna() & laps["lap_duration_sec"].gt(0)


def add_tyre_state(laps, stints):
    """Use the opening set and subsequent changes observed on out-laps."""
    ordered = laps.sort_values([*DRIVER, "date_end", "lap_number"])
    stints_by_driver = {
        driver: rows.set_index("lap_start")[["compound", "tyre_age_at_start"]].to_dict("index")
        for driver, rows in stints.groupby(DRIVER)
    }
    states = []
    for driver, driver_laps in ordered.groupby(DRIVER, sort=False):
        starts = stints_by_driver.get(driver, {})
        fitted = starts.get(1)
        fitted_lap = 1
        stint_number = int(fitted is not None)
        consumed = set()
        for lap in driver_laps.itertuples():
            number = lap.lap_number
            if number > 1 and pd.notna(lap.is_pit_out_lap) and lap.is_pit_out_lap:
                candidates = [start for start in (number - 1, number)
                              if start > 1 and start in starts and start not in consumed]
                fitted = None
                if len(candidates) == 1:
                    start = candidates[0]
                    fitted = starts[start]
                    fitted_lap = number
                    stint_number += 1
                    consumed.add(start)
            if fitted is None:
                states.append((None, None, None, None))
            else:
                tyre_age_at_start = fitted["tyre_age_at_start"]
                lap_number_stint = number - fitted_lap + 1
                if lap_number_stint == 0: # Happens once for Japan Grand Prix 2024 - breaks validation
                    states.append((None, None, None, None))
                else:
                    states.append((stint_number, fitted["compound"], lap_number_stint, tyre_age_at_start))
    tyres = pd.DataFrame(states, index=ordered.index, columns=TYRE_COLUMNS)
    return laps.join(tyres)


# ---------------------------------------------------------------------------
# One race, then one year
# ---------------------------------------------------------------------------
class NoValidLaps(ValueError):
    """The race has no valid completed laps after row validation."""


def process_race(folder, year, *, audit=None):
    """Build the shared Silver lap state and stop audit for one session."""
    folder = Path(folder)
    audit = audit if audit is not None else ValidationAudit()
    prefix = folder.name.split("_", 1)[0]
    expected_session = int(prefix) if prefix.isdigit() else None
    laps = prepare_laps(audit.read(folder, "laps.json", expected_session), year)
    if laps["session_key"].nunique() > 1:
        raise ValueError("Expected completed laps from exactly one session")
    session = expected_session if laps.empty else int(laps["session_key"].iloc[0])
    inputs = {name: audit.read(folder, name, session) for name in SCHEMAS if name != "laps.json"}
    if laps.empty:
        raise NoValidLaps("No valid completed laps")
    laps["total_laps"] = scheduled_total_laps(folder.name, laps["lap_number"].max())
    raw_stints = inputs["stints.json"]
    laps = add_tyre_state(laps, raw_stints)
    stints = find_stints(raw_stints)
    pit = inputs["pit.json"]
    stops = find_pit_stops(pit, stints)
    stops = recover_missing_pit_stops(stops, stints, laps)
    stops["is_real_stop"] = stops["reject_reason"] == ""
    laps = add_pit_stops(laps, stops)

    laps = add_track_status(laps, inputs["race_control.json"])
    laps = add_weather(laps, inputs["weather.json"])
    laps = add_radio(laps, inputs["team_radio.json"])
    laps = add_ranking(laps)

    laps["tyre_age_at_start"] = laps["tyre_age_at_start"].astype("Int64")
    laps["stint_number"] = laps["stint_number"].astype("Int64")
    laps["lap_number_stint"] = laps["lap_number_stint"].astype("Int64")
    return laps[COLUMNS].sort_values(KEYS).reset_index(drop=True), stops


def main(year, *, root=None, strict=False, audit=None):
    root = Path(root if root is not None else os.environ.get("PITWALL_DATA_DIR", "data"))
    year = str(year)
    bronze = root / "bronze" / "openf1" / year
    silver = root / "silver" / "openf1" / year
    silver.mkdir(parents=True, exist_ok=True)
    audit = audit if audit is not None else ValidationAudit()
    statuses = STATUS_BY_YEAR.get(year, {})
    try:
        races = sorted(p for p in bronze.iterdir() if p.is_dir())
    except OSError as error:
        audit.write(silver, year, "failed", error=str(error))
        raise
    print(len(races), "races in", bronze)

    report, all_laps, all_rejected = [], [], []
    failed = []
    seen_sessions = set()
    for folder in races:
        course = folder.name
        status = statuses.get(course, "ok")
        try:
            lap_state, stops = process_race(folder, year, audit=audit)
            session = lap_state["session_key"].iloc[0]
            if session in seen_sessions:
                raise ValueError(f"Duplicate race session {session}")
            seen_sessions.add(session)
        except NoValidLaps as error:
            report.append({"course": course, "status": f"skipped: {error}"})
            continue
        except Exception as error:
            audit.failures.append({"course": course, "error": str(error)})
            print("ERROR", course, error)
            report.append({"course": course, "status": f"error: {error}"})
            failed.append(course)
            continue
        n_drivers = lap_state["driver_number"].nunique()
        n_stops = int(lap_state["is_pit_lap"].sum())
        report.append({
            "course": course, "drivers": n_drivers, "laps": len(lap_state), "raw_stops": len(stops),
            "replay_laps": int(directly_timed(lap_state).sum()),
            "replay_laps_with_tyre_state": int(lap_state[["compound", "lap_number_stint"]].notna().all(axis=1).sum()),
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

    report = pd.DataFrame(report) if report else pd.DataFrame(columns=["course", "status"])
    report_path = silver / f"quality_report_{year}.csv"
    report.to_csv(report_path, index=False)
    error = None
    if strict and failed:
        error = f"Silver processing failed for: {', '.join(failed)}"
    elif not all_laps:
        error = f"No usable race sessions in {bronze}"
    if error:
        audit.write(silver, year, "failed", error=error)
        raise ValueError(error)
    lap_path = silver / "lap_state.csv"
    rejected_path = silver / "pit_rejected.csv"
    with TemporaryDirectory(dir=silver, prefix=".lap-state-") as staging:
        staged_laps = Path(staging) / lap_path.name
        pd.concat(all_laps, ignore_index=True).to_csv(staged_laps, index=False)
        try:
            read_lap_state_csv(staged_laps)
        except Exception as validation_error:
            audit.write(silver, year, "failed", error=str(validation_error))
            raise
        staged_laps.replace(lap_path)
    pd.concat(all_rejected, ignore_index=True).to_csv(rejected_path, index=False)
    audit.write(silver, year, "processed")
    print(report.to_string(index=False))
    print("\nWritten to", silver)
    return [lap_path, rejected_path, report_path]


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
