import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "processing"))
import silver  # noqa: E402


def test_ghost_stint_is_removed():
    # Stint 2 keeps the same compound and lasts 1 lap: it is a ghost stint.
    stints = pd.DataFrame({
        "session_key": [1, 1, 1], "driver_number": [44] * 3, "stint_number": [1, 2, 3],
        "lap_start": [1, 20, 21], "lap_end": [19, 20, 50], "compound": ["MEDIUM", "MEDIUM", "HARD"]})
    result = silver.find_stints(stints)
    assert list(result["stint_number"]) == [1, 2]
    assert list(result["stint_start"]) == [1, 21]


def test_too_long_stop_and_lap_1_stop_are_rejected():
    stints = pd.DataFrame({"session_key": [1, 1, 1], "driver_number": [44] * 3, "stint_start": [1, 15, 30],
                           "stint_number": [1, 2, 3], "compound": ["MEDIUM", "HARD", "SOFT"],
                           "tyre_age_at_start": [0, 0, 0]})
    pit = pd.DataFrame({"session_key": [1, 1, 1], "driver_number": [44] * 3, "lap_number": [14, 29, 1],
                        "pit_duration": [22.0, 2100.0, 20.0]})
    stops = silver.find_pit_stops(pit, stints).set_index("lap_number")
    assert stops.loc[14, "reject_reason"] == ""
    assert "too long" in stops.loc[29, "reject_reason"]
    assert stops.loc[1, "reject_reason"] == "stop on lap 1"


def test_missing_stop_is_recovered_from_pit_out_lap():
    # A stint starts on lap 11, pit.json has no stop for it, laps.json shows a pit out lap on lap 12.
    stints = pd.DataFrame({"session_key": [1, 1], "driver_number": [1, 1], "stint_start": [1, 11],
                           "stint_number": [1, 2], "compound": ["MEDIUM", "HARD"], "tyre_age_at_start": [0, 0]})
    stops = pd.DataFrame({"session_key": [1], "driver_number": [1], "lap_number": [46],
                          "matches_stint": [False], "reject_reason": ["not a real stint change"]})
    laps = pd.DataFrame({"session_key": [1, 1], "driver_number": [1, 1], "lap_number": [11, 12],
                         "is_pit_out_lap": [False, True]})
    result = silver.recover_missing_pit_stops(stops, stints, laps)
    recovered = result[result["lap_number"] == 11].iloc[0]
    assert recovered["reject_reason"] == ""


def test_red_flag_announced_by_message():
    laps = pd.DataFrame({
        "date_start": pd.to_datetime(["2026-01-01T10:00:00Z", "2026-01-01T10:10:00Z"], utc=True),
        "date_end": pd.to_datetime(["2026-01-01T10:05:00Z", "2026-01-01T10:15:00Z"], utc=True)})
    race_control = pd.DataFrame({
        "date": ["2026-01-01T10:01:00+00:00", "2026-01-01T10:06:00+00:00"],
        "category": ["Other", "Flag"], "flag": [None, "GREEN"], "scope": [None, "Track"], "sector": [None, None],
        "message": ["RED FLAG - RACE SUSPENDED", "GREEN LIGHT"]})
    result = silver.add_track_status(laps, race_control)
    assert list(result["track_status"]) == ["RED", "GREEN"]


def test_lapped_driver_has_empty_gap_and_no_duplicate_position():
    start = pd.Timestamp("2026-01-01T10:00:00Z")
    laps = pd.DataFrame({
        "driver_number": [1, 2], "lap_number": [10, 10], "lap_duration_sec": [90.0, 90.0],
        "date_end": [start + pd.Timedelta(seconds=900), start + pd.Timedelta(seconds=1000)]})
    result = silver.add_ranking(laps).set_index("driver_number")
    assert result.loc[1, "position"] == 1 and result.loc[2, "position"] == 2
    assert pd.isna(result.loc[2, "gap_to_leader"])      # 100 s > one leader lap: lapped
    assert result.loc[1, "gap_to_leader"] == 0
