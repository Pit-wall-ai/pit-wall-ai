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


def test_ranking_positions_and_gaps_in_seconds():
    start = pd.Timestamp("2026-01-01T10:00:00Z")
    laps = pd.DataFrame({
        "driver_number": [1, 2], "lap_number": [10, 10], "lap_duration_sec": [90.0, 90.0],
        "date_end": [start + pd.Timedelta(seconds=900), start + pd.Timedelta(seconds=904.601)]})
    result = silver.add_ranking(laps).set_index("driver_number")
    assert result.loc[1, "position"] == 1 and result.loc[2, "position"] == 2
    assert result.loc[1, "gap_to_leader"] == 0
    assert result.loc[2, "gap_to_leader"] == 4.601
    assert result.loc[2, "gap_to_ahead"] == 4.601
    assert result.loc[1, "gap_to_behind"] == 4.601
    assert pd.isna(result.loc[1, "gap_to_ahead"])
    assert pd.isna(result.loc[2, "gap_to_behind"])


def test_replay_state_is_stable_when_future_data_is_removed():
    start = pd.Timestamp("2026-03-08T10:00:00Z")
    laps = pd.DataFrame({
        "session_key": [1] * 5, "driver_number": [44] * 5, "lap_number": [1, 2, 3, 4, 5],
        "date_start": pd.date_range(start, periods=5, freq="min"),
        "lap_duration": [60, 60, 60, 60, None],
        "is_pit_out_lap": [False, False, True, False, False],
    })
    stints = pd.DataFrame({
        "session_key": [1, 1], "driver_number": [44, 44], "lap_start": [1, 2],
        "lap_end": [1, 50], "compound": ["MEDIUM", "HARD"], "tyre_age_at_start": [2, 0],
    })
    positions = pd.DataFrame({
        "session_key": [1, 1, 2], "driver_number": [44, 44, 44],
        "date": [start, start + pd.Timedelta(seconds=121), start + pd.Timedelta(seconds=120)],
        "position": [3, 2, 1],
    })
    intervals = pd.DataFrame({
        "session_key": [1, 1], "driver_number": [44, 44],
        "date": [start + pd.Timedelta(seconds=119), start + pd.Timedelta(seconds=179)],
        "interval": [1.5, "+1 LAP"], "gap_to_leader": [3.2, "+1 LAP"],
    })
    full = silver.make_replay_state(silver.prepare_laps(laps, "2026"), stints, positions, intervals)
    early = silver.make_replay_state(
        silver.prepare_laps(laps.iloc[:2], "2026"), stints.iloc[:1].assign(lap_end=2),
        positions.iloc[:1], intervals.iloc[:1],
    )
    assert list(full["compound"]) == ["MEDIUM", "MEDIUM", "HARD", "HARD"]
    assert list(full["tyre_age_laps"]) == [3, 4, 1, 2]
    assert list(full["position_at_lap_end"]) == [3, 3, 2, 2]
    assert full.iloc[1]["gap_to_ahead_sec"] == 1.5
    assert full.iloc[2]["interval_raw"] == "+1 LAP"
    assert pd.isna(full.iloc[2]["gap_to_ahead_sec"])
    assert pd.isna(full.iloc[3]["interval_raw"])  # last interval is 61 seconds old
    assert "total_laps" not in full
    pd.testing.assert_frame_equal(
        full.iloc[:2][silver.REPLAY_COLUMNS[1:]], early[silver.REPLAY_COLUMNS[1:]], check_dtype=False,
    )
