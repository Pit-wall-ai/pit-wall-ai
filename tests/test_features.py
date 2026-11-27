import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "processing"))
import features  # noqa: E402


def small_race(pit_laps=(3,), n_laps=6, session=1):
    """One driver, n_laps laps, a stop on each lap of pit_laps."""
    rows = []
    for lap in range(1, n_laps + 1):
        rows.append({
            "season": 2026, "session_key": session, "driver_number": 44, "lap_number": lap,
            "date_start": f"2026-01-01T10:{lap:02d}:00Z", "lap_duration_sec": 90.0 + lap,
            "total_laps": n_laps, "is_pit_out_lap": False, "stint_number": 1, "compound": "MEDIUM",
            "lap_number_stint": lap, "tyre_age_at_start": 0, "pit_stops_so_far": 0, "track_status": "GREEN",
            "rainfall": lap >= 4, "track_temperature": 30.0, "air_temperature": 20.0, "humidity": 50.0,
            "pressure": 1010.0, "wind_speed": 2.0, "wind_direction": 100, "team_radio": False,
            "is_pit_lap": lap in pit_laps, "position": 1, "gap_to_leader": 0.0, "gap_to_ahead": None})
    return pd.DataFrame(rows)


def test_label_looks_at_the_next_laps():
    out = features.build_features(small_race(pit_laps=(3,)))
    # stop on lap 3: lap 2 -> k1 = 1; lap 1 -> k1 = 0 but k2 = 1
    assert out.loc[out.lap_number == 2, "stop_k1"].item() == 1
    assert out.loc[out.lap_number == 1, "stop_k1"].item() == 0
    assert out.loc[out.lap_number == 1, "stop_k2"].item() == 1


def test_label_is_empty_at_the_end_of_the_race():
    out = features.build_features(small_race())
    assert pd.isna(out.loc[out.lap_number == 6, "stop_k1"].item())
    assert pd.isna(out.loc[out.lap_number == 5, "stop_k2"].item())


def test_rain_start_is_detected_once():
    out = features.build_features(small_race())
    assert out.loc[out.started_raining, "lap_number"].tolist() == [4]


def test_features_do_not_use_the_future():
    # If we cut the race at lap 4, the features of lap 4 do not change (replay parity).
    race = small_race(n_laps=6)
    full = features.build_features(race)
    cut = features.build_features(race[race.lap_number <= 4])
    cols = ["lap_delta_to_stint_best", "lap_speed_variation", "started_raining", "total_tyre_age"]
    assert full.loc[full.lap_number == 4, cols].equals(cut.loc[cut.lap_number == 4, cols])


def test_las_vegas_is_held_out():
    out = features.build_features(small_race(session=11420))
    assert set(out["split"]) == {"inference"}


def test_unknown_compound_gives_empty_tyre_age_compound():
    race = small_race()
    race["compound"] = "UNKNOWN"
    out = features.build_features(race)
    assert out["tyre_age_compound"].isna().all()


def test_tyre_age_compound_uses_only_earlier_races():
    early = small_race(pit_laps=(4,), session=1)                                  # stop at tyre age 4
    late = small_race(pit_laps=(), session=2)
    late["date_start"] = late["date_start"].str.replace("2026-01-01", "2026-02-01")
    out = features.build_features(pd.concat([early, late], ignore_index=True))
    first = out[out.session_key == 1]
    second = out[(out.session_key == 2) & (out.lap_number == 2)]
    assert first["tyre_age_compound"].isna().all()           # no earlier race: empty
    assert second["tyre_age_compound"].item() == 2 / 4        # age 2 / average stop age 4


def test_pace_features_are_empty_for_the_first_5_laps_of_a_stint():
    out = features.build_features(small_race(n_laps=8))
    early = out[out.lap_number <= 5]
    assert early["lap_speed_variation"].isna().all() and early["lap_delta_to_stint_best"].isna().all()
    assert out.loc[out.lap_number == 6, "lap_speed_variation"].notna().item()


def test_delta_to_ahead_compares_with_the_car_in_front():
    one = small_race(n_laps=2)
    two = small_race(n_laps=2)
    two["driver_number"] = 1
    two["position"] = 2
    two["lap_duration_sec"] = two["lap_duration_sec"] + 1.5      # 1.5 s slower
    out = features.build_features(pd.concat([one, two], ignore_index=True))
    assert out[out.driver_number == 1]["lap_delta_to_ahead"].round(1).tolist() == [1.5, 1.5]
    assert out[out.driver_number == 44]["lap_delta_to_ahead"].isna().all()    # P1


def race_with_missing_lap(pit_lap=32, missing=None, n_laps=40):
    race = small_race(pit_laps=(pit_lap,), n_laps=n_laps)
    if missing:
        race = race[race.lap_number != missing]
    return features.build_features(race).set_index("lap_number")


def test_labels_stop_on_lap_32():
    out = race_with_missing_lap()
    assert out.loc[29, ["stop_k1", "stop_k2", "stop_k3"]].tolist() == [0, 0, 1]
    assert out.loc[30, ["stop_k1", "stop_k2", "stop_k3"]].tolist() == [0, 1, 1]
    assert out.loc[31, ["stop_k1", "stop_k2", "stop_k3"]].tolist() == [1, 1, 1]


def test_labels_when_lap_31_is_missing():
    out = race_with_missing_lap(missing=31)
    assert pd.isna(out.loc[30, "stop_k1"])        # lap 31 does not exist: we cannot know
    assert out.loc[30, "stop_k2"] == 1            # but the stop on lap 32 is confirmed


def test_stop_lap_without_tyre_info_still_labels_previous_laps():
    race = small_race(pit_laps=(32,), n_laps=40)
    race.loc[race.lap_number == 32, ["compound", "stint_number", "lap_number_stint", "tyre_age_at_start"]] = None
    out = features.build_features(race).set_index("lap_number")
    assert out.loc[31, "stop_k1"] == 1


def test_one_row_per_session_driver_lap():
    out = features.build_features(small_race())
    assert not out.duplicated(["session_key", "driver_number", "lap_number"]).any()


def test_tyre_age_is_counted_once():
    race = small_race(n_laps=8)
    race["tyre_age_at_start"] = 4                 # tyre already ran 4 laps before being fitted
    out = features.build_features(race).set_index("lap_number")
    assert out.loc[3, "lap_number_stint"] == 3 and out.loc[3, "total_tyre_age"] == 7   # 4 before + 3 in this stint


def test_lap_number_stint_is_carried_from_silver():
    out = features.build_features(small_race())
    assert out["lap_number_stint"].tolist() == [1, 2, 3, 4, 5, 6]


def test_laps_remaining_uses_the_scheduled_total():
    out = features.build_features(small_race(n_laps=6)).set_index("lap_number")
    assert out.loc[2, "laps_remaining"] == 4


def test_labels_are_written_as_0_or_1_not_0_point_0(tmp_path):
    out = features.build_features(small_race(pit_laps=(3,)))
    path = tmp_path / "matrix.csv"
    out.to_csv(path, index=False)
    text = path.read_text()
    assert "0.0" not in " ".join(line.split(",")[-3] for line in text.splitlines()[1:])
    assert str(out["stop_k1"].dtype) == "Int64"
