import json

import numpy as np
import pandas as pd

from pitwall.processing.rival_stops import COLUMN, build, lap_end_times

START = pd.Timestamp("2026-03-08T05:00:00Z")
# three cars, 6 laps of 90 s; car 1 leads, car 3 crosses 2 s later, car 2 5 s later
OFFSETS = {1: 0.0, 3: 2.0, 2: 5.0}
STOPS = {1: 3, 2: 5}   # car 1 stops on lap 3, car 2 on lap 5


def laps_json():
    return [{"driver_number": car, "lap_number": lap, "lap_duration": 90.0,
             "date_start": (START + pd.Timedelta(seconds=offset + 90 * (lap - 1))).isoformat()}
            for car, offset in OFFSETS.items() for lap in range(1, 7)]


def gold(session=9999):
    rows = [{"session_key": session, "driver_number": car, "lap_number": lap,
             "stop_k1": float(STOPS.get(car) == lap + 1)}
            for car in OFFSETS for lap in range(1, 7)]
    return pd.DataFrame(rows)


def write_race(root, session=9999):
    folder = root / "2026" / f"{session}_test-grand-prix"
    folder.mkdir(parents=True)
    (folder / "laps.json").write_text(json.dumps(laps_json()))


def test_lap_end_is_the_next_lap_start_else_start_plus_duration():
    ends = lap_end_times(pd.DataFrame(laps_json())).set_index(["driver_number", "lap_number"])["t_end"]
    zero = (START - pd.Timestamp(0, tz="UTC")).total_seconds()
    assert ends[(3, 1)] - zero == 92.0            # start of lap 2
    assert ends[(3, 6)] - zero == 2.0 + 6 * 90    # last lap: start + duration


def test_counts_only_rival_stops_already_over_in_the_last_two_laps(tmp_path):
    write_race(tmp_path)
    table = build(gold(), tmp_path).set_index(["driver_number", "lap_number"])[COLUMN]
    # car 3: car 1's stop (end of its lap 3, 270 s) is inside laps 3-4 of car 3; car 2's stop
    # (455 s) ends after car 3 finishes lap 5 (452 s), so it only counts from lap 6
    assert table.loc[3].tolist() == [0, 0, 1, 1, 0, 1]
    # car 1: its own stop is never counted; car 2's stop counts on its lap 6
    assert table.loc[1].tolist() == [0, 0, 0, 0, 0, 1]
    # car 2: sees car 1's stop on laps 3-4, never its own
    assert table.loc[2].tolist() == [0, 0, 1, 1, 0, 0]


def test_race_without_laps_file_stays_empty(tmp_path):
    write_race(tmp_path)
    both = pd.concat([gold(9999), gold(8888)], ignore_index=True)
    table = build(both, tmp_path)
    assert table.loc[table.session_key == 8888, COLUMN].isna().all()
    assert table.loc[table.session_key == 9999, COLUMN].notna().all()
    assert len(table) == len(both)
