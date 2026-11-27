import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from processing import silver  # noqa: E402
from processing.gold_s3 import publish_season as publish_gold  # noqa: E402
from processing.schema_lap_state import read_lap_state_csv  # noqa: E402
from processing.silver_s3 import publish_season  # noqa: E402


PREFIX = "bronze/openf1/2026/"


class MemoryS3:
    def __init__(self, objects):
        self.objects = objects
        self.uploads = {}

    def get_object(self, *, Bucket, Key):
        if Key in self.uploads:
            return {"Body": io.BytesIO(self.uploads[Key].encode())}
        return {"Body": io.BytesIO(json.dumps(self.objects[Key]).encode())}

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        for key in self.objects:
            if key.startswith(Prefix):
                yield {"Contents": [{"Key": key}]}

    def download_file(self, bucket, key, filename):
        data = self.uploads[key] if key in self.uploads else json.dumps(self.objects[key])
        Path(filename).write_text(data)

    def upload_file(self, filename, bucket, key, *, ExtraArgs):
        content_type = "application/json" if key.endswith(".json") else "text/csv"
        assert ExtraArgs == {"ContentType": content_type}
        self.uploads[key] = Path(filename).read_text()

    def put_object(self, *, Bucket, Key, Body, ContentType):
        assert ContentType == "application/json"
        manifest = json.loads(Body)
        assert all(key in self.uploads for key in manifest["files"].values())
        self.uploads[Key] = Body.decode()


def race_objects(session, city, num_laps: int = 1):
    folder = f"{PREFIX}{session}_{city}/"
    driver = {"session_key": session, "driver_number": 44}
    laps = [
        {
            **driver,
            "lap_number": lap,
            "date_start": f"2026-03-08T10:{lap - 1:02d}:00Z",
            "lap_duration": 60,
            "is_pit_out_lap": False,
        }
        for lap in range(1, num_laps + 1)
    ]
    return {
        folder + "laps.json": laps,
        folder + "stints.json": [{
            **driver,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": num_laps,
            "compound": "MEDIUM",
            "tyre_age_at_start": 2,
        }],
        folder + "pit.json": [],
    }


def test_gold_publishes_against_latest_or_pinned_silver(monkeypatch):
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia", num_laps=2),
    })
    publish_season(s3, "example", 2026)
    silver_manifest = "silver/openf1/2026/latest.json"
    silver_key = json.loads(s3.uploads[silver_manifest])["files"]["lap_state.csv"]

    gold_manifest = "gold/openf1/2026/latest.json"
    assert publish_gold(s3, "example", 2026) == f"s3://example/{gold_manifest}"
    published = s3.uploads[gold_manifest]
    manifest = json.loads(published)
    assert manifest["silver_lap_state_key"] == silver_key
    gold_key = manifest["files"]["features_matrix.csv"]
    features = pd.read_csv(io.StringIO(s3.uploads[gold_key]))
    assert manifest["row_count"] == len(features) == 2
    assert features["lap_number"].tolist() == [1, 2]

    del s3.uploads[silver_manifest]
    publish_gold(s3, "example", 2026, silver_key=silver_key)
    assert s3.uploads[gold_manifest] == published

    def fail_upload(*args, **kwargs):
        raise RuntimeError("upload interrupted")

    monkeypatch.setattr(s3, "upload_file", fail_upload)
    with pytest.raises(RuntimeError, match="upload interrupted"):
        publish_gold(s3, "example", 2026, silver_key=silver_key)
    assert s3.uploads[gold_manifest] == published


def test_publish_downloads_all_staged_races_and_uploads_one_lap_state():
    s3 = MemoryS3({
        PREFIX + "sessions.json": [
            {"session_key": 1, "session_name": "Race"},
            {"session_key": 2, "session_name": "Race"},
            {"session_key": 3, "session_name": "Sprint"},
            {"session_key": 4, "session_name": "Race"},
        ],
        **race_objects(1, "australia"),
        **race_objects(2, "canada"),
        PREFIX + "3_canada_sprint/laps.json": [],
    })
    locations = publish_season(s3, "example", 2026, required_session=2)
    assert [Path(uri).name for uri in locations] == [
        "lap_state.csv", "pit_rejected.csv", "quality_report_2026.csv",
        "rows.csv", "load_report.json", "latest.json",
    ]
    files = json.loads(s3.uploads["silver/openf1/2026/latest.json"])["files"]
    history = read_lap_state_csv(io.StringIO(s3.uploads[files["lap_state.csv"]]))
    assert list(history["session_key"]) == [1, 2]
    assert "replay_lap_state.csv" not in files
    assert history["lap_number_stint"].tolist() == [1, 1]


def test_failed_race_never_uploads_an_incomplete_season():
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia"),
        PREFIX + "1_australia/laps.json": [],
    })
    with pytest.raises(ValueError, match="No usable race sessions"):
        publish_season(s3, "example", 2026, required_session=1)
    assert all("/loads/" in key for key in s3.uploads)
    report = next(json.loads(data) for key, data in s3.uploads.items() if key.endswith("load_report.json"))
    assert report["status"] == "failed"


def test_upload_failure_preserves_previous_manifest(monkeypatch):
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia"),
    })
    manifest = "silver/openf1/2026/latest.json"
    s3.uploads[manifest] = "previous snapshot"
    upload = s3.upload_file

    def fail_on_pit_audit(filename, bucket, key, *, ExtraArgs):
        if key.endswith("/pit_rejected.csv"):
            raise RuntimeError("upload interrupted")
        upload(filename, bucket, key, ExtraArgs=ExtraArgs)

    monkeypatch.setattr(s3, "upload_file", fail_on_pit_audit)
    with pytest.raises(RuntimeError, match="upload interrupted"):
        publish_season(s3, "example", 2026)
    assert s3.uploads[manifest] == "previous snapshot"
    report = next(json.loads(data) for key, data in s3.uploads.items() if key.endswith("load_report.json"))
    assert report["status"] == "failed"
    assert report["error"] == "upload interrupted"


def test_contract_failure_preserves_previous_manifest(monkeypatch):
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia"),
    })
    manifest = "silver/openf1/2026/latest.json"
    s3.uploads[manifest] = "previous snapshot"
    add_ranking = silver.add_ranking
    monkeypatch.setattr(silver, "add_ranking", lambda laps: add_ranking(laps).assign(gap_to_leader=-1.0))

    with pytest.raises(SchemaErrors, match="gap_to_leader"):
        publish_season(s3, "example", 2026)

    assert s3.uploads[manifest] == "previous snapshot"
    assert not any("/runs/" in key for key in s3.uploads)
    report = next(json.loads(data) for key, data in s3.uploads.items() if key.endswith("load_report.json"))
    assert report["status"] == "failed"


def test_bad_rows_go_to_rejected_and_valid_rows_are_published():
    first = race_objects(1, "australia")
    laps_key = PREFIX + "1_australia/laps.json"
    initial = first[laps_key][0]
    first[laps_key].extend([
        dict(initial),
        {**initial, "driver_number": 0, "lap_number": 2, "lap_duration": -20},
        {**initial, "lap_number": 3, "date_start": "2026-03-08T10:02:00Z"},
        {**initial, "lap_number": 4, "date_start": None, "lap_duration": None},
        {**initial, "lap_number": None},
    ])
    second = race_objects(2, "canada")
    second[PREFIX + "2_canada/laps.json"] = [{"session_key": 2, "lap_number": 1}]
    s3 = MemoryS3({
        PREFIX + "sessions.json": [
            {"session_key": 1, "session_name": "Race"}, {"session_key": 2, "session_name": "Race"},
        ],
        **first, **second,
    })
    manifest = "silver/openf1/2026/latest.json"
    publish_season(s3, "example", 2026)
    files = json.loads(s3.uploads[manifest])["files"]
    history = pd.read_csv(io.StringIO(s3.uploads[files["lap_state.csv"]]))
    rejected = pd.read_csv(io.StringIO(s3.uploads[files["rejected/rows.csv"]]))
    report = json.loads(s3.uploads[files["load_report.json"]])
    assert list(history["lap_number"]) == [1, 3]
    assert rejected["reason_code"].tolist() == ["duplicate", "invalid_value", "missing_timing", "schema", "schema"]
    assert json.loads(rejected.loc[1, "raw_json"])["lap_duration"] == -20
    assert report["summary"]["rejected_rows"] == 5
    assert report["summary"]["missing_laps"] == 1
    assert report["table_checks"][0]["lap_gaps"][0]["first_missing_lap"] == 2

    publish_season(s3, "example", 2026)
    new_files = json.loads(s3.uploads[manifest])["files"]
    assert new_files["load_report.json"] != files["load_report.json"]
    assert new_files["lap_state.csv"] == files["lap_state.csv"]


def test_consecutive_lap_fallback_and_validation_of_optional_feed():
    objects = race_objects(1, "australia", num_laps=2)
    folder = PREFIX + "1_australia/"
    initial = objects[folder + "laps.json"][0]
    objects[folder + "laps.json"] = [
        {**initial, "lap_duration": -1},
        {**initial, "lap_number": 2, "date_start": "2026-03-08T10:01:00Z", "is_pit_out_lap": "unknown"},
    ]
    objects[folder + "weather.json"] = [
        {"session_key": 1, "date": "2026-03-08T10:00:00Z", "humidity": 54},
        {"session_key": 1, "date": "2026-03-08T10:01:00Z", "humidity": 150,
         "rainfall": "unknown", "track_temperature": 31},
    ]
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **objects,
    })
    publish_season(s3, "example", 2026)
    files = json.loads(s3.uploads["silver/openf1/2026/latest.json"])["files"]
    history = pd.read_csv(io.StringIO(s3.uploads[files["lap_state.csv"]]))
    rejected = pd.read_csv(io.StringIO(s3.uploads[files["rejected/rows.csv"]]))
    report = json.loads(s3.uploads[files["load_report.json"]])
    assert history["lap_number"].tolist() == [1, 2]
    assert history["humidity"].isna().all()
    assert history["rainfall"].isna().all()
    assert history["track_temperature"].tolist() == [31, 31]
    timed = history[history["date_start"].notna() & history["lap_duration_sec"].notna()]
    assert timed["lap_number"].tolist() == [2]
    assert timed["is_pit_out_lap"].isna().all()
    assert rejected.empty
    weather = next(table for table in report["table_checks"] if table["table"] == "weather.json")
    assert weather["field_correction_counts"] == {"humidity": 1, "rainfall": 1}
    assert weather["field_corrections"][0]["source_row"] == 2
    assert report["summary"]["corrected_fields"] == 4


def test_bad_pit_duration_and_stint_end_do_not_discard_other_evidence():
    objects = race_objects(1, "australia")
    folder = PREFIX + "1_australia/"
    initial = objects[folder + "laps.json"][0]
    objects[folder + "laps.json"] = [
        {**initial, "lap_number": number, "date_start": f"2026-03-08T10:0{number - 1}:00Z",
         "is_pit_out_lap": number in (3, 4)}
        for number in (1, 2, 3, 4)
    ]
    first_stint = objects[folder + "stints.json"][0]
    objects[folder + "stints.json"].extend([
        {**first_stint, "lap_start": 2, "lap_end": 3, "compound": "HARD", "tyre_age_at_start": -1},
        {**first_stint, "lap_start": 4, "lap_end": 3, "compound": "SOFT", "tyre_age_at_start": 0},
    ])
    objects[folder + "pit.json"] = [{
        "session_key": 1, "driver_number": 44, "lap_number": 2, "pit_duration": "bad", "lane_duration": 24.0,
    }]
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **objects,
    })

    publish_season(s3, "example", 2026)

    files = json.loads(s3.uploads["silver/openf1/2026/latest.json"])["files"]
    history = pd.read_csv(io.StringIO(s3.uploads[files["lap_state.csv"]]))
    rejected = pd.read_csv(io.StringIO(s3.uploads[files["rejected/rows.csv"]]))
    report = json.loads(s3.uploads[files["load_report.json"]])
    assert history.loc[history["is_pit_lap"], "lap_number"].tolist() == [2]
    assert history.iloc[-2]["compound"] == "HARD"
    assert pd.isna(history.iloc[-2]["tyre_age_at_start"])
    assert history.iloc[-1]["compound"] == "SOFT"
    assert history.iloc[-1]["lap_number_stint"] == 1
    assert rejected.empty
    corrections = {table["table"]: table.get("field_correction_counts") for table in report["table_checks"]}
    assert corrections["pit.json"] == {"pit_duration": 1}
    assert corrections["stints.json"] == {"lap_end": 1, "tyre_age_at_start": 1}


def test_contract_parses_false_and_unknown_and_normalizes_bronze_values():
    objects = race_objects(1, "australia")
    folder = PREFIX + "1_australia/"
    initial = objects[folder + "laps.json"][0]
    objects[folder + "laps.json"].append({
        **initial, "lap_number": 2, "date_start": "2026-03-08T10:01:00Z", "is_pit_out_lap": None,
    })
    objects[folder + "stints.json"][0].update(compound="TEST_UNKNOWN", tyre_age_at_start=None)
    objects[folder + "weather.json"] = [
        {"session_key": 1, "date": "2026-03-08T10:00:00Z", "rainfall": 0, "wind_direction": 359.5},
        {"session_key": 1, "date": "2026-03-08T10:01:30Z", "pressure": 1200, "wind_direction": 360},
    ]
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **objects,
    })

    publish_season(s3, "example", 2026)

    files = json.loads(s3.uploads["silver/openf1/2026/latest.json"])["files"]
    csv = s3.uploads[files["lap_state.csv"]]
    history = read_lap_state_csv(io.StringIO(csv))
    assert history["is_pit_out_lap"].tolist() == [False, pd.NA]
    assert history["rainfall"].tolist() == [False, pd.NA]
    assert history["compound"].tolist() == ["UNKNOWN", "UNKNOWN"]
    assert history["pressure"].isna().all()
    assert history["wind_direction"].tolist() == [359.5, 0.0]
    report = json.loads(s3.uploads[files["load_report.json"]])
    assert report["summary"]["corrected_fields"] == 2

    invalid_boolean = history.copy()
    invalid_boolean["is_pit_out_lap"] = ["invalid", "False"]
    with pytest.raises(ValueError):
        read_lap_state_csv(io.StringIO(invalid_boolean.to_csv(index=False)))
