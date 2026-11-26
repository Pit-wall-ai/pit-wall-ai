import io
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from processing.silver_s3 import publish_season  # noqa: E402


PREFIX = "bronze/openf1/2026/"


class MemoryS3:
    def __init__(self, objects):
        self.objects = objects
        self.uploads = {}

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(json.dumps(self.objects[Key]).encode())}

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        for key in self.objects:
            if key.startswith(Prefix):
                yield {"Contents": [{"Key": key}]}

    def download_file(self, bucket, key, filename):
        Path(filename).write_text(json.dumps(self.objects[key]))

    def upload_file(self, filename, bucket, key, *, ExtraArgs):
        assert ExtraArgs == {"ContentType": "text/csv"}
        self.uploads[key] = Path(filename).read_text()

    def put_object(self, *, Bucket, Key, Body, ContentType):
        assert ContentType == "application/json"
        manifest = json.loads(Body)
        assert all(key in self.uploads for key in manifest["files"].values())
        self.uploads[Key] = Body.decode()


def race_objects(session, city):
    folder = f"{PREFIX}{session}_{city}/"
    driver = {"session_key": session, "driver_number": 44}
    return {
        folder + "laps.json": [{
            **driver, "lap_number": 1, "date_start": "2026-03-08T10:00:00Z",
            "lap_duration": 60, "is_pit_out_lap": False,
        }],
        folder + "stints.json": [{
            **driver, "lap_start": 1, "lap_end": 1, "compound": "MEDIUM", "tyre_age_at_start": 2,
        }],
        folder + "pit.json": [],
    }


def test_publish_downloads_all_staged_races_and_uploads_both_views():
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
        "lap_state.csv", "replay_lap_state.csv", "pit_rejected.csv", "quality_report_2026.csv", "latest.json",
    ]
    files = json.loads(s3.uploads["silver/openf1/2026/latest.json"])["files"]
    history = pd.read_csv(io.StringIO(s3.uploads[files["lap_state.csv"]]))
    replay = pd.read_csv(io.StringIO(s3.uploads[files["replay_lap_state.csv"]]))
    assert list(history["session_key"]) == list(replay["session_key"]) == [1, 2]
    assert "is_pit_lap" in history and "is_pit_lap" not in replay and "gap_to_behind" not in replay
    assert replay["tyre_age_laps"].tolist() == [3, 3]


def test_failed_race_never_uploads_an_incomplete_season():
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia"),
        PREFIX + "1_australia/laps.json": [],
    })
    with pytest.raises(ValueError, match="Silver processing failed"):
        publish_season(s3, "example", 2026, required_session=1)
    assert s3.uploads == {}


def test_upload_failure_preserves_previous_manifest(monkeypatch):
    s3 = MemoryS3({
        PREFIX + "sessions.json": [{"session_key": 1, "session_name": "Race"}],
        **race_objects(1, "australia"),
    })
    manifest = "silver/openf1/2026/latest.json"
    s3.uploads[manifest] = "previous snapshot"
    upload = s3.upload_file

    def fail_on_replay(filename, bucket, key, *, ExtraArgs):
        if key.endswith("/replay_lap_state.csv"):
            raise RuntimeError("upload interrupted")
        upload(filename, bucket, key, ExtraArgs=ExtraArgs)

    monkeypatch.setattr(s3, "upload_file", fail_on_replay)
    with pytest.raises(RuntimeError, match="upload interrupted"):
        publish_season(s3, "example", 2026)
    assert s3.uploads[manifest] == "previous snapshot"
