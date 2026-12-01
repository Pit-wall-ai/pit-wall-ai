import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pitwall.dashboard.predictions import (
    COLUMNS,
    CONTEXT_COLUMNS,
    read_predictions,
    score_at_lap,
    simulated_predictions,
)
from pitwall.dashboard import model_replay


CSV = b"""session_key,driver_number,lap_number,probability,stop_k2
11291,16,30,0.42,0
11291,44,30,,1
11291,16,31,0.55,0
11234,16,1,1,1
"""


def test_mock_and_csv_share_the_prediction_contract():
    mock = simulated_predictions()
    imported = read_predictions(CSV)
    assert list(imported.columns) == list(mock.columns) == [*COLUMNS, *CONTEXT_COLUMNS]
    assert mock.groupby("lap_number").size().tolist() == [20] * 57
    stint_laps = mock.set_index(["driver_number", "lap_number"])["lap_number_stint"]
    assert stint_laps.loc[(19, 21)] == 21
    assert stint_laps.loc[(7, 11)] == 1
    assert imported["probability"].tolist() == [0.42, pd.NA, 0.55, 1.0]
    assert imported["is_pit_lap"].isna().all()


def test_prediction_csv_accepts_gold_context_and_preserves_explicit_values():
    imported = read_predictions(b"""session_key,driver_number,lap_number,probability,lap_number_stint,total_laps,total_tyre_age,laps_remaining,stop_k2
11420,16,30,0.42,10,,15,20,0
11420,44,30,0.18,,50,12,18,1
11420,44,50,0.20,,,,0,
""")
    assert imported["lap_number_stint"].tolist() == [10, pd.NA, pd.NA]
    assert imported["total_laps"].tolist() == [50, 50, 50]
    assert imported["probability"].tolist() == [0.42, 0.18, 0.20]
    assert imported["is_pit_lap"].isna().all()


@pytest.mark.parametrize(
    "csv",
    [
        b"session_key,driver_number,lap_number,stop_k2\n11291,16,30,1\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,1.1\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,NaN\n",
        b"session_key,driver_number,lap_number,probability,lap_number_stint\n11291,16,30,0.42,0\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,0.42\n11291,16,30,0.24\n",
    ],
)
def test_invalid_csv_is_rejected(csv):
    with pytest.raises(ValueError):
        read_predictions(csv)


def test_dashboard_displays_mock_then_uses_same_ui_for_import(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    dashboard = AppTest.from_file(str(app)).run()
    assert not dashboard.exception
    assert [node.proto.popover.label for node in dashboard.get("popover")] == [
        "Import CSV", "Replay settings",
    ]
    assert dashboard.selectbox[1].value == 21
    panels = [element.proto.body for element in dashboard.get("html")]
    assert any("Lusail · Lap 21 / 57" in panel for panel in panels)
    assert any("Simulated data" in panel for panel in panels)
    table = next(panel for panel in panels if "<tbody>" in panel)
    assert table.count("<td class=\"pit-id\">") == 20
    assert "Alert threshold 15%" in table
    assert table.count('class="pit-active"') == 6
    dashboard.selectbox[1].set_value(31).run()
    assert not dashboard.exception
    assert any("Lusail · Lap 31 / 57" in element.proto.body for element in dashboard.get("html"))

    uploaded = SimpleNamespace(name="predictions.csv", getvalue=lambda: CSV)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    dashboard.run()
    assert not dashboard.exception
    dashboard.selectbox[0].set_value(11291).run()
    panels = [element.proto.body for element in dashboard.get("html")]
    assert any("Source · predictions.csv" in panel for panel in panels)
    assert any("42%" in panel and "Unavailable" in panel for panel in panels)
    assert any("Observed pit stops are required" in panel for panel in panels)
    dashboard.selectbox[1].set_value(31).run()
    assert any("55%" in element.proto.body for element in dashboard.get("html"))


def gold_lap_rows():
    from pitwall.prediction_contract import DriverFeatures

    driver = DriverFeatures(
        driver_number=16, track_status="GREEN", compound="MEDIUM", lap_number_stint=1,
        stint_number=1, total_tyre_age=1, laps_remaining=49, position=1,
    )
    return pd.DataFrame([{
        "session_key": 11420, "lap_number": lap, "season": 2026,
        **driver.model_dump(), "laps_remaining": 50 - lap,
    } for lap in (1, 2, 3)])


def test_model_replay_loads_silver_from_the_gold_manifest(monkeypatch):
    gold_key = "gold/openf1/2026/runs/gold/features_matrix.csv"
    silver_key = "silver/openf1/2026/runs/silver/lap_state.csv"
    manifest = {"files": {"features_matrix.csv": gold_key}, "silver_lap_state_key": silver_key}
    objects = {
        "gold/openf1/2026/latest.json": json.dumps(manifest),
        gold_key: gold_lap_rows().to_csv(index=False),
        silver_key: "session_key,driver_number,lap_number,is_pit_lap\n11420,16,1,True\n",
    }
    keys = []

    def get_object(*, Bucket, Key):
        assert Bucket == "pitwall"
        keys.append(Key)
        return {"Body": BytesIO(objects[Key].encode())}

    monkeypatch.setattr(model_replay.boto3, "client", lambda service: SimpleNamespace(get_object=get_object))
    rows, _ = model_replay.load_replay_inputs(2026, bucket="pitwall")
    assert keys == list(objects)
    assert rows["is_pit_lap"].tolist() == [True, pd.NA, pd.NA]


def test_dashboard_displays_predictions_and_version_from_fastapi(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from pitwall import api

    gold_path = tmp_path / "gold.csv"
    gold_lap_rows().to_csv(gold_path, index=False)
    monkeypatch.setenv("PITWALL_GOLD_CSV", str(gold_path))
    monkeypatch.setenv("PITWALL_PREDICTION_URL", "http://prediction-api:8000")
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/random_forest_v1@champion")
    predictor = SimpleNamespace(predict=lambda frame: [0.42] * len(frame))
    monkeypatch.setattr(api, "load_registered_model", lambda _: api.LoadedModel("random_forest_v1", "7", predictor))
    app_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"

    with TestClient(api.app) as client:
        monkeypatch.setattr(model_replay.httpx, "post", lambda url, json, timeout: client.post(url, json=json))
        dashboard = AppTest.from_file(str(app_path)).run()
        dashboard.checkbox[0].check().run()
        assert not dashboard.exception
        panels = [node.proto.body for node in dashboard.get("html")]
        assert any("42%" in panel for panel in panels)
        assert any("random_forest_v1 · version 7" in panel for panel in panels)


def test_score_only_counts_completed_alert_windows_and_known_outcomes():
    predictions = read_predictions(b"""session_key,driver_number,lap_number,probability,is_pit_lap
11291,16,30,0.15,False
11291,16,31,,False
11291,16,32,,True
11291,44,30,0.15,False
11291,44,31,,False
11291,44,32,,False
11291,55,30,0.15,False
11291,55,32,,False
11291,66,30,0.149,False
11291,66,31,,False
11291,66,32,,False
""")
    assert score_at_lap(predictions, 31) == (0, 0, 0, 0)
    assert score_at_lap(predictions, 32) == (1, 1, 1, 2)
    assert score_at_lap(read_predictions(CSV), 31) is None
