import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from pitwall.dashboard.predictions import (
    COLUMNS,
    CONTEXT_COLUMNS,
    prediction_frame,
    score_at_lap,
    simulated_predictions,
)
from pitwall.dashboard import model_replay


def prediction(driver_number, lap_number, probability=None, **context):
    return {
        "session_key": 11291, "driver_number": driver_number,
        "lap_number": lap_number, "probability": probability, **context,
    }


def test_simulated_and_model_predictions_share_the_contract():
    mock = simulated_predictions()
    model = prediction_frame([
        prediction(16, 30, 0.42, stop_k2=0),
        prediction(44, 30, stop_k2=1),
        prediction(16, 31, 0.55),
    ])
    assert list(model.columns) == list(mock.columns) == [*COLUMNS, *CONTEXT_COLUMNS]
    assert mock.groupby("lap_number").size().tolist() == [20] * 57
    stint_laps = mock.set_index(["driver_number", "lap_number"])["lap_number_stint"]
    assert stint_laps.loc[(19, 21)] == 21
    assert stint_laps.loc[(7, 11)] == 1
    assert model["probability"].tolist() == [0.42, pd.NA, 0.55]
    assert model["is_pit_lap"].isna().all()


def test_prediction_frame_derives_total_laps_and_preserves_explicit_values():
    frame = prediction_frame([
        prediction(16, 30, 0.42, lap_number_stint=10, laps_remaining=20),
        prediction(44, 30, 0.18, total_laps=50, laps_remaining=18),
        prediction(44, 50, 0.20, laps_remaining=0),
    ])
    assert frame["lap_number_stint"].tolist() == [10, pd.NA, pd.NA]
    assert frame["total_laps"].tolist() == [50, 50, 50]
    assert frame["probability"].tolist() == [0.42, 0.18, 0.20]


@pytest.mark.parametrize(
    "records",
    [
        [{"session_key": 11291, "driver_number": 16, "lap_number": 30}],
        [],
        [prediction(16, 30, 1.1)],
        [prediction(16, 30, float("nan"))],
        [prediction(16, 30, 0.42, lap_number_stint=0)],
        [prediction(16, 30, 0.42), prediction(16, 30, 0.24)],
    ],
)
def test_invalid_prediction_records_are_rejected(records):
    with pytest.raises(ValueError):
        prediction_frame(records)


def test_dashboard_displays_the_simulated_replay(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("PITWALL_PREDICTION_URL", raising=False)
    app = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    dashboard = AppTest.from_file(str(app)).run()
    assert not dashboard.exception
    assert not dashboard.get("popover")
    assert not dashboard.get("file_uploader")
    assert [select.label for select in dashboard.selectbox] == ["Session", "Lap", "Seconds per lap"]
    assert [button.label for button in dashboard.button] == ["Pause"]
    assert dashboard.selectbox[1].value == 1
    panels = [element.proto.body for element in dashboard.get("html")]
    assert any('Lap <strong class="pit-lap-current">1</strong> / <span class="pit-lap-total">57</span>' in panel for panel in panels)
    assert any("Simulated data" in panel for panel in panels)
    dashboard.selectbox[1].set_value(21).run()
    table = next(element.proto.body for element in dashboard.get("html") if "<tbody>" in element.proto.body)
    assert table.count("<td class=\"pit-id\">") == 20
    assert "Alert threshold 15%" in table
    assert table.count('class="pit-active"') == 6
    dashboard.selectbox[1].set_value(31).run()
    assert not dashboard.exception
    assert any('class="pit-lap-current">31</strong>' in element.proto.body for element in dashboard.get("html"))


def test_replay_can_change_interval_pause_and_restart(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    intervals = []
    fragment = st.fragment

    def observe_timer(*, run_every):
        if run_every is not None:
            intervals.append(run_every)
        return fragment(run_every=run_every)

    monkeypatch.setattr(st, "fragment", observe_timer)
    monkeypatch.delenv("PITWALL_PREDICTION_URL", raising=False)
    app = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    dashboard = AppTest.from_file(str(app)).run()
    assert dashboard.selectbox(key="replay_interval").value == 1
    assert dashboard.button(key="pit-playback").label == "Pause"
    assert dashboard.selectbox[1].value == 1
    assert intervals == [1]

    dashboard.selectbox(key="replay_interval").set_value(5).run()
    assert dashboard.selectbox[1].value == 1
    assert intervals == [1, 5]

    dashboard.button(key="pit-playback").click().run()
    assert dashboard.button(key="pit-playback").label == "Replay"
    assert intervals == [1, 5]

    dashboard.button(key="pit-playback").click().run()
    dashboard.selectbox[1].set_value(57).run()
    assert dashboard.button(key="pit-playback").label == "Replay"
    assert dashboard.selectbox[1].value == 57

    dashboard.button(key="pit-playback").click().run()
    assert dashboard.selectbox[1].value == 1
    assert dashboard.button(key="pit-playback").label == "Pause"
    assert intervals == [1, 5, 5, 5]
    assert not dashboard.exception


def gold_lap_rows():
    from pitwall.prediction_contract import DriverFeatures

    driver = DriverFeatures(
        driver_number=16, track_status="GREEN", compound="MEDIUM", lap_number_stint=1,
        stint_number=1, total_tyre_age=1, laps_remaining=49, position=1,
    )
    return pd.DataFrame([{
        "session_key": 11396, "lap_number": lap, "season": 2026,
        **driver.model_dump(), "laps_remaining": 57 - lap,
    } for lap in (1, 2, 3)])


def test_model_replay_loads_silver_from_the_gold_manifest(monkeypatch):
    gold_key = "gold/openf1/2026/runs/gold/features_matrix.csv"
    silver_key = "silver/openf1/2026/runs/silver/lap_state.csv"
    manifest = {"files": {"features_matrix.csv": gold_key}, "silver_lap_state_key": silver_key}
    objects = {
        "gold/openf1/2026/latest.json": json.dumps(manifest),
        gold_key: gold_lap_rows().to_csv(index=False),
        silver_key: "session_key,driver_number,lap_number,is_pit_lap\n11396,16,1,True\n",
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


def test_dashboard_automatically_predicts_for_all_sessions(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from pitwall import api

    gold_path = tmp_path / "gold.csv"
    gold = gold_lap_rows()
    pd.concat([gold.assign(session_key=11234), gold], ignore_index=True).to_csv(gold_path, index=False)
    monkeypatch.setenv("PITWALL_GOLD_CSV", str(gold_path))
    monkeypatch.setenv("PITWALL_PREDICTION_URL", "http://prediction-api:8000")
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/random_forest_v1@champion")
    predictor = SimpleNamespace(predict=lambda frame: [0.42] * len(frame))
    monkeypatch.setattr(api, "load_registered_model", lambda _: api.LoadedModel("random_forest_v1", "7", predictor))
    app_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"

    requested_sessions = []

    with TestClient(api.app) as client:
        def post(url, json, timeout):
            requested_sessions.append((json["session_key"], json["lap_number"]))
            return client.post(url, json=json)

        monkeypatch.setattr(model_replay.httpx, "post", post)
        dashboard = AppTest.from_file(str(app_path)).run()
        assert not dashboard.exception
        assert not dashboard.checkbox
        assert [select.label for select in dashboard.selectbox] == ["Session", "Lap", "Seconds per lap"]
        assert requested_sessions[-1] == (11396, 1)

        panels = [node.proto.body for node in dashboard.get("html")]
        assert any('class="pit-lap-total">57</span>' in panel for panel in panels)
        assert any("42%" in panel for panel in panels)
        assert any("random_forest_v1 · version 7" in panel for panel in panels)

        session = dashboard.selectbox(key="pit-session")
        assert session.options == ["United States GP (Holdout)", "Australian GP (Trained)"]
        session.set_value(11234).run()
        assert not dashboard.exception
        assert requested_sessions[-1] == (11234, 1)
        assert dashboard.selectbox[1].value == 1
        assert dashboard.button(key="pit-playback").label == "Pause"

        dashboard.selectbox(key="pit-session").set_value(11396).run()
        assert not dashboard.exception
        assert requested_sessions[-1] == (11396, 1)
        assert dashboard.selectbox[1].value == 1
        assert dashboard.button(key="pit-playback").label == "Pause"


def test_dashboard_falls_back_when_default_session_is_missing(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from pitwall import api

    gold_path = tmp_path / "gold.csv"
    gold_lap_rows().assign(session_key=11234).to_csv(gold_path, index=False)
    monkeypatch.setenv("PITWALL_GOLD_CSV", str(gold_path))
    monkeypatch.setenv("PITWALL_PREDICTION_URL", "http://prediction-api:8000")
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/random_forest_v1@champion")
    predictor = SimpleNamespace(predict=lambda frame: [0.42] * len(frame))
    monkeypatch.setattr(api, "load_registered_model", lambda _: api.LoadedModel("random_forest_v1", "7", predictor))
    app_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"

    with TestClient(api.app) as client:
        monkeypatch.setattr(model_replay.httpx, "post", lambda url, json, timeout: client.post(url, json=json))
        dashboard = AppTest.from_file(str(app_path)).run()

    assert not dashboard.exception
    assert not dashboard.error
    assert dashboard.selectbox(key="pit-session").value == 11234
    assert dashboard.button(key="pit-playback").label == "Pause"


def test_score_only_counts_completed_alert_windows_and_known_outcomes():
    predictions = prediction_frame([
        prediction(16, 30, 0.15, is_pit_lap=False),
        prediction(16, 31, is_pit_lap=False),
        prediction(16, 32, is_pit_lap=True),
        prediction(44, 30, 0.15, is_pit_lap=False),
        prediction(44, 31, is_pit_lap=False),
        prediction(44, 32, is_pit_lap=False),
        prediction(55, 30, 0.15, is_pit_lap=False),
        prediction(55, 32, is_pit_lap=False),
        prediction(66, 30, 0.149, is_pit_lap=False),
        prediction(66, 31, is_pit_lap=False),
        prediction(66, 32, is_pit_lap=False),
    ])
    assert score_at_lap(predictions, 31) == (0, 0, 0, 0)
    assert score_at_lap(predictions, 32) == (1, 1, 1, 2)
    assert score_at_lap(prediction_frame([prediction(16, 30, 0.42)]), 32) is None
