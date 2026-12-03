from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pitwall import api
from pitwall.models.random_forest import fit_random_forest, predict_random_forest
from test_baseline import gold_season


@pytest.fixture
def payload():
    return {
        "session_key": 11428,
        "lap_number": 20,
        "drivers": [{
            "driver_number": 16,
            "track_status": "GREEN",
            "compound": None,
            "lap_number_stint": None,
            "stint_number": None,
            "total_tyre_age": None,
            "laps_remaining": 30,
        }],
    }


def test_alias_resolves_to_a_fixed_version(monkeypatch):
    registry = Mock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version="7")
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: registry)
    load = Mock()
    monkeypatch.setattr(mlflow.pyfunc, "load_model", load)

    model = api.load_registered_model("models:/random_forest_v1@champion")
    registry.get_model_version_by_alias.assert_called_once_with("random_forest_v1", "champion")
    load.assert_called_once_with("models:/random_forest_v1/7")
    assert (model.name, model.version) == ("random_forest_v1", "7")


def test_prediction_matches_model_and_returns_loaded_version(monkeypatch, payload):
    forest = fit_random_forest(gold_season(), n_estimators=5, n_jobs=1)
    load = Mock(return_value=api.LoadedModel("random_forest_v1", "7", forest))
    monkeypatch.setattr(api, "load_registered_model", load)
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/random_forest_v1@champion")
    expected = predict_random_forest(forest, pd.DataFrame(payload["drivers"]))[0]
    payload["drivers"].append({**payload["drivers"][0], "driver_number": 44, "track_status": "RED"})

    with TestClient(api.app) as client:
        health = client.get("/health")
        response = client.post("/predict", json=payload)

    load.assert_called_once_with("models:/random_forest_v1@champion")
    assert health.status_code == response.status_code == 200
    assert health.json() == {"status": "ready", "model_name": "random_forest_v1", "model_version": "7"}
    assert response.json() == {
        "model_name": "random_forest_v1",
        "model_version": "7",
        "horizon_laps": 2,
        "predictions": [
            {"session_key": 11428, "lap_number": 20, "driver_number": 16, "probability": pytest.approx(expected)},
            {"session_key": 11428, "lap_number": 20, "driver_number": 44, "probability": None},
        ],
    }


def test_input_validation_rejects_bad_batches(monkeypatch, payload):
    predictor = Mock()
    monkeypatch.setattr(api, "load_registered_model", lambda _: api.LoadedModel("model", "1", predictor))
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/model/1")

    with TestClient(api.app) as client:
        for field, value in (("driver_number", "16"), ("driver_number", 100), ("track_status", "UNKNOWN"),
                             ("lap_number_stint", 0), ("stop_k2", 1), ("laps_remaining", -1)):
            invalid = deepcopy(payload)
            invalid["drivers"][0][field] = value
            assert client.post("/predict", json=invalid).status_code == 422
        missing = deepcopy(payload)
        del missing["drivers"][0]["laps_remaining"]
        assert client.post("/predict", json=missing).status_code == 422
        for drivers in ([], payload["drivers"] * 2):
            assert client.post("/predict", json={**payload, "drivers": drivers}).status_code == 422
    predictor.predict.assert_not_called()


def test_unavailable_model_keeps_health_and_documentation_accessible(monkeypatch, payload):
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/model@champion")
    monkeypatch.setattr(api, "load_registered_model", Mock(side_effect=ValueError("Unknown alias")))
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unavailable"
        assert client.post("/predict", json=payload).status_code == 503
        assert client.get("/docs").status_code == 200
        spec = client.get("/openapi.json").json()
        assert set(spec["paths"]) == {"/health", "/predict"}
        response = spec["components"]["schemas"]["PredictionResponse"]
        assert "model_version" in response["required"]


def test_invalid_probability_is_rejected(monkeypatch, payload):
    predictor = Mock()
    predictor.predict.return_value = np.array([np.nan])
    monkeypatch.setattr(api, "load_registered_model", lambda _: api.LoadedModel("model", "1", predictor))
    monkeypatch.setenv("PITWALL_MODEL_URI", "models:/model/1")
    with TestClient(api.app) as client:
        assert client.post("/predict", json=payload).status_code == 500
