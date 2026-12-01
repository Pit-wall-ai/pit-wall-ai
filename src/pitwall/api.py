"""Serve a registered pit-stop model as a private FastAPI service."""

import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request, Response

from .prediction_contract import HealthResponse, LapPrediction, LapRequest, PredictionResponse

logger = logging.getLogger(__name__)
MODEL_URI_PATTERN = re.compile(r"models:/([^/@]+)(?:/([1-9][0-9]*)|@([^/@]+))")

# Keep empty numeric columns numeric for models such as XGBoost.
NUMERIC_FEATURES = (
    "lap_number_stint", "stint_number", "total_tyre_age", "laps_remaining", "track_temperature",
    "air_temperature", "position", "gap_to_leader", "gap_to_ahead", "lap_speed_variation",
    "lap_delta_to_stint_best", "race_completed_pct", "tyre_age_compound", "lap_delta_to_ahead",
)


class Predictor(Protocol):
    def predict(self, frame: pd.DataFrame): ...


@dataclass(frozen=True)
class LoadedModel:
    name: str
    version: str
    predictor: Predictor


def load_registered_model(uri: str) -> LoadedModel:
    """Resolve the alias once and load that exact registry version."""
    from mlflow import MlflowClient
    from mlflow.pyfunc import load_model

    match = MODEL_URI_PATTERN.fullmatch(uri)
    if match is None:
        raise ValueError("PITWALL_MODEL_URI must use models:/name/version or models:/name@alias.")
    name, version, alias = match.groups()
    if alias is not None:
        version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
    predictor = load_model(f"models:/{name}/{version}")
    return LoadedModel(name, version, predictor)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    uri = os.environ.get("PITWALL_MODEL_URI")
    if uri:
        try:
            app.state.model = load_registered_model(uri)
        except Exception:
            # Keep the readiness endpoint available when startup cannot load a model.
            logger.exception("Could not load the prediction model")
    yield


app = FastAPI(title="Pit Wall Prediction API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(request: Request, response: Response) -> HealthResponse:
    model = request.app.state.model
    if model is None:
        response.status_code = 503
        return HealthResponse(status="unavailable")
    return HealthResponse(status="ready", model_name=model.name, model_version=model.version)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"description": "The prediction model is unavailable."}},
)
def predict_lap(
    request: Request,
    lap: LapRequest = Body(openapi_examples={
        "lap": {"value": {
            "session_key": 11420,
            "lap_number": 20,
            "drivers": [{
                "driver_number": 16, "track_status": "GREEN", "compound": "MEDIUM",
                "lap_number_stint": 12, "stint_number": 1, "total_tyre_age": 12, "laps_remaining": 30,
            }],
        }},
    }),
) -> PredictionResponse:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="The prediction model is unavailable.")

    # Training excludes red-flag laps, so keep their drivers in the response with no probability.
    drivers = [driver for driver in lap.drivers if driver.track_status != "RED"]
    probabilities = {}
    if drivers:
        frame = pd.DataFrame([driver.model_dump() for driver in drivers])
        frame = frame.astype(dict.fromkeys(NUMERIC_FEATURES, "float64"))
        scores = np.asarray(model.predictor.predict(frame))
        if scores.shape != (len(drivers),) or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
            logger.error("Model %s version %s returned invalid probabilities", model.name, model.version)
            raise HTTPException(status_code=500, detail="The model returned invalid probabilities.")
        probabilities = {driver.driver_number: float(score) for driver, score in zip(drivers, scores)}

    return PredictionResponse(
        model_name=model.name,
        model_version=model.version,
        predictions=[
            LapPrediction(
                session_key=lap.session_key,
                lap_number=lap.lap_number,
                driver_number=driver.driver_number,
                probability=probabilities.get(driver.driver_number),
            )
            for driver in lap.drivers
        ],
    )
