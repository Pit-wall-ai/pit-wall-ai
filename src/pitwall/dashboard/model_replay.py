"""Load Gold and observed stops, and request a lap prediction from FastAPI."""

import json
from io import BytesIO
from pathlib import Path

import boto3
import httpx
import pandas as pd

from pitwall.prediction_contract import DriverFeatures, PredictionResponse

from .predictions import KEYS, prediction_frame

DRIVER_FIELDS = list(DriverFeatures.model_fields)
GOLD_COLUMNS = [*KEYS, "season", *(name for name in DRIVER_FIELDS if name != "driver_number")]
GOLD_INTS = ["lap_number_stint", "stint_number", "total_tyre_age", "laps_remaining", "position"]
GOLD_BOOLS = ["is_pit_out_lap", "rainfall", "team_radio", "started_raining", "stopped_raining"]
CONTEXT_COLUMNS = [
    *KEYS,
    "position",
    "compound",
    "lap_number_stint",
    "laps_remaining",
    "is_pit_lap",
    "track_status",
    "rainfall",
    "track_temperature",
    "air_temperature",
]


def _read_s3(s3, bucket, key):
    with s3.get_object(Bucket=bucket, Key=key)["Body"] as body:
        return body.read()


def load_replay_inputs(season, *, bucket=None, gold_csv=None, silver_csv=None):
    """Read one season's Gold and the Silver snapshot it was built from."""
    if gold_csv:
        gold_source = Path(gold_csv)
        silver_source = Path(silver_csv) if silver_csv else None
        snapshot = tuple(
            (str(path), path.stat().st_mtime_ns) for path in (gold_source, silver_source) if path is not None
        )
    else:
        if not bucket:
            raise ValueError("Set PITWALL_S3_BUCKET or PITWALL_GOLD_CSV to load replay data.")
        s3 = boto3.client("s3")
        manifest_key = f"gold/openf1/{season}/latest.json"
        manifest = json.loads(_read_s3(s3, bucket, manifest_key))
        gold_key = manifest["files"]["features_matrix.csv"]
        silver_key = manifest["silver_lap_state_key"]
        gold_source = BytesIO(_read_s3(s3, bucket, gold_key))
        silver_source = BytesIO(_read_s3(s3, bucket, silver_key))
        snapshot = (bucket, gold_key, silver_key)

    gold = pd.read_csv(
        gold_source,
        usecols=GOLD_COLUMNS,
        dtype={**dict.fromkeys(GOLD_INTS, "Int64"), **dict.fromkeys(GOLD_BOOLS, "boolean")},
    )
    gold = gold.loc[gold["season"].eq(season)].drop(columns="season")
    if gold.empty or gold.duplicated(KEYS).any():
        raise ValueError(f"Expected nonempty Gold data with unique lap keys for {season}.")

    if silver_source is None:
        gold["is_pit_lap"] = pd.NA
    else:
        stops = pd.read_csv(silver_source, usecols=[*KEYS, "is_pit_lap"], dtype={"is_pit_lap": "boolean"})
        gold = gold.merge(stops, on=KEYS, how="left", validate="one_to_one")

    return gold, snapshot


def _records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def request_lap(api_url, session, lap, rows):
    drivers = _records(rows[DRIVER_FIELDS])
    response = httpx.post(
        f"{api_url.rstrip('/')}/predict",
        json={"session_key": int(session), "lap_number": int(lap), "drivers": drivers},
        timeout=10.0,
    )
    response.raise_for_status()
    reply = PredictionResponse.model_validate(response.json())
    expected = {(session, lap, driver["driver_number"]) for driver in drivers}
    actual = {(item.session_key, item.lap_number, item.driver_number) for item in reply.predictions}
    if len(reply.predictions) != len(expected) or actual != expected:
        raise ValueError("Prediction API returned predictions for different drivers or laps.")
    return reply


def replay_prediction_frame(rows, probabilities):
    """Combine API probabilities with Gold context and observed Silver stops."""
    cols = [col for col in CONTEXT_COLUMNS if col in rows.columns]
    records = _records(rows[cols])
    for row in records:
        row["probability"] = probabilities.get((row["lap_number"], row["driver_number"]))
    return prediction_frame(records)
