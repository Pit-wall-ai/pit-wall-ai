"""Pandera data contract schema for the Silver `lap_state` table."""

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

ALLOWED_COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]
ALLOWED_TRACK_STATUSES = ["GREEN", "YELLOW", "VSC", "SC", "RED"]
WEATHER_RANGES = {
    "track_temperature": (-10.0, 70.0),
    "air_temperature": (-10.0, 70.0),
    "humidity": (0.0, 100.0),
    "pressure": (700.0, 1100.0),
    "wind_speed": (0.0, 300.0),
}

lap_state_schema = DataFrameSchema(
    columns={
        # --- Primary Keys & Identifiers ---
        "season": Column(
            "int64",
            nullable=False,
            checks=Check.in_range(2023, 2026),
            description="Championship year.",
        ),
        "session_key": Column(
            "int64",
            nullable=False,
            checks=Check.gt(0),
            description="Unique OpenF1 identifier for the Grand Prix race session.",
        ),
        "driver_number": Column(
            "int64",
            nullable=False,
            checks=Check.in_range(1, 99),
            description="Official FIA racing number of the driver.",
        ),
        "lap_number": Column(
            "int64",
            nullable=False,
            checks=Check.ge(1),
            description="Number of the lap just completed (N).",
        ),
        "date_start": Column(
            pd.DatetimeTZDtype(unit="ns", tz="UTC"),
            nullable=True,
            description="UTC timestamp of the start of lap N.",
        ),
        # --- Lap & Stint Observations ---
        "lap_duration_sec": Column(
            "float64",
            nullable=True,
            checks=Check.gt(0.0),
            description="Duration of lap N in seconds when directly timed.",
        ),
        "total_laps": Column(
            "int64",
            nullable=False,
            checks=Check.ge(1),
            description="Maximum observed completed lap. Historical metadata, excluded from model inputs.",
        ),
        "is_pit_out_lap": Column(
            "boolean",
            nullable=True,
            description="True if the driver exited the pit lane at the start of lap N.",
        ),
        "stint_number": Column(
            "Int64",
            nullable=True,
            checks=Check.ge(1),
            description="Count of observed tyre sets when the current set is known.",
        ),
        "compound": Column(
            "string",
            nullable=True,
            checks=Check.isin(ALLOWED_COMPOUNDS),
            description="Latest tyre compound observed by the end of lap N.",
        ),
        "tyre_age_laps": Column(
            "Int64",
            nullable=True,
            checks=Check.ge(1),
            description="Cumulative laps on the observed tyre set, including known prior usage.",
        ),
        "tyre_age_at_start": Column(
            "Int64",
            nullable=True,
            checks=Check.ge(0),
            description="Tire age at the start of the stint (accounts for scrubbed/used tires).",
        ),
        "pit_stops_so_far": Column(
            "int64",
            nullable=False,
            checks=Check.ge(0),
            description="Historically confirmed stop count through lap N, for analysis.",
        ),
        # --- Race Control, Weather & Radio ---
        "track_status": Column(
            "string",
            nullable=False,
            checks=Check.isin(ALLOWED_TRACK_STATUSES),
            description="Most restrictive track status active during lap N.",
        ),
        "rainfall": Column(
            "boolean",
            nullable=True,
            description="Rainfall in the latest eligible weather observation, null if unavailable.",
        ),
        "track_temperature": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(*WEATHER_RANGES["track_temperature"]),
            description="Track surface temperature in Celsius at the end of lap N.",
        ),
        "air_temperature": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(*WEATHER_RANGES["air_temperature"]),
            description="Air temperature in Celsius at the end of lap N.",
        ),
        "humidity": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(*WEATHER_RANGES["humidity"]),
            description="Relative humidity in % at the end of lap N.",
        ),
        "pressure": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(*WEATHER_RANGES["pressure"]),
            description="Atmospheric pressure in mbar at the end of lap N.",
        ),
        "wind_speed": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(*WEATHER_RANGES["wind_speed"]),
            description="Wind speed in m/s at the end of lap N.",
        ),
        "wind_direction": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(0.0, 360.0, include_max=False),
            description="Wind direction (at least 0 and below 360 degrees) at the end of lap N.",
        ),
        "team_radio": Column(
            "boolean",
            nullable=False,
            description="True if at least one team radio transmission occurred during lap N.",
        ),
        "is_pit_lap": Column(
            "boolean",
            nullable=False,
            description="Historically confirmed pit-stop annotation for building labels.",
        ),
        # --- Computed Race-State Columns ---
        "position": Column(
            "int64",
            nullable=False,
            checks=Check.in_range(1, 22),
            description="Order in which the driver completed lap N.",
        ),
        "gap_to_leader": Column(
            "float64",
            nullable=True,
            checks=Check.ge(0.0),
            description="Seconds since the first car completed lap N (0.0 for P1).",
        ),
        "gap_to_ahead": Column(
            "float64",
            nullable=True,
            checks=Check.ge(0.0),
            description="Seconds since the previous car completed lap N (NaN for P1).",
        ),
    },
    unique=["session_key", "driver_number", "lap_number"],
    strict=True,
    ordered=True,
    checks=Check(lambda frame: frame["total_laps"] >= frame["lap_number"],
                 error="total_laps must be at least lap_number"),
)


def read_lap_state_csv(source):
    """Parse CSV types explicitly before validating the published contract."""
    dtypes = {name: str(column.dtype) for name, column in lap_state_schema.columns.items()}
    dtypes["date_start"] = "string"
    frame = pd.read_csv(
        source, dtype=dtypes, keep_default_na=False, na_values=[""],
        true_values=["True"], false_values=["False"],
    )
    if "date_start" in frame:
        frame["date_start"] = pd.to_datetime(frame["date_start"], format="ISO8601", utc=True).astype(
            str(lap_state_schema.columns["date_start"].dtype)
        )
    return lap_state_schema.validate(frame, lazy=True)
