"""Pandera data contract schema for the Silver `lap_state` table."""

import pandas as pd
from pandera import Check, Column, DataFrameSchema

ALLOWED_COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]
ALLOWED_TRACK_STATUSES = ["GREEN", "YELLOW", "VSC", "SC", "RED"]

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
            pd.DatetimeTZDtype(tz="UTC"),
            nullable=False,
            description="UTC timestamp of the start of lap N.",
        ),
        # --- Lap & Stint Observations ---
        "lap_duration_sec": Column(
            "float64",
            nullable=True,
            checks=Check.gt(0.0),
            description="Duration of lap N in seconds (NaN if missing or on lap 1).",
        ),
        "total_laps": Column(
            "int64",
            nullable=False,
            checks=Check.ge(1),
            description="Scheduled total laps for the Grand Prix (known pre-race).",
        ),
        "is_pit_out_lap": Column(
            "bool",
            nullable=False,
            description="True if the driver exited the pit lane at the start of lap N.",
        ),
        "stint_number": Column(
            "int64",
            nullable=False,
            checks=Check.ge(1),
            description="Current stint count for the driver up to lap N.",
        ),
        "compound": Column(
            "string",
            nullable=False,
            checks=Check.isin(ALLOWED_COMPOUNDS),
            description="Tire compound fitted on the car during lap N.",
        ),
        "tyre_age_laps": Column(
            "int64",
            nullable=False,
            checks=Check.ge(1),
            description="Laps completed on the current set of tires at the end of lap N.",
        ),
        "tyre_age_at_start": Column(
            "int64",
            nullable=False,
            checks=Check.ge(0),
            description="Tire age at the start of the stint (accounts for scrubbed/used tires).",
        ),
        "pit_stops_so_far": Column(
            "int64",
            nullable=False,
            checks=Check.ge(0),
            description="Cumulative true pit stops completed up to and including lap N.",
        ),
        # --- Race Control, Weather & Radio ---
        "track_status": Column(
            "string",
            nullable=False,
            checks=Check.isin(ALLOWED_TRACK_STATUSES),
            description="Most restrictive track status active during lap N.",
        ),
        "rainfall": Column(
            "bool",
            nullable=False,
            description="True if rain was detected on track during lap N.",
        ),
        "track_temperature": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(-10.0, 70.0),
            description="Track surface temperature in Celsius at the end of lap N.",
        ),
        "air_temperature": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(-10.0, 70.0),
            description="Air temperature in Celsius at the end of lap N.",
        ),
        "humidity": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(0.0, 100.0),
            description="Relative humidity in % at the end of lap N.",
        ),
        "pressure": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(700.0, 1100.0),
            description="Atmospheric pressure in mbar at the end of lap N.",
        ),
        "wind_speed": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(0.0, 300.0),
            description="Wind speed in m/s at the end of lap N.",
        ),
        "wind_direction": Column(
            "float64",
            nullable=True,
            checks=Check.in_range(0.0, 359.0),
            description="Wind direction (0-359 degrees) at the end of lap N.",
        ),
        "team_radio": Column(
            "bool",
            nullable=False,
            description="True if at least one team radio transmission occurred during lap N.",
        ),
        "is_pit_lap": Column(
            "bool",
            nullable=False,
            description="True if a true pit stop occurred at the end of lap N.",
        ),
        # --- Computed Race-State Columns ---
        "position": Column(
            "int64",
            nullable=False,
            checks=Check.in_range(1, 22),
            description="Race classification position at the end of lap N.",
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
    coerce=True,
)
