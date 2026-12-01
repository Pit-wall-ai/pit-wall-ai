"""JSON contract for two-lap predictions from Gold features."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
DriverNumber = Annotated[int, Field(ge=1, le=99)]
TrackStatus = Literal["GREEN", "YELLOW", "SC", "VSC", "RED"]
Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]


class DriverFeatures(BaseModel):
    """Raw features available at the end of one driver's lap."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    driver_number: DriverNumber
    track_status: TrackStatus
    compound: Compound | None
    lap_number_stint: PositiveInt | None
    stint_number: PositiveInt | None
    total_tyre_age: NonNegativeInt | None
    laps_remaining: NonNegativeInt
    is_pit_out_lap: bool | None = None
    rainfall: bool | None = None
    team_radio: bool | None = None
    started_raining: bool | None = None
    stopped_raining: bool | None = None
    track_temperature: float | None = None
    air_temperature: float | None = None
    position: PositiveInt | None = None
    gap_to_leader: float | None = None
    gap_to_ahead: float | None = None
    lap_speed_variation: float | None = None
    lap_delta_to_stint_best: float | None = None
    race_completed_pct: Annotated[float, Field(ge=0)] | None = None
    tyre_age_compound: float | None = None
    lap_delta_to_ahead: float | None = None


class LapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    session_key: PositiveInt
    lap_number: PositiveInt
    drivers: Annotated[list[DriverFeatures], Field(min_length=1, max_length=99)]

    @model_validator(mode="after")
    def unique_drivers(self):
        if len({driver.driver_number for driver in self.drivers}) != len(self.drivers):
            raise ValueError("Each driver can appear only once per lap.")
        return self


class LapPrediction(BaseModel):
    session_key: PositiveInt
    lap_number: PositiveInt
    driver_number: DriverNumber
    probability: Annotated[float, Field(ge=0, le=1)] | None


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    horizon_laps: Literal[2] = 2
    predictions: list[LapPrediction]


class HealthResponse(BaseModel):
    status: Literal["ready", "unavailable"]
    model_name: str | None = None
    model_version: str | None = None
