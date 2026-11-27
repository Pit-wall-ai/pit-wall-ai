"""Unit and parity tests for the RaceReplayer module (Task B5)."""

from datetime import datetime, timedelta, timezone
import pandas as pd
import pandera.errors as pa_errors
import pytest

from src.processing.schema_lap_state import lap_state_schema
from src.replay.race_replayer import RaceReplayer


def _make_sample_silver_df(session_key: int = 9662, total_laps: int = 5) -> pd.DataFrame:
    """Build a synthetic, valid Silver `lap_state` DataFrame for two drivers over N laps."""
    base_time = datetime(2026, 11, 29, 17, 0, 0, tzinfo=timezone.utc)
    rows = []

    for lap in range(1, total_laps + 1):
        lap_start = base_time + timedelta(seconds=(lap - 1) * 90)
        for pos, driver_num in enumerate([16, 4], start=1):
            gap_ahead = None if pos == 1 else 1.2 + 0.1 * lap
            gap_leader = 0.0 if pos == 1 else gap_ahead
            rows.append(
                {
                    "season": 2026,
                    "session_key": session_key,
                    "driver_number": driver_num,
                    "lap_number": lap,
                    "date_start": lap_start + timedelta(seconds=0.0 if pos == 1 else gap_leader),
                    "lap_duration_sec": None if lap == 1 else 89.5 + (0.2 * lap),
                    "total_laps": total_laps,
                    "is_pit_out_lap": False,
                    "stint_number": 1,
                    "compound": "MEDIUM",
                    "lap_number_stint": lap,
                    "tyre_age_at_start": 0,
                    "pit_stops_so_far": 0,
                    "track_status": "GREEN",
                    "rainfall": False,
                    "track_temperature": 31.5,
                    "air_temperature": 24.0,
                    "humidity": 55.0,
                    "pressure": 1012.0,
                    "wind_speed": 3.2,
                    "wind_direction": 180.0,
                    "team_radio": (lap == 3 and driver_num == 16),
                    "is_pit_lap": False,
                    "position": pos,
                    "gap_to_leader": gap_leader,
                    "gap_to_ahead": gap_ahead,
                }
            )
    df = pd.DataFrame(rows)
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True).astype("datetime64[ns, UTC]")
    bool_cols = ["is_pit_out_lap", "rainfall", "team_radio", "is_pit_lap"]
    for col in bool_cols:
        df[col] = df[col].astype("boolean")
    return df

def test_replayer_chronological_order_and_no_future_leakage():
    """Verify laps are emitted in strict chronological order with no future rows."""
    silver_df = _make_sample_silver_df(session_key=9662, total_laps=5)
    # Shuffle input rows intentionally to verify replayer sorting
    shuffled_df = silver_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    replayer = RaceReplayer(
        silver_df=shuffled_df,
        session_key=9662,
        schema=lap_state_schema,
        speed_factor=0,
    )

    emitted_laps = []
    for lap_num, current_state, history_up_to_n in replayer.stream_laps():
        emitted_laps.append(lap_num)

        # Current state must only contain rows for `lap_num`
        assert (current_state["lap_number"] == lap_num).all()
        assert list(current_state["position"]) == [1, 2]

        # History must contain strictly laps 1..lap_num (zero future leakage)
        assert history_up_to_n["lap_number"].max() == lap_num
        assert len(history_up_to_n) == lap_num * 2

    assert emitted_laps == [1, 2, 3, 4, 5]


def test_replayer_contract_validation_fails_on_corrupted_data():
    """Verify Pandera contract raises SchemaError if a row violates `lap_state` rules."""
    silver_df = _make_sample_silver_df(session_key=9662, total_laps=3)
    # Inject invalid data: Total laps cannot be < to lap_number
    silver_df.loc[(silver_df["lap_number"] == 2) & (silver_df["position"] == 1), "total_laps"] = 1

    replayer = RaceReplayer(
        silver_df=silver_df,
        session_key=9662,
        schema=lap_state_schema,
        speed_factor=0,
    )

    stream = replayer.stream_laps()
    # Lap 1 is valid
    lap_1, _, _ = next(stream)
    assert lap_1 == 1

    # Lap 2 must fail schema validation
    with pytest.raises(pa_errors.SchemaError):
        next(stream)


def test_batch_vs_streaming_feature_parity():
    """
    Verify that computing rolling/stint features lap-by-lap in streaming
    produces identical results to computing them in a single batch pass.
    """
    silver_df = _make_sample_silver_df(session_key=9662, total_laps=5)

    def sample_shared_feature_fn(df: pd.DataFrame) -> pd.DataFrame:
        """Example causal feature calculation (only uses past/current rows up to N)."""
        out = df.sort_values(["driver_number", "lap_number"]).copy()
        out["total_tyre_age"] = out["tyre_age_at_start"] + out["lap_number_stint"]
        out["started_raining"] = (
            out["rainfall"]
            & (~out.groupby("driver_number")["rainfall"].shift(1, fill_value=False))
        )
        return out

    # 1. Batch computation over the entire race at once
    batch_gold = (
        sample_shared_feature_fn(silver_df)
        .sort_values(["lap_number", "position"])
        .reset_index(drop=True)
    )

    # 2. Streaming computation lap-by-lap via RaceReplayer
    replayer = RaceReplayer(
        silver_df=silver_df,
        session_key=9662,
        schema=lap_state_schema,
        speed_factor=0,
    )

    streamed_slices = []
    for lap_num, _, history_up_to_n in replayer.stream_laps():
        gold_up_to_n = sample_shared_feature_fn(history_up_to_n)
        current_lap_gold = gold_up_to_n[gold_up_to_n["lap_number"] == lap_num]
        streamed_slices.append(current_lap_gold)

    stream_gold = (
        pd.concat(streamed_slices, ignore_index=True)
        .sort_values(["lap_number", "position"])
        .reset_index(drop=True)
    )

    # Exact parity check (replace `sample_shared_feature_fn` with `build_features` once implemented)
    pd.testing.assert_frame_equal(batch_gold, stream_gold)
