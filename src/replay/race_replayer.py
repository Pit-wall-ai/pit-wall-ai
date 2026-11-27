import time
from typing import Iterator
import pandas as pd
import pandera.pandas as pa

class RaceReplayer:
    def __init__(
        self,
        silver_df: pd.DataFrame,
        session_key: int,
        schema: pa.DataFrameSchema,
        speed_factor: float = 10.0,
    ):
        self.session_key = session_key
        self.schema = schema
        self.speed_factor = speed_factor

        # Select the race and sort its rows by lap and position.
        race_df = silver_df[silver_df["session_key"] == session_key].copy()
        self.race_df = race_df.sort_values(["lap_number", "position"]).reset_index(drop=True)
        self.max_lap = int(self.race_df["lap_number"].max())

    def stream_laps(self) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
        """Yield each lap number, grid state and cumulative history.

        The grid state follows the lap_state schema. Gold uses the cumulative
        history to compute rolling features through the current lap.
        """
        for current_lap in range(1, self.max_lap + 1):
            # Keep only data available by the end of the current lap.
            history_up_to_n = self.race_df[self.race_df["lap_number"] <= current_lap].copy()
            current_lap_state = history_up_to_n[history_up_to_n["lap_number"] == current_lap].copy()

            # Validate the current lap against the lap_state schema.
            self.schema.validate(current_lap_state)

            yield current_lap, current_lap_state, history_up_to_n

            # Apply the playback delay between laps.
            if current_lap < self.max_lap and self.speed_factor > 0:
                leader_lap_times = current_lap_state.loc[current_lap_state["position"] == 1, "lap_duration_sec"]
                leader_lap_time = leader_lap_times.iloc[0] if not leader_lap_times.empty else 90.0 # Fake lap time duration
                lap_duration = float(leader_lap_time) if pd.notna(leader_lap_time) else 90.0

                time.sleep(lap_duration / self.speed_factor)
