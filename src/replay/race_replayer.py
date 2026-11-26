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

        # Filtrer la course et trier strictement par ordre chronologique
        race_df = silver_df[silver_df["session_key"] == session_key].copy()
        self.race_df = race_df.sort_values(["lap_number", "position"]).reset_index(drop=True)
        self.max_lap = int(self.race_df["lap_number"].max())

    def stream_laps(self) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
        """
        Émet à chaque tour N :
        - le numéro du tour N
        - l'état du plateau au tour N (conforme au contrat lap_state)
        - l'historique cumulé 1..N (nécessaire pour les fenêtres glissantes Gold)
        """
        for current_lap in range(1, self.max_lap + 1):
            # 1. Tranche strictement connue jusqu'à la fin du tour N (zéro fuite future)
            history_up_to_n = self.race_df[self.race_df["lap_number"] <= current_lap].copy()
            current_lap_state = history_up_to_n[history_up_to_n["lap_number"] == current_lap].copy()

            # 2. Validation contre le contrat lap_state
            self.schema.validate(current_lap_state)

            yield current_lap, current_lap_state, history_up_to_n

            # 3. Temporisation selon la vitesse réglable (sauf au dernier tour)
            if current_lap < self.max_lap and self.speed_factor > 0:
                leader_lap_times = current_lap_state.loc[current_lap_state["position"] == 1, "lap_duration_sec"]
                leader_lap_time = leader_lap_times.iloc[0] if not leader_lap_times.empty else 90.0 # Fake lap time duration
                lap_duration = float(leader_lap_time) if pd.notna(leader_lap_time) else 90.0

                time.sleep(lap_duration / self.speed_factor)
