"""Gold : lap_state.csv (Silver) -> features_matrix (une ligne par pilote et par tour).

Utilisation :
    python features.py 2026

Lit  <PITWALL_DATA_DIR>/silver/openf1/<annee>/lap_state.csv
Ecrit <PITWALL_DATA_DIR>/gold/openf1/<annee>/features_matrix.csv

Regle d'or : une feature du tour N n'utilise que des informations connues a la fin du tour N
(jamais le futur). Seuls les labels regardent le futur, et ils sont dans une fonction a part.
Les fonctions `add_*` sont les memes pour l'entrainement (batch) et pour le replay : pas de
decalage entre les deux.
"""
import os
import sys
from pathlib import Path

import pandas as pd

KEYS = ["session_key", "driver_number", "lap_number"]
DRIVER = ["session_key", "driver_number"]

# Course gardee de cote : le modele ne la voit jamais a l'entrainement (Las Vegas 2026).
INFERENCE_SESSIONS = [11420]

# Colonnes que le modele a le droit de lire (pas d'identifiants, pas de season, pas de labels).
FEATURES = [
    "is_pit_out_lap", "stint_number", "compound", "lap_number_stint", "pit_stops_so_far",
    "track_status", "rainfall", "track_temperature", "air_temperature", "humidity", "pressure",
    "wind_speed", "wind_direction", "team_radio", "position", "gap_to_leader", "gap_to_ahead",
    "started_raining", "stopped_raining", "lap_speed_variation", "lap_delta_to_stint_best",
    "race_completed_pct", "laps_remaining", "total_tyre_age", "tyre_age_compound", "lap_delta_to_ahead",
]
LABELS = ["stop_k1", "stop_k2", "stop_k3"]


# ---------------------------------------------------------------------------
# 1. Features simples (calculees avec le tour N seulement)
# ---------------------------------------------------------------------------
def add_simple_features(df):
    # lap_number_stint = nombre de tours faits sur le train de pneus actuel (1 au premier tour)
    df["lap_number_stint"] = df["tyre_age_laps"] - df["tyre_age_at_start"]
    # age total du pneu = age a la pose + tours faits dessus
    df["total_tyre_age"] = df["tyre_age_at_start"] + df["lap_number_stint"]
    # avancement de la course (total_laps = nombre de tours PREVUS, connu avant le depart)
    df["race_completed_pct"] = df["lap_number"] / df["total_laps"] * 100
    # tours restants (si total_laps est inconnu, laps_remaining et race_completed_pct restent vides)
    df["laps_remaining"] = df["total_laps"] - df["lap_number"]
    return df


# ---------------------------------------------------------------------------
# 2. Pluie : comparaison avec le tour precedent du meme pilote
# ---------------------------------------------------------------------------
def add_rain_features(df):
    df = df.sort_values(KEYS)
    before = df.groupby(DRIVER)["rainfall"].shift(1)
    df["started_raining"] = (df["rainfall"] == True) & (before == False)    # noqa: E712
    df["stopped_raining"] = (df["rainfall"] == False) & (before == True)    # noqa: E712
    return df


# ---------------------------------------------------------------------------
# 3. Rythme sur le relais (stint) en cours. Vide tant que le relais a 5 tours ou moins.
# ---------------------------------------------------------------------------
def add_pace_features(df):
    df = df.sort_values(KEYS)
    by_stint = df.groupby(DRIVER + ["stint_number"])["lap_duration_sec"]

    # lap_speed_variation : moyenne des 3 derniers tours (N-2, N-1, N)
    # moins la meme moyenne deux tours plus tot (N-4, N-3, N-2). Il faut donc 5 tours dans le relais.
    average_3_laps = by_stint.transform(lambda laps: laps.rolling(3).mean())
    average_2_laps_ago = average_3_laps.groupby([df["session_key"], df["driver_number"], df["stint_number"]]).shift(2)
    df["lap_speed_variation"] = average_3_laps - average_2_laps_ago

    # lap_delta_to_stint_best : meilleur temps du relais JUSQU'A ce tour (cummin), jamais le futur
    best_so_far = by_stint.cummin()
    df["lap_delta_to_stint_best"] = df["lap_duration_sec"] - best_so_far

    too_early = df["lap_number_stint"] <= 5
    df.loc[too_early, ["lap_speed_variation", "lap_delta_to_stint_best"]] = float("nan")
    return df


# ---------------------------------------------------------------------------
# 4. Rythme par rapport a la voiture devant (meme tour, position - 1)
# ---------------------------------------------------------------------------
def add_delta_to_ahead(df):
    ahead = df[["session_key", "lap_number", "position", "lap_duration_sec"]].copy()
    ahead["position"] = ahead["position"] + 1          # la voiture P3 devient "celle devant" de P4
    ahead = ahead.rename(columns={"lap_duration_sec": "ahead_lap_duration"})
    df = df.merge(ahead, on=["session_key", "lap_number", "position"], how="left")
    df["lap_delta_to_ahead"] = df["lap_duration_sec"] - df["ahead_lap_duration"]   # vide pour P1
    return df.drop(columns="ahead_lap_duration")


# ---------------------------------------------------------------------------
# 5. Age du pneu compare a l'age habituel d'arret, calcule avec les COURSES PRECEDENTES seulement
# ---------------------------------------------------------------------------
def add_tyre_age_compound(df):
    stops = df[df["is_pit_lap"] & df["compound"].notna()]
    df["tyre_age_compound"] = float("nan")
    for session, date in df.groupby("session_key")["race_date"].first().items():
        earlier = stops[stops["race_date"] < date]                  # strictement avant cette course
        average_age = earlier.groupby("compound")["total_tyre_age"].mean()
        rows = df["session_key"] == session
        df.loc[rows, "tyre_age_compound"] = df.loc[rows, "total_tyre_age"] / df.loc[rows, "compound"].map(average_age)
    return df


# ---------------------------------------------------------------------------
# 6. Labels (les seuls a regarder le futur) : y aura-t-il un arret dans les k prochains tours ?
# ---------------------------------------------------------------------------
def add_labels(df):
    """stop_kK = y a-t-il un arret dans les K tours suivants (tours N+1 ... N+K) ?
    - 1 si un arret est confirme dans la fenetre (meme si la fenetre est incomplete)
    - 0 si TOUS les tours de la fenetre existent et aucun n'est un arret
    - vide (NaN) sinon (il manque un tour et aucun arret n'est confirme)
    On cherche les vrais numeros de tour (pas "la ligne d'apres") et on utilise toutes les lignes,
    meme celles sans info pneus : un tour d'arret sans pneus sert quand meme a etiqueter les tours d'avant."""
    for j in (1, 2, 3):
        future = df[KEYS + ["is_pit_lap"]].copy()
        future["lap_number"] = future["lap_number"] - j          # le tour N+j est rattache au tour N
        df = df.merge(future.rename(columns={"is_pit_lap": f"pit_in_{j}"}), on=KEYS, how="left")

    for k in (1, 2, 3):
        window = df[[f"pit_in_{j}" for j in range(1, k + 1)]]
        stop_found = (window == True).any(axis=1)                # noqa: E712
        all_laps_seen = window.notna().all(axis=1)
        df[f"stop_k{k}"] = float("nan")
        df.loc[all_laps_seen, f"stop_k{k}"] = 0.0
        df.loc[stop_found, f"stop_k{k}"] = 1.0
    return df.drop(columns=["pit_in_1", "pit_in_2", "pit_in_3"])


# ---------------------------------------------------------------------------
# 7. Split et date de course (pour le walk-forward)
# ---------------------------------------------------------------------------
def add_split(df):
    df["race_date"] = df.groupby("session_key")["date_start"].transform("min").dt.date
    df["split"] = "train"
    df.loc[df["session_key"].isin(INFERENCE_SESSIONS), "split"] = "inference"
    return df


# ---------------------------------------------------------------------------
# Tout assembler
# ---------------------------------------------------------------------------
def build_features(lap_state):
    """Silver -> Gold (toutes les courses du fichier)."""
    df = lap_state.copy()
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True)
    df = add_split(df)
    df = add_simple_features(df)
    df = add_rain_features(df)
    df = add_pace_features(df)
    df = add_tyre_age_compound(df)
    df = add_delta_to_ahead(df)
    df = add_labels(df)
    # Entiers "nullables" (Int64) : 0 ou 1 au lieu de 0.0 ou 1.0, et les valeurs vides restent vides
    for column in LABELS + ["stint_number", "lap_number_stint", "total_tyre_age", "laps_remaining"]:
        df[column] = df[column].astype("Int64")
    columns = KEYS + ["season", "race_date", "split"] + FEATURES + LABELS
    return df[columns].sort_values(KEYS).reset_index(drop=True)


def main(year):
    root = Path(os.environ.get("PITWALL_DATA_DIR", "data"))
    silver_file = root / "silver" / "openf1" / str(year) / "lap_state.csv"
    gold_folder = root / "gold" / "openf1" / str(year)
    gold_folder.mkdir(parents=True, exist_ok=True)

    features = build_features(pd.read_csv(silver_file))

    features.to_csv(gold_folder / "features_matrix.csv", index=False)
    print(len(features), "lignes ecrites dans", gold_folder)
    print(features.groupby("split").size())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
