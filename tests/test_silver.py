import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "processing"))
import silver  # noqa: E402


def test_relais_fantome_est_ecarte():
    # Le relais 2 garde la même gomme et dure 1 tour : c'est un relais fantôme.
    stints = pd.DataFrame({
        "session_key": [1, 1, 1], "driver_number": [44] * 3, "stint_number": [1, 2, 3],
        "lap_start": [1, 20, 21], "lap_end": [19, 20, 50], "compound": ["MEDIUM", "MEDIUM", "HARD"]})
    relais = silver.trouver_relais(stints)
    assert list(relais["stint_number"]) == [1, 2]
    assert list(relais["debut_relais"]) == [1, 21]


def test_arret_trop_long_et_tour_1_sont_ecartes():
    relais = pd.DataFrame({"session_key": [1, 1, 1], "driver_number": [44] * 3, "debut_relais": [1, 15, 30],
                           "stint_number": [1, 2, 3], "compound": ["MEDIUM", "HARD", "SOFT"],
                           "tyre_age_at_start": [0, 0, 0]})
    pit = pd.DataFrame({"session_key": [1, 1, 1], "driver_number": [44] * 3, "lap_number": [14, 29, 1],
                        "pit_duration": [22.0, 2100.0, 20.0]})
    arrets = silver.trouver_arrets(pit, relais).set_index("lap_number")
    assert arrets.loc[14, "raison_rejet"] == ""
    assert "trop long" in arrets.loc[29, "raison_rejet"]
    assert arrets.loc[1, "raison_rejet"] == "arrêt au tour 1"


def test_arret_manquant_retrouve_avec_tour_de_sortie():
    # Un relais commence au tour 11, pit.json ne contient aucun arrêt, laps.json montre une sortie au tour 12.
    relais = pd.DataFrame({"session_key": [1, 1], "driver_number": [1, 1], "debut_relais": [1, 11],
                           "stint_number": [1, 2], "compound": ["MEDIUM", "HARD"], "tyre_age_at_start": [0, 0]})
    arrets = pd.DataFrame({"session_key": [1], "driver_number": [1], "lap_number": [46],
                           "colle": [False], "raison_rejet": ["pas un vrai changement de relais"]})
    tours = pd.DataFrame({"session_key": [1, 1], "driver_number": [1, 1], "lap_number": [11, 12],
                          "is_pit_out_lap": [False, True]})
    resultat = silver.retrouver_arrets_manquants(arrets, relais, tours)
    nouveau = resultat[resultat["lap_number"] == 11].iloc[0]
    assert nouveau["raison_rejet"] == ""


def test_drapeau_rouge_annonce_par_message():
    tours = pd.DataFrame({
        "date_start": pd.to_datetime(["2026-01-01T10:00:00Z", "2026-01-01T10:10:00Z"], utc=True),
        "date_fin": pd.to_datetime(["2026-01-01T10:05:00Z", "2026-01-01T10:15:00Z"], utc=True)})
    rc = pd.DataFrame({
        "date": ["2026-01-01T10:01:00+00:00", "2026-01-01T10:06:00+00:00"],
        "category": ["Other", "Flag"], "flag": [None, "GREEN"], "scope": [None, "Track"], "sector": [None, None],
        "message": ["RED FLAG - RACE SUSPENDED", "GREEN LIGHT"]})
    resultat = silver.ajouter_track_status(tours, rc)
    assert list(resultat["track_status"]) == ["RED", "GREEN"]


def test_pilote_double_a_un_ecart_vide_et_pas_de_doublon_de_position():
    debut = pd.Timestamp("2026-01-01T10:00:00Z")
    tours = pd.DataFrame({
        "driver_number": [1, 2], "lap_number": [10, 10], "lap_duration_sec": [90.0, 90.0],
        "date_fin": [debut + pd.Timedelta(seconds=900), debut + pd.Timedelta(seconds=1000)]})
    resultat = silver.ajouter_classement(tours).set_index("driver_number")
    assert resultat.loc[1, "position"] == 1 and resultat.loc[2, "position"] == 2
    assert pd.isna(resultat.loc[2, "gap_to_leader"])      # 100 s > un tour du leader : doublé
    assert resultat.loc[1, "gap_to_leader"] == 0
