"""Silver OpenF1 : Bronze (JSON) -> lap_state.csv (une ligne par pilote et par tour).

Usage :
    python silver.py 2026

Les données sont lues dans <PITWALL_DATA_DIR>/bronze/openf1/<annee>/<course>/*.json
et écrites dans        <PITWALL_DATA_DIR>/silver/openf1/<annee>/ :
    lap_state.csv, pit_rejected.csv, quality_report_<annee>.csv
PITWALL_DATA_DIR vaut "data" par défaut.
"""
import os
import sys
from pathlib import Path

import pandas as pd

CLES = ["session_key", "driver_number", "lap_number"]    # une ligne = un pilote sur un tour
PILOTE = ["session_key", "driver_number"]
PIT_MAX_SEC = 60                                          # arrêt plus long = drapeau rouge
METEO = ["rainfall", "track_temperature", "air_temperature", "humidity", "pressure", "wind_speed", "wind_direction"]
COLONNES = ["course", "season", "session_key", "driver_number", "lap_number", "date_start", "lap_duration_sec",
            "total_laps", "is_pit_out_lap", "stint_number", "compound", "tyre_age_laps", "tyre_age_at_start",
            "pit_stops_so_far", "track_status"] + METEO + ["team_radio", "is_pit_lap", "position",
            "gap_to_leader", "gap_to_ahead", "gap_to_behind"]

# Statut connu des courses (les autres = "ok")
STATUTS_PAR_ANNEE = {
    "2026": {
        "11299_monaco-grand-prix":      "special_regime : drapeau rouge en fin de course, arrêts > 60 s écartés",
        "11353_dutch-grand-prix":       "special_regime : drapeau rouge, arrêts > 60 s écartés",
        "11361_italian-grand-prix":     "special_regime : drapeau rouge au tour 3, arrêts > 60 s écartés",
        "11404_mexico-city-grand-prix": "special_regime : drapeau rouge, arrêts > 60 s écartés",
        "11234_australian-grand-prix":  "ok : pit.json incohérent, 14 arrêts retrouvés via laps.json",
    },
}


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------
def lire(dossier, fichier):
    """Lit un JSON du Bronze. Fichier absent = tableau vide."""
    chemin = Path(dossier) / fichier
    return pd.read_json(chemin) if chemin.exists() else pd.DataFrame()


def en_date(colonne):
    return pd.to_datetime(colonne, utc=True, format="ISO8601").astype("datetime64[ns, UTC]")


# ---------------------------------------------------------------------------
# 1. Tours
# ---------------------------------------------------------------------------
def preparer_tours(laps, annee):
    """Une ligne par tour terminé, avec date_fin (début + durée, sinon début du tour suivant)."""
    laps = laps.drop_duplicates(CLES)
    tours = laps[CLES + ["date_start", "lap_duration", "is_pit_out_lap"]].copy()
    tours["is_pit_out_lap"] = tours["is_pit_out_lap"].fillna(False).astype(bool)
    tours["date_start"] = en_date(tours["date_start"])
    tours = tours.rename(columns={"lap_duration": "lap_duration_sec"}).astype({k: "int64" for k in CLES})
    tours = tours.sort_values(CLES)
    fin = tours["date_start"] + pd.to_timedelta(tours["lap_duration_sec"], unit="s")
    tours["date_fin"] = fin.fillna(tours.groupby(PILOTE)["date_start"].shift(-1))
    tours = tours[tours["date_fin"].notna()].reset_index(drop=True)
    tours["season"] = int(annee)
    tours["total_laps"] = tours["lap_number"].max()
    return tours


# ---------------------------------------------------------------------------
# 2. Relais
# ---------------------------------------------------------------------------
def trouver_relais(stints):
    """Garde les vrais relais : on enlève les relais « fantômes » (gomme inchangée et relais de moins de 3 tours)."""
    stints = stints[stints["lap_start"] <= stints["lap_end"]].sort_values(PILOTE + ["lap_start"]).copy()
    if "tyre_age_at_start" not in stints.columns:
        stints["tyre_age_at_start"] = 0
    stints["duree"] = stints["lap_end"] - stints["lap_start"] + 1
    gomme_avant = stints.groupby(PILOTE)["compound"].shift(1)
    duree_avant = stints.groupby(PILOTE)["duree"].shift(1)
    vrai = gomme_avant.isna() | (stints["compound"] != gomme_avant) | ((duree_avant >= 3) & (stints["duree"] >= 3))
    relais = stints[vrai].copy()
    relais["stint_number"] = relais.groupby(PILOTE).cumcount() + 1
    relais["debut_relais"] = relais["lap_start"].astype("int64")
    return relais[PILOTE + ["debut_relais", "stint_number", "compound", "tyre_age_at_start"]]


def ajouter_relais(tours, relais):
    """Relais en cours sur chaque tour = dernier relais commencé avant ce tour."""
    tours = pd.merge_asof(tours.sort_values("lap_number"), relais.sort_values("debut_relais"),
                          left_on="lap_number", right_on="debut_relais", by=PILOTE)
    tours["tyre_age_laps"] = tours["lap_number"] - tours["debut_relais"] + 1
    return tours.drop(columns="debut_relais").sort_values(CLES).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Arrêts aux stands
# ---------------------------------------------------------------------------
def trouver_arrets(pit, relais):
    """Un arrêt de pit.json est vrai s'il correspond au début d'un vrai relais.
    Sinon il est écarté, avec la raison dans la colonne raison_rejet."""
    arrets = pit.drop_duplicates(CLES).copy()
    debuts = relais[relais["stint_number"] > 1]
    m = arrets.merge(debuts, on=PILOTE, how="left")
    m["colle"] = (m["debut_relais"] - m["lap_number"]).isin([0, 1])   # arrêt au tour de début ou juste avant
    arrets = arrets.join(m.groupby(CLES)["colle"].any(), on=CLES)
    duree = arrets["pit_duration"] if "pit_duration" in arrets else arrets["lane_duration"]
    arrets["raison_rejet"] = ""
    arrets.loc[~arrets["colle"], "raison_rejet"] = "pas un vrai changement de relais"
    arrets.loc[duree > PIT_MAX_SEC, "raison_rejet"] = "arrêt trop long (drapeau rouge ?)"
    arrets.loc[arrets["lap_number"] == 1, "raison_rejet"] = "arrêt au tour 1"
    return arrets


def retrouver_arrets_manquants(arrets, relais, tours):
    """pit.json est parfois faux ou incomplet. Si un vrai relais n'a aucun arrêt (au tour de début ou juste
    avant), on le confirme avec laps.json : le tour de sortie des stands (is_pit_out_lap)."""
    debuts = relais[relais["stint_number"] > 1]
    sorties = tours[tours["is_pit_out_lap"]]
    nouveaux = []
    for _, r in debuts.iterrows():
        ses, pil, debut = r["session_key"], r["driver_number"], r["debut_relais"]
        pits = arrets[(arrets["session_key"] == ses) & (arrets["driver_number"] == pil)]
        if (debut - pits["lap_number"]).isin([0, 1]).any():
            continue
        s = sorties[(sorties["driver_number"] == pil) & sorties["lap_number"].isin([debut, debut + 1])]
        if len(s):
            tour_arret = int(s["lap_number"].min()) - 1
            nouveaux.append({"session_key": ses, "driver_number": pil, "lap_number": tour_arret, "colle": True,
                             "raison_rejet": "arrêt au tour 1" if tour_arret == 1 else ""})
    if nouveaux:
        print(f"   {len(nouveaux)} arrêt(s) retrouvé(s) via laps.json (absents de pit.json)")
        arrets = pd.concat([arrets, pd.DataFrame(nouveaux)], ignore_index=True)
    return arrets


def ajouter_arrets(tours, arrets):
    """is_pit_lap = vrai arrêt sur ce tour. pit_stops_so_far = nombre de vrais arrêts faits jusque-là."""
    vrais = arrets[arrets["raison_rejet"] == ""][CLES].drop_duplicates().assign(is_pit_lap=True)
    tours = tours.merge(vrais, on=CLES, how="left").sort_values(CLES)
    tours["is_pit_lap"] = tours["is_pit_lap"].fillna(False).astype(bool)
    tours["pit_stops_so_far"] = tours.groupby(PILOTE)["is_pit_lap"].cumsum()
    return tours.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. État de la piste : GREEN < YELLOW < VSC < SC < RED
# ---------------------------------------------------------------------------
def fenetres(debuts, fins, verts, fin_course):
    """(début, fin) de chaque neutralisation. Sans message de fin : jusqu'au prochain feu vert."""
    liste = []
    for d in debuts:
        f = next((x for x in fins if x > d), None)
        if f is None:
            f = next((x for x in verts if x > d), fin_course)
            print("   ATTENTION : neutralisation sans message de fin à", d)
        liste.append((d, f))
    return liste


def ajouter_track_status(tours, rc):
    tours["track_status"] = "GREEN"
    if rc.empty:
        return tours
    rc = rc.copy()
    rc["date"] = en_date(rc["date"])
    rc["message"] = rc["message"].fillna("")
    rc = rc.sort_values("date")
    fin_course = rc["date"].max()
    verts = rc[(rc["category"] == "Flag") & (rc["scope"] == "Track") & rc["flag"].isin(["GREEN", "CLEAR"])]["date"].tolist()
    voiture = rc[rc["category"] == "SafetyCar"]

    def messages(textes):
        return voiture[voiture["message"].isin(textes)]["date"].tolist()

    jaunes = []                                          # drapeau jaune d'un secteur, jusqu'à son CLEAR
    for _, evenements in rc[(rc["category"] == "Flag") & (rc["scope"] == "Sector")].groupby("sector"):
        debut = None
        for date, flag in zip(evenements["date"], evenements["flag"]):
            if flag in ("YELLOW", "DOUBLE YELLOW") and debut is None:
                debut = date
            elif flag == "CLEAR" and debut is not None:
                jaunes.append((debut, date))
                debut = None
        if debut is not None:
            jaunes.append((debut, fin_course))

    rouges = rc[(rc["flag"] == "RED") | rc["message"].str.upper().str.startswith("RED FLAG")]["date"].tolist()
    vsc = fenetres(messages(["VIRTUAL SAFETY CAR DEPLOYED", "VSC DEPLOYED"]),
                   messages(["VIRTUAL SAFETY CAR ENDING", "VSC ENDING"]), verts, fin_course)
    sc = fenetres(messages(["SAFETY CAR DEPLOYED"]), messages(["SAFETY CAR IN THIS LAP"]), verts, fin_course)
    rouge = fenetres(rouges, verts, verts, fin_course)

    for statut, liste in [("YELLOW", jaunes), ("VSC", vsc), ("SC", sc), ("RED", rouge)]:   # le dernier écrase
        for debut, fin in liste:
            dans_la_fenetre = (tours["date_fin"] >= debut) & (tours["date_start"] <= fin)
            tours.loc[dans_la_fenetre, "track_status"] = statut
    return tours


# ---------------------------------------------------------------------------
# 5. Météo, 6. Radio
# ---------------------------------------------------------------------------
def ajouter_meteo(tours, meteo):
    """Dernière mesure météo connue à la fin du tour (10 min maximum d'ancienneté)."""
    if meteo.empty:
        for c in METEO:
            tours[c] = float("nan")
    else:
        meteo = meteo.copy()
        meteo["date"] = en_date(meteo["date"])
        meteo = meteo.reindex(columns=["date"] + METEO).sort_values("date")
        tours = pd.merge_asof(tours.sort_values("date_fin"), meteo, left_on="date_fin", right_on="date",
                              direction="backward", tolerance=pd.Timedelta("10min")).drop(columns="date")
        tours = tours.sort_values(CLES).reset_index(drop=True)
    tours["rainfall"] = tours["rainfall"].fillna(0) > 0
    tours["wind_direction"] = tours["wind_direction"] % 360
    return tours


def ajouter_radio(tours, radio):
    """team_radio = le pilote a eu au moins un message radio pendant le tour."""
    tours["team_radio"] = False
    if radio.empty:
        return tours
    radio = radio.copy()
    radio["date"] = en_date(radio["date"])
    for pilote, tp in tours.groupby("driver_number"):
        msgs = radio[radio["driver_number"] == pilote]["date"]
        tours.loc[tp.index, "team_radio"] = [((msgs >= d) & (msgs < f)).any()
                                             for d, f in zip(tp["date_start"], tp["date_fin"])]
    return tours


# ---------------------------------------------------------------------------
# 7. Position et écarts (en ms)
# ---------------------------------------------------------------------------
def ajouter_classement(tours):
    """Ordre d'arrivée sur la ligne à chaque tour. gap_to_leader est vide pour un pilote doublé."""
    tours = tours.copy()
    tours["fin_sec"] = (tours["date_fin"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    tours = tours.sort_values(["lap_number", "fin_sec"])
    par_tour = tours.groupby("lap_number")["fin_sec"]
    tours["position"] = par_tour.rank(method="first").astype("Int64")
    tours["gap_to_leader"] = (tours["fin_sec"] - par_tour.transform("min")) * 1000
    tours["gap_to_ahead"] = par_tour.diff() * 1000
    tours["gap_to_behind"] = (par_tour.shift(-1) - tours["fin_sec"]) * 1000
    tour_leader = tours[tours["position"] == 1].set_index("lap_number")["lap_duration_sec"]
    double = tours["gap_to_leader"] > tours["lap_number"].map(tour_leader) * 1000
    tours.loc[double, "gap_to_leader"] = float("nan")
    return tours.drop(columns="fin_sec")


# ---------------------------------------------------------------------------
# Une course, puis une année
# ---------------------------------------------------------------------------
def traiter_course(dossier, annee):
    """Bronze -> lap_state d'une course. Renvoie (lap_state, arrets)."""
    dossier = Path(dossier)
    tours = preparer_tours(lire(dossier, "laps.json"), annee)

    relais = trouver_relais(lire(dossier, "stints.json"))
    tours = ajouter_relais(tours, relais)

    arrets = trouver_arrets(lire(dossier, "pit.json"), relais)
    arrets = retrouver_arrets_manquants(arrets, relais, tours)
    arrets["est_vrai_arret"] = arrets["raison_rejet"] == ""
    tours = ajouter_arrets(tours, arrets)

    tours = ajouter_track_status(tours, lire(dossier, "race_control.json"))
    tours = ajouter_meteo(tours, lire(dossier, "weather.json"))
    tours = ajouter_radio(tours, lire(dossier, "team_radio.json"))
    tours = ajouter_classement(tours)

    tours["tyre_age_at_start"] = tours["tyre_age_at_start"].fillna(0).astype("int64")
    tours["stint_number"] = tours["stint_number"].astype("Int64")
    tours["tyre_age_laps"] = tours["tyre_age_laps"].astype("Int64")
    tours["course"] = dossier.name
    return tours[COLONNES].sort_values(CLES).reset_index(drop=True), arrets


def main(annee):
    racine = Path(os.environ.get("PITWALL_DATA_DIR", "data"))
    bronze = racine / "bronze" / "openf1" / annee
    silver = racine / "silver" / "openf1" / annee
    silver.mkdir(parents=True, exist_ok=True)
    statuts = STATUTS_PAR_ANNEE.get(annee, {})
    courses = sorted(p for p in bronze.iterdir() if p.is_dir())
    print(len(courses), "courses dans", bronze)

    rapport, tous_les_tours, tous_les_rejets = [], [], []
    for dossier in courses:
        course = dossier.name
        statut = statuts.get(course, "ok")
        try:
            lap_state, arrets = traiter_course(dossier, annee)
        except Exception as erreur:
            print("ERREUR", course, erreur)
            rapport.append({"course": course, "statut": f"erreur : {erreur}"})
            continue
        n_pilotes = lap_state["driver_number"].nunique()
        n_arrets = int(lap_state["is_pit_lap"].sum())
        rapport.append({
            "course": course, "pilotes": n_pilotes, "tours": len(lap_state), "arrets_bruts": len(arrets),
            "vrais_arrets": n_arrets, "vrais_par_pilote": round(n_arrets / n_pilotes, 2),
            "tours_neutralises": int(lap_state["track_status"].isin(["SC", "VSC"]).sum()),
            "tours_rouges": int((lap_state["track_status"] == "RED").sum()),
            "tours_sans_meteo": int(lap_state["air_temperature"].isna().sum()),
            "statut": statut})
        if statut.startswith("truncated"):
            continue
        tous_les_tours.append(lap_state)
        tous_les_rejets.append(arrets[~arrets["est_vrai_arret"]].drop(columns=["est_vrai_arret", "colle"])
                               .assign(course=course))

    pd.concat(tous_les_tours, ignore_index=True).to_csv(silver / "lap_state.csv", index=False)
    pd.concat(tous_les_rejets, ignore_index=True).to_csv(silver / "pit_rejected.csv", index=False)
    rapport = pd.DataFrame(rapport)
    rapport.to_csv(silver / f"quality_report_{annee}.csv", index=False)
    print(rapport.to_string(index=False))
    print("\nÉcrit dans", silver)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026")
