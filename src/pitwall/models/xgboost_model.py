"""XGBoost pour prédire un arrêt aux stands dans les 2 prochains tours (label stop_k2).

Usage avec le backtest de l'équipe :
    from models.xgboost_model import predire_xgboost
    run_backtest(gold_df, models={"baseline": regle_pneus, "xgboost": predire_xgboost}, ...)

predire_xgboost(train_df, test_df) rend UNE probabilité calibrée par ligne de test_df.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

LABEL = "stop_k2"

# Colonnes du Gold que le modèle a le droit de lire (liste FEATURES de features.py)
FEATURES = [
    "is_pit_out_lap", "stint_number", "compound", "lap_number_stint", "pit_stops_so_far",
    "track_status", "rainfall", "track_temperature", "air_temperature", "humidity", "pressure",
    "wind_speed", "wind_direction", "team_radio", "position", "gap_to_leader", "gap_to_ahead",
    "started_raining", "stopped_raining", "lap_speed_variation", "lap_delta_to_stint_best",
    "race_completed_pct", "laps_remaining", "total_tyre_age", "tyre_age_compound", "lap_delta_to_ahead",
]
# Retirées : fuite possible (pit_stops_so_far) ou colonnes qui identifient la course (météo)
A_RETIRER = ["pit_stops_so_far", "pressure", "humidity", "wind_speed", "wind_direction"]

# Valeurs possibles des colonnes texte (fixées à l'avance : mêmes colonnes dans tous les plis)
VALEURS = {
    "compound": ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"],
    "track_status": ["GREEN", "YELLOW", "SC", "VSC", "RED"],
}


def liste_colonnes():
    """Les colonnes lues par le modèle, dans un ordre fixe (29 colonnes)."""
    colonnes = []
    for c in FEATURES:
        if c in A_RETIRER:
            continue
        if c in VALEURS:
            colonnes += [f"{c}_{v}" for v in VALEURS[c]]
        else:
            colonnes.append(c)
    return colonnes


COLONNES = liste_colonnes()


def preparer(d):
    """Copie du Gold avec les colonnes texte en 0/1 et les vrai/faux en 0/1."""
    d = d.copy()
    for c, valeurs in VALEURS.items():
        for v in valeurs:
            d[f"{c}_{v}"] = (d[c] == v).astype(int)
    for c in COLONNES:
        if d[c].dtype == bool:
            d[c] = d[c].astype(int)
    return d


def creer_modele(y_train):
    # y_train sert seulement à compter les arrêts (positifs) et les non-arrêts (négatifs)
    positifs = max(int(np.sum(y_train)), 1)
    negatifs = len(y_train) - positifs
    return XGBClassifier(
        n_estimators=150, max_depth=2, min_child_weight=20, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        scale_pos_weight=negatifs / positifs,
        eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=42,
    )


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predire_xgboost(train_df, test_df, label=LABEL):
    """Entraîne sur train_df, rend les probabilités calibrées pour chaque ligne de test_df."""
    train = preparer(train_df)
    train = train[train[label].notna()]           # on n'entraîne que sur les tours avec réponse
    test = preparer(test_df)

    # courses d'entraînement, de la plus ancienne à la plus récente
    ordre = (train[["session_key", "race_date"]].drop_duplicates()
             .sort_values("race_date")["session_key"].tolist())

    def lignes(liste):
        return pd.concat([train[train["session_key"] == c] for c in liste])

    # prédictions honnêtes sur les 3 dernières courses d'entraînement -> calibration
    y_val, p_val = [], []
    for j in range(max(2, len(ordre) - 3), len(ordre)):
        avant, course_val = lignes(ordre[:j]), lignes([ordre[j]])
        modele = creer_modele(avant[label].astype(int).values)
        modele.fit(avant[COLONNES], avant[label].astype(int))
        p_val.append(modele.predict_proba(course_val[COLONNES])[:, 1])
        y_val.append(course_val[label].astype(int).values)
    y_val, p_val = np.concatenate(y_val), np.concatenate(p_val)
    calibration = LogisticRegression(C=1e6).fit(logit(p_val), y_val)   # Platt

    # le vrai modèle, puis les probabilités calibrées sur la course de test
    modele = creer_modele(train[label].astype(int).values)
    modele.fit(train[COLONNES], train[label].astype(int))
    p_test = modele.predict_proba(test[COLONNES])[:, 1]
    return calibration.predict_proba(logit(p_test))[:, 1]
