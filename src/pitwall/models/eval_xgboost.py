"""Évalue XGBoost contre la règle des pneus, en walk-forward (version script du notebook simple).

Usage (depuis src/models/, ou avec PYTHONPATH=src) :
    python eval_xgboost.py --csv data/gold/openf1/2026/features_matrix.csv --nb-courses 20

Entraîne une fois par course testée (environ 1 à 2 minutes pour 20 courses).
Affiche : PR-AUC par course (calcul du notebook : toutes les lignes) et métriques du backtest de l'équipe.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

if __package__:
    from .backtest import run_backtest
    from .xgboost_model import LABEL, predire_xgboost
else:
    from models.backtest import run_backtest
    from models.xgboost_model import LABEL, predire_xgboost

SEUIL = 0.15   # seuil d'alerte provisoire, identique pour les deux modèles


def regle_pneus(train_df, test_df):
    """Repère : plus le pneu est usé par rapport à l'âge habituel d'un arrêt, plus l'arrêt est probable."""
    return np.clip(SEUIL * test_df["tyre_age_compound"].fillna(0).to_numpy(), 0, 1)


def main(csv, nb_courses=20, premiere_course_test=5):
    gold = pd.read_csv(csv, parse_dates=["race_date"])
    gold = gold[gold["split"] == "train"]                      # Las Vegas reste de côté
    courses = (gold[["session_key", "race_date"]].drop_duplicates()
               .sort_values("race_date")["session_key"].tolist())[:nb_courses]
    gold = gold[gold["session_key"].isin(courses)]
    print(len(courses), "courses,", len(gold), "lignes")

    # on garde les prédictions de chaque course pour pouvoir calculer deux types de PR-AUC
    memoire = {}

    def xgboost_memoire(train_df, test_df):
        cle = int(test_df["session_key"].iloc[0])
        if cle not in memoire:
            memoire[cle] = predire_xgboost(train_df, test_df)
        return memoire[cle]

    rapport = run_backtest(
        gold_df=gold,
        models={"baseline": regle_pneus, "xgboost": xgboost_memoire},
        target_season=2026,
        min_train_races=premiere_course_test - 1,
        threshold={"baseline": SEUIL, "xgboost": SEUIL},
        output_csv=None,
    )

    # PR-AUC "notebook" (toutes les lignes avec réponse connue, arrêts sous safety car inclus)
    lignes = []
    for i, session in enumerate(courses, start=1):
        if i < premiere_course_test:
            continue
        tours = gold[gold["session_key"] == session]
        ok = tours[LABEL].notna().to_numpy()
        y = tours.loc[ok, LABEL].astype(int)
        lignes.append({
            "course n°": i,
            "jamais d'arrêt": average_precision_score(y, np.zeros(len(y))),
            "règle usure pneus": average_precision_score(y, tours.loc[ok, "tyre_age_compound"].fillna(0)),
            "XGBoost": average_precision_score(y, memoire[session][ok]),
        })
    comparaison = pd.DataFrame(lignes).set_index("course n°")
    comparaison["écart"] = comparaison["XGBoost"] - comparaison["règle usure pneus"]

    print("\n== PR-AUC par course (calcul notebook) ==")
    print(comparaison.round(3))
    print("\nmoyenne :\n", comparaison.mean().round(3))
    print("écart-type :\n", comparaison.std().round(3))
    print("XGBoost devant sur", int((comparaison["écart"] > 0).sum()), "courses sur", len(comparaison))
    if len(comparaison) > 6:
        print("\nCourses 5 à 10 :", comparaison.loc[5:10, "écart"].mean().round(3),
              "| courses 11 à 20 :", comparaison.loc[11:20, "écart"].mean().round(3), "(écart XGBoost - règle)")

    print("\n== Backtest de l'équipe (sans les arrêts sous SC/VSC), seuil", SEUIL, "==")
    print(rapport.groupby("model")[["recall_stops", "mean_lead_laps", "false_alarms", "pr_auc",
                                    "brier_score"]].mean().round(3))
    par_course = rapport.pivot(index="session_key", columns="model", values="pr_auc")
    ecart = par_course["xgboost"] - par_course["baseline"]
    print("XGBoost devant sur", int((ecart > 0).sum()), "courses sur", len(ecart),
          "| écart moyen", round(ecart.mean(), 3), "| erreur type", round(ecart.std() / np.sqrt(len(ecart)), 3))
    return rapport, comparaison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=os.path.join(os.environ.get("PITWALL_DATA_DIR", "data"),
                                                     "gold", "openf1", "2026", "features_matrix.csv"))
    parser.add_argument("--nb-courses", type=int, default=20)
    parser.add_argument("--first-test", type=int, default=5, help="rang de la première course testée")
    args = parser.parse_args()
    main(args.csv, args.nb_courses, args.first_test)
