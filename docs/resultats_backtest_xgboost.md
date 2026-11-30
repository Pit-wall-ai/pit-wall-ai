# Pit Wall — Évaluation d'XGBoost (walk-forward, saison 2026)

Date : 30 novembre 2026. Label : `stop_k2` (arrêt aux stands dans les 2 prochains tours).
Données : les 20 courses `train` de 2026 (Las Vegas exclue). 16 courses testées (courses 5 à 20), chacune avec un modèle entraîné sur les courses précédentes uniquement.

Les tableaux ci-dessous décrivent l'exécution d'avant l'alignement : filtre « label connu » seulement, seuil 0,15, et une règle `0,15 × tyre_age_compound` nommée baseline. Il faut relancer `run_xgboost` avant de lire ces chiffres comme le résultat courant.

## Sauvegarder et charger le modèle

`run_xgboost` écrit le même dossier que le baseline et la logistique :
`predictions.csv`, `metrics_per_race.csv`, `summary.json` et `model.joblib`.

```sh
uv run --locked python -m pitwall.models.run_xgboost 2026 --gold data/features_matrix.csv
```

```python
from pitwall.models.store import load_model, predict

model = load_model("reports/xgboost_v1/<run_id>")
probabilities = predict(model, gold_rows)
```

`gold_rows` contient les features Gold des tours à prédire. L'API renvoie
une probabilité calibrée par ligne, dans l'ordre des lignes fournies.

## 1. Méthode

- **Métrique principale : PR-AUC**, calculée par course puis moyennée (moyenne ± écart-type). Environ 6 % des tours précèdent un arrêt : un modèle au hasard fait environ 0,06. L'accuracy est écartée (« jamais d'arrêt » fait déjà 94 %).
- **Compléments** : Brier (calibration), et au niveau de l'arrêt (backtest de l'équipe) : arrêts détectés 1 à 3 tours avant, nombre de tours d'avance, fausses alertes par course.
- **Repères** : « jamais d'arrêt » et une règle sur l'usure des pneus (`tyre_age_compound` utilisé comme score).
- **Modèle** : XGBoost, `max_depth=2`, 150 arbres, `min_child_weight=20`, `scale_pos_weight` (pondération), puis calibration de Platt sur les 3 dernières courses d'entraînement. 29 colonnes (one-hot de `compound` et `track_status`). Retirées : `pit_stops_so_far` (fuite possible), `pressure`, `humidity`, `wind_speed`, `wind_direction` (elles permettent surtout de reconnaître une course).
- **Deux calculs de PR-AUC**, à ne pas mélanger : celui du notebook (toutes les lignes avec une réponse connue) et celui du backtest de l'équipe (sans les tours sous safety car/VSC).
- Code : `src/pitwall/models/run_xgboost.py` écrit le même dossier que le baseline et la logistique (`predictions.csv`, `metrics_per_race.csv`, `summary.json`, `model.joblib`). `eval_xgboost.py` compare ensuite ces dossiers, sans réentraîner.

## 2. Résultats

### Calcul du notebook (16 courses testées)

| | « Jamais d'arrêt » | Règle des pneus | XGBoost |
|---|---|---|---|
| PR-AUC moyenne | 0,060 | 0,172 | 0,202 |
| Écart-type entre courses | 0,019 | 0,071 | 0,084 |

- XGBoost devant la règle sur 10 courses sur 16. Écart moyen +0,031.
- Courses 5 à 10 (sur lesquelles la configuration a été réglée) : écart +0,033.
- Courses 11 à 20 (non regardées pendant le réglage) : écart +0,029.

### Backtest de l'équipe (seuil 0,15 pour les deux modèles)

| | rappel arrêts | avance (tours) | fausses alertes / course | PR-AUC | Brier |
|---|---|---|---|---|---|
| Règle des pneus | 0,521 | 2,72 | 39,6 | 0,209 | 0,058 (pas une probabilité) |
| XGBoost | 0,274 | 1,59 | 21,6 | 0,213 | 0,054 |

- XGBoost devant sur 10 courses sur 16, écart moyen de PR-AUC +0,004, erreur type d'environ 0,035 : aucun écart distinguable de zéro.
- Au même seuil de 0,15, XGBoost déclenche environ 22 alertes par course contre environ 40 pour la règle, mais détecte moins d'arrêts (27 % contre 52 %). Les deux n'ont pas le même point de fonctionnement : ce tableau ne dit pas lequel est le meilleur à nombre égal de fausses alertes.
- Une comparaison à fausses alertes égales, faite avec une version précédente du calcul d'alertes (donc indicative), donnait un rappel voisin : environ 0,49 pour la règle et 0,46 pour XGBoost autour de 40 fausses alertes par course. Elle n'a pas été refaite avec le backtest actuel.

## 3. Lecture

- XGBoost fait environ 3 fois mieux que le hasard, mais pas clairement mieux que la règle des pneus : l'écart de PR-AUC est de +0,031 avec le calcul du notebook et de +0,004 avec le backtest de l'équipe, dans les deux cas bien en dessous de la dispersion entre courses (écart-type de 0,08 environ).
- Selon la règle de décision (garder le plus simple sauf gain net, supérieur à la dispersion entre courses), **XGBoost n'est pas retenu à ce stade** : le choix final se fera entre la régression logistique, la random forest et XGBoost dans le même backtest.
- Les performances absolues sont faibles : pour retrouver 4 à 5 arrêts sur 10, il faut accepter environ 40 fausses alertes par course. Les variables importantes sont celles de l'usure des pneus (`stint_number`, `lap_number_stint`, `tyre_age_compound`), c'est-à-dire ce que la règle utilise déjà. Hypothèse (non vérifiée) : il manque du contexte de course (safety car, arrêts des concurrents, ticket #19) et le cumul des probabilités à 70 %.

## 4. Réserves

- La configuration a été choisie sur les courses 5 à 10 après une douzaine de variantes. Les 20 courses ont été regardées : il n'y a plus de courses vierges, hormis Las Vegas (réservée à la démo).
- Seuils d'alerte provisoires (0,15 pour les deux modèles) : pour une comparaison officielle, ils doivent être réglés sur l'entraînement de chaque pli.
- Le cumul des probabilités jusqu'à 70 % n'est pas implémenté (règle à définir).
- Les saisons 2023 à 2025 pourraient être ajoutées à l'entraînement, à comparer sur les mêmes courses 2026 (le backtest actuel n'a pas encore d'option pour cela).
