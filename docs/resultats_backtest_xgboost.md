# Pit Wall — Évaluation d'XGBoost (walk-forward, saison 2026)

Date : 30 novembre 2026. Label : `stop_k2` (arrêt aux stands dans les 2 prochains tours).
Données : les 20 courses `train` de 2026 (Las Vegas exclue). 16 courses testées (courses 5 à 20), chacune avec un modèle entraîné sur les courses précédentes uniquement.

## 1. Méthode

- **Métrique principale : PR-AUC**, calculée par course puis moyennée (moyenne ± écart-type). Environ 6 % des tours précèdent un arrêt : un modèle au hasard fait environ 0,06. L'accuracy est écartée (« jamais d'arrêt » fait déjà 94 %).
- **Compléments** : Brier (calibration), et au niveau de l'arrêt (backtest de l'équipe) : arrêts détectés 1 à 2 tours avant, nombre de tours d'avance, fausses alertes par course.
- **Repères** : « jamais d'arrêt » et une règle sur l'usure des pneus (`tyre_age_compound` utilisé comme score).
- **Modèle** : XGBoost, `max_depth=2`, 150 arbres, `min_child_weight=20`, `scale_pos_weight` (pondération), puis calibration de Platt sur les 3 dernières courses d'entraînement. 29 colonnes (one-hot de `compound` et `track_status`). Retirées : `pit_stops_so_far` (fuite possible), `pressure`, `humidity`, `wind_speed`, `wind_direction` (elles permettent surtout de reconnaître une course).
- **Deux calculs de PR-AUC**, à ne pas mélanger : celui du notebook (toutes les lignes) et celui du backtest corrigé (sans les arrêts effectués sous safety car/VSC et les 2 tours qui les précèdent).
- **Code** : `src/models/xgboost_model.py` (modèle), `src/models/eval_xgboost.py` (évaluation), `src/models/backtest.py` (cadre commun).

## 2. Résultats

### Calcul du notebook (16 courses testées)

| | « Jamais d'arrêt » | Règle des pneus | XGBoost |
|---|---|---|---|
| PR-AUC moyenne | 0,060 | 0,172 | 0,202 |
| Écart-type entre courses | 0,019 | 0,071 | 0,084 |

- XGBoost devant la règle sur 10 courses sur 16. Écart moyen +0,031.
- Courses 5 à 10 (sur lesquelles la configuration a été réglée) : règle 0,171, XGBoost 0,204, écart +0,033.
- Courses 11 à 20 (non regardées pendant le réglage) : règle 0,172, XGBoost 0,198, écart +0,026.
- Brier moyen XGBoost : 0,055, à peu près le niveau d'un modèle qui prédirait pour chaque course son propre taux d'arrêts (environ 0,056 d'après les taux observés).

### Backtest de l'équipe (seuil 0,15 pour les deux modèles)

| | rappel arrêts | avance (tours) | fausses alertes / course | PR-AUC | Brier |
|---|---|---|---|---|---|
| Règle des pneus | 0,495 | 1,93 | 40,9 | 0,132 | 0,044 (pas une probabilité) |
| XGBoost | 0,255 | 1,66 | 22,4 | 0,189 | 0,037 |

- XGBoost devant sur 11 courses sur 16, écart moyen de PR-AUC +0,057, erreur type d'environ 0,030 (soit environ 1,9 fois l'erreur type : limite de la significativité).
- Cet écart est porté par deux courses (11377 : +0,315 ; 11388 : +0,238). Sans elles, l'écart moyen tombe à environ +0,026, comme dans le calcul du notebook.
- Courses où XGBoost perd nettement : 11369 (−0,121) et 11412 (−0,154).

### Au niveau de l'arrêt, à fausses alertes comparables

Seuils testés (choisis en regardant les résultats, donc indicatifs) :

| Règle (seuil) | rappel / fausses alertes | XGBoost (seuil) | rappel / fausses alertes |
|---|---|---|---|
| 0,15 | 0,49 / 40,9 | 0,12 | 0,39 / 35,9 |
| 0,15 | 0,49 / 40,9 | 0,10 | 0,53 / 45,3 |
| 0,25 | 0,17 / 12,8 | 0,15 | 0,26 / 22,4 |

Autour de 40 fausses alertes par course, le rappel est d'environ 0,49 pour la règle et d'environ 0,46 pour XGBoost (par interpolation entre les seuils 0,12 et 0,10) : les deux sont comparables. L'avantage d'XGBoost en PR-AUC ne se retrouve donc pas clairement au niveau des alertes.

## 3. Lecture

- XGBoost fait environ 3 fois mieux que le hasard et un peu mieux que la règle des pneus en PR-AUC. L'écart est petit, irrégulier d'une course à l'autre et, au niveau de l'arrêt, XGBoost n'apporte pas de gain visible sur la règle.
- Selon la règle de décision (garder le plus simple sauf gain net, supérieur à la dispersion entre courses), **XGBoost n'est pas retenu à ce stade** : le choix final se fera entre la régression logistique, la random forest et XGBoost dans le même backtest.
- Les performances absolues sont faibles : pour retrouver 4 à 5 arrêts sur 10, il faut accepter environ 40 fausses alertes par course. Les variables importantes sont celles de l'usure des pneus (`stint_number`, `lap_number_stint`, `tyre_age_compound`), c'est-à-dire ce que la règle utilise déjà. Hypothèse (non vérifiée) : il manque du contexte de course (safety car, arrêts des concurrents, ticket #19) et le cumul des probabilités à 70 %.

## 4. Réserves

- La configuration a été choisie sur les courses 5 à 10 après une douzaine de variantes. Les 20 courses ont été regardées : il n'y a plus de courses vierges, hormis Las Vegas (réservée à la démo).
- Seuils d'alerte choisis en regardant les résultats : pour une comparaison officielle, ils doivent être réglés sur l'entraînement de chaque pli.
- Le cumul des probabilités jusqu'à 70 % n'est pas implémenté (règle à définir).
- Les saisons 2023 à 2025 pourraient être ajoutées à l'entraînement (paramètre `history_seasons` du backtest), à comparer sur les mêmes courses 2026.
