# Pit Wall — Évaluation d'XGBoost (walk-forward 2026, entraînement 2023-2025)

Date : 1er décembre 2026. Label : `stop_k2` (arrêt aux stands dans les 2 prochains tours).
Cette version remplace celle du 30 novembre (entraînement sur 2026 seul), conservée en résumé au §5.

## 1. Méthode

- **Données** : saisons 2023, 2024, 2025 (entraînement) puis walk-forward sur 2026 : chaque course 2026 est testée avec un modèle entraîné sur 2023-2025 et les courses 2026 déjà courues. Las Vegas est exclue (réservée à la démo).
- **Métriques** : PR-AUC (un modèle au hasard fait environ 0,06, car 6 % des tours précèdent un arrêt), Brier skill (calibration), et au niveau de l'arrêt : rappel, tours d'avance, fausses alertes. Les tours sous safety car / VSC ne sont pas notés.
- **Deux façons de calculer la PR-AUC, à ne pas mélanger** : *mélangée* (toutes les courses ensemble) et *par course* (moyenne des courses). Elles ne donnent pas le même classement (voir §2).
- **Modèle** : XGBoost, `max_depth=2`, 150 arbres, `min_child_weight=20`, pondération des positifs, calibration de Platt sur les 3 dernières courses d'entraînement, 29 colonnes. Hyperparamètres inchangés depuis la v1.
- **Changement depuis la v1** : les lignes d'entraînement sont choisies par `training_rows` (`baseline.py`, commun à tous les modèles) : label connu, tour sous drapeau rouge et tour de l'arrêt lui-même exclus, pneus pluie conservés. Cela explique des chiffres un peu différents de l'ancien rapport.
- **Code** : `xgboost_model.py` (modèle), `run_xgboost.py` (walk-forward commun et rapports), `backtest.py` (cadre commun). `eval_xgboost.py` ne fait plus que comparer les `summary.json` des runs.

## 2. Résultats

### PR-AUC mélangée (comparaison des 4 modèles, mêmes courses 2026)

| Modèle | PR-AUC | Lift (÷ hasard) | Brier skill |
|---|---|---|---|
| Règle des pneus | 0,112 | 1,87 | 0,026 |
| Régression logistique | 0,125 | 2,09 | 0,008 |
| Random forest | 0,128 | 2,16 | 0,008 |
| **XGBoost** | **0,154** | **2,58** | **0,043** |

XGBoost est premier sur ces trois colonnes. Seul son Brier skill est nettement au-dessus de la règle des pneus : les probabilités de la logistique et de la random forest sont moins bien calibrées.

### PR-AUC course par course (21 courses, calcul sur le tableau de comparaison)

| XGBoost contre… | Écart moyen | Erreur type | Courses où XGBoost est devant |
|---|---|---|---|
| Règle des pneus | +0,031 | 0,015 | 14 sur 21 |
| Random forest | +0,029 | 0,015 | 15 sur 21 |
| Régression logistique | −0,032 | 0,024 | 9 sur 21 |

- Contre la règle des pneus et la random forest : avance d'environ 2 erreurs types, à la limite de la significativité.
- Contre la logistique : pas d'avantage. Sa moyenne par course (0,240) dépasse celle d'XGBoost (0,209), surtout grâce à deux courses (Japon 0,570, Azerbaïdjan 0,516) ; l'écart médian est quasi nul (−0,004).
- Hypothèse (non vérifiée) : la logistique classe bien les tours à l'intérieur d'une course mais ses probabilités sont mal calibrées d'une course à l'autre, ce qui pénalise sa PR-AUC mélangée.

### Étude du seuil d'alerte (`threshold_study.py`, 15 courses de test 2026, moyenne par course)

| Seuil | XGBoost : rappel | avance (tours) | fausses alertes | Règle pneus : rappel | fausses alertes |
|---|---|---|---|---|---|
| 0,10 | 0,63 | 2,73 | 57,7 | 0,79 | 61,7 |
| **0,15** | **0,41** | **1,98** | **37,5** | 0,51 | 39,5 |
| 0,20 | 0,27 | 1,53 | 23,9 | 0,29 | 21,6 |
| 0,25 | 0,13 | 1,10 | 11,1 | 0,15 | 11,3 |
| 0,30 | 0,09 | 0,92 | 5,6 | 0,08 | 6,5 |

- À nombre de fausses alertes égal, XGBoost et la règle des pneus détectent à peu près autant d'arrêts (la règle est même un peu meilleure vers 0,10-0,15). L'avantage d'XGBoost est sa calibration, pas la détection.
- Avec le seuil de 0,30 du dashboard, le rappel n'est que de 0,09 : l'outil n'alertait presque jamais.

## 3. Décision

- **XGBoost est retenu** (décision d'équipe du 1er décembre), pour trois raisons : il bat la règle des pneus et la random forest de façon modérée, il n'est pas distinguable de la logistique sur le classement par course, et il est le seul dont les probabilités sont bien calibrées, ce qui compte pour un dashboard qui affiche des probabilités.
- **Seuil d'alerte du dashboard : 0,15** au lieu de 0,30 (PR `change-alert-threshold-015`, validée par l'équipe). C'est un compromis : environ 4 arrêts sur 10 détectés avec 2 tours d'avance, pour environ 37 fausses alertes par course. 0,10 détecte plus (0,63) mais coûte 58 fausses alertes ; ce choix relève du produit.

## 4. Réserves

- Le choix de la configuration d'XGBoost (profondeur, arbres, colonnes) a été fait sur les courses 5 à 10 de 2026 avant l'ajout de 2023-2025. Rien n'a été réglé pour cette comparaison, mais le test sur 2026 n'est donc pas totalement vierge pour XGBoost.
- Le tableau de comparaison couvre 21 courses de test, l'étude de seuil 15 : les chiffres exacts ne sont pas directement comparables.
- Les performances absolues restent modestes (PR-AUC 0,154, lift 2,6). Les variables importantes sont celles de l'usure des pneus, déjà utilisées par la règle.
- À confirmer avec la PR des métriques communes (même calcul pour les 4 modèles, mélangé et par course) avant de présenter des chiffres définitifs.
- `threshold_study.py` n'est pas dans le dépôt : à faire relire avant tout ajout.

## 5. Historique (v1, entraînement sur 2026 seul, 30 novembre)

XGBoost faisait une PR-AUC de 0,213 (calcul du backtest d'équipe) contre 0,209 pour la règle des pneus : écart de +0,004, erreur type 0,035, devant sur 10 courses sur 16, donc indistinguable. Avec 2023-2025 dans l'entraînement, l'écart passe à environ +0,03 en moyenne par course. L'apport de données semble donc réel mais modéré.
