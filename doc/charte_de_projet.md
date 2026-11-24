# Pit Wall AI — Charte du projet et périmètre fonctionnel

## 1. Contexte et objectif

Dans une course de Formule 1, le choix du moment d'un arrêt au stand (pit stop) constitue un enjeu stratégique majeur.

Pit Wall AI vise à développer un système prédictif capable d'estimer, à chaque fin de tour, la probabilité qu'un pilote effectue un arrêt au stand dans les prochains tours, à partir des données de course disponibles.

## 2. Utilisateur final

**Ingénieur stratégie d'une équipe de Formule 1**, chargé d'analyser les conditions de course, d'anticiper les arrêts au stand des concurrents et d'adapter la stratégie de son équipe.

## 3. Business Value

- Anticiper les arrêts au stand des concurrents.
- Améliorer la réactivité des ingénieurs face aux évolutions de la course.
- Faciliter la prise de décision grâce à des prédictions quantifiées et à la visualisation des données clés.
- Réduire la charge cognitive liée à l'analyse simultanée de plusieurs pilotes.

Le système constitue un outil d'aide à la décision et ne remplace pas l'expertise humaine.

## 4. Périmètre fonctionnel (Scope)

### In Scope

- Collecte et transformation des données de course issues d'OpenF1.
- Construction d'un état de course par pilote et par tour (`lap_state`).
- Prédiction de la probabilité d'un pit stop à chaque fin de tour :
  - **Horizon principal : 2 prochains tours.**
  - Horizons secondaires : 1 et 3 tours, à des fins de comparaison.
- Visualisation des probabilités et des données clés de course : position, temps au tour, type et âge des pneus.
- Rejeu d'une course historique en respectant la chronologie des données.
- Comparaison du modèle ML avec une baseline.
- Industrialisation du pipeline ML : entraînement, versioning, déploiement, orchestration et monitoring.

### Out of Scope

- Recommandation automatique d'une stratégie de course optimale.
- Prédiction du classement final.
- Prise de décision autonome.
- Intégration aux systèmes opérationnels réels des équipes de F1.

## 5. Minimum Viable Product (MVP)

Un modèle de Machine Learning capable de prédire, à chaque fin de tour, la probabilité d'un arrêt au stand dans les deux prochains tours pour chaque pilote.

Un dashboard présente :

- Un graphique en barres affichant les probabilités de pit stop pour les 22 pilotes, selon la grille de la course.
- Les données clés permettant de contextualiser les prédictions.
- L'évolution des prédictions au fil du rejeu de la course.

## 6. Critères de succès

| Critère | Indicateur |
|---|---|
| Capacité d'anticipation | Nombre de tours d'avance avant un pit stop réel |
| Fiabilité des alertes | Nombre de fausses alertes par course |
| Performance prédictive | Precision, Recall, F1-score |
| Valeur ajoutée du modèle ML | Comparaison des performances avec la baseline |
| Choix de l'horizon | Comparaison des résultats à 1, 2 et 3 tours |

L'évaluation finale sera réalisée sur le Grand Prix du Qatar, avec des données non utilisées pour l'entraînement du modèle.

## 7. Roadmap

| Phase | Objectif | Étapes |
|---|---|---|
| Phase 1 | Data & Functional MVP | OpenF1 → lap_state → Baseline → Replay → Dashboard |
| Phase 2 | Machine Learning & Experiment Tracking | XGBoost → MLflow |
| Phase 3 | MLOps & Industrialisation | AWS Deployment → Airflow → Monitoring → Qatar Evaluation → Demo |
