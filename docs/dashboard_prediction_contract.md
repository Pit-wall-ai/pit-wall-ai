# Contrat d’entrée du tableau de bord

Le tableau affiche la probabilité d’un arrêt dans les deux prochains tours
pour chaque pilote au tour sélectionné. Il s’ouvre sur le tour 21 de la
course fictive à Lusail. Cliquez sur **Importer un CSV** dans l’en-tête pour
remplacer les données simulées. **Réglages du rejeu** permet de changer de
session et de tour.

Le fichier est un CSV UTF-8 avec en-tête et virgule comme séparateur.

| Colonne | Format |
| --- | --- |
| `session_key` | Identifiant entier positif de la session |
| `driver_number` | Numéro de pilote entier de 1 à 99 |
| `lap_number` | Numéro entier positif du tour que le pilote vient de terminer |
| `probability` | Probabilité entre 0 et 1, avec un point décimal. Cellule vide si la prédiction est indisponible. |

La clé `(session_key, driver_number, lap_number)` est unique. Les quatre
colonnes sont obligatoires. Le fichier peut aussi fournir le contexte suivant.

| Colonne facultative | Utilisation |
| --- | --- |
| `race_name`, `total_laps` | Nom de la course et nombre total de tours, cohérents dans la session |
| `driver_name`, `position` | Nom et classement du pilote au tour affiché |
| `compound`, `tyre_age_laps` | Type et âge des pneus |
| `is_pit_lap` | Arrêt observé au tour de la ligne, avec `True`, `False` ou une cellule vide |

Pour un export de prédictions enrichi avec Gold, `total_tyre_age` peut fournir
l’âge des pneus si `tyre_age_laps` est vide. Si `total_laps` est vide, le
tableau le calcule en additionnant `lap_number` et `laps_remaining`.
Le modèle doit fournir la colonne `probability`.

Les autres colonnes sont ignorées. `stop_k2` ne remplace pas `probability`
ni `is_pit_lap`. Le score se fonde sur les arrêts observés jusqu’au tour
sélectionné. Une alerte à partir de 30 % est évaluée après deux tours. Une
absence d’arrêt compte comme fausse alerte quand les deux tours sont
observés. Un arrêt anticipé est compté une seule fois dans les bonnes prédictions.

```csv
session_key,driver_number,lap_number,probability
11291,16,30,0.42
11291,44,30,
11291,16,31,0.55
```

Dans cet exemple, le pilote #16 s’affiche à 42 % au tour 30. La
probabilité du pilote #44 est indisponible pour ce tour.
