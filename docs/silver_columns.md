# Silver OpenF1 : liste des colonnes 

Une ligne = un (session, pilote, tour). Clé de jointure : `(session_key, driver_number, lap_number)`.
Fichier produit : `silver/openf1/<annee>/laps_silver.parquet` (26 colonnes), un seul fichier par année. La colonne `course` identifie la course.

## Les couches

| Couche | Contenu |
|---|---|
| **Bronze** | JSON bruts d'OpenF1, jamais modifiés |
| **Silver** | Données nettoyées et fiables, vrais arrêts confirmés, contexte SC/VSC |
| **Gold** | Features glissantes + label « arrêt dans les 2 prochains tours » + découpage walk-forward |

## Colonnes du Silver

| # | Colonne | Type | Rôle | Source | Description |
|---|---|---|---|---|---|
| 1 | `course` | str | Clé | dossier bronze | Identifiant lisible de la course (ex. `9850_qatar-grand-prix`), sert à joindre `quality_report_<annee>.csv` |
| 2 | `meeting_key` | int | Clé | laps | Identifiant du week-end |
| 3 | `session_key` | int | Clé | laps | Identifiant de la course |
| 4 | `driver_number` | int | Clé | laps | Numéro du pilote |
| 5 | `lap_number` | int | Clé | laps | Numéro du tour |
| 6 | `date_start` | datetime UTC | Clé de jointure | laps | Début du tour, sert à joindre `position`, `intervals`, `team_radio` dans le Gold |
| 7 | `lap_duration` | float | Feature candidate | laps | Durée du tour (s) |
| 8 | `has_valid_lap_duration` | bool | Feature candidate | calculé | Faux si la durée est absente (le tour est gardé) |
| 9 | `stint_number` | float | Contrôle | stints | Numéro de relais brut de l'API |
| 10 | `real_stint_number` | int | Feature candidate | calculé | Numéro de relais après filtre des relais fantômes |
| 11 | `compound` | str | Feature candidate | stints | Gomme (SOFT, MEDIUM, HARD, INTERMEDIATE, WET) |
| 12 | `tyre_age_laps` | int | Feature candidate | calculé | Tours depuis le début du vrai relais (à valider : test replay = batch) |
| 13 | `tyre_age_at_start` | float | Feature candidate | stints | Âge du pneu au début du relais (pneus d'occasion) |
| 14 | `is_pit_lap` | bool | Label (futur) | pit | Une ligne existe dans `pit.json` pour ce tour |
| 15 | `is_pit_out_lap` | bool | Feature candidate | laps | Tour de sortie des stands |
| 16 | `is_real_stop` | bool | Label (futur) | calculé | Vrai arrêt confirmé, jamais au tour 1 |
| 17 | `is_safety_car` | bool | Feature candidate | race_control | Tour sous Safety Car |
| 18 | `is_vsc` | bool | Feature candidate | race_control | Tour sous Virtual Safety Car |
| 19 | `under_neutral` | bool | Feature candidate | calculé | SC ou VSC (inclut la neutralisation manuelle Belgique, tours 1-4) |
| 20 | `rainfall` | float | Feature candidate | weather | Pluie (0 = sec) |
| 21 | `air_temperature` | float | Feature candidate | weather | Température de l'air (°C) |
| 22 | `track_temperature` | float | Feature candidate | weather | Température de la piste (°C) |
| 23 | `humidity` | float | Feature candidate | weather | Humidité (%) |
| 24 | `pressure` | float | Feature candidate | weather | Pression (mbar) |
| 25 | `wind_speed` | float | Feature candidate | weather | Vitesse du vent (m/s) |
| 26 | `wind_direction` | float | Feature candidate | weather | Direction du vent (0-359°, circulaire : à transformer au Gold) |

Silver = colonnes propres conservées. Features = ce qu'on donne au modèle, construit dans le Gold.

## Règles métier

- **Vrai arrêt** : début d'un nouveau relais avec changement de gomme, ou deux relais consécutifs d'au moins 3 tours (filtre des relais fantômes), confirmé dans `pit.json` au tour `lap_start` ou `lap_start - 1` (écart « +1 lap »). Jamais au tour 1.
- **SC/VSC** : fenêtres construites par dates dans `race_control`. Un tour est neutralisé s'il chevauche `[date_start, date_start + lap_duration]`.
- **`tyre_age_laps`** : calculé depuis le début du vrai relais avec `merge_asof`.

## Météo

Chaque tour reçoit la **dernière mesure connue au début du tour** (jointure `merge_asof` en arrière sur `date_start`, tolérance 10 min). Aucune information du futur. Si `weather.json` manque pour une course, les colonnes météo sont vides (NaN) et `quality_report` le signale (`tours_sans_meteo`).

## Anti-fuite

Ne jamais utiliser en feature : `stints.lap_end`, `pit.lap_number`, `pit_duration`, `session_result`. Ces champs servent au label ou à la validation.
`is_real_stop` et `is_pit_lap` servent à construire le label, pas à prédire.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `laps_silver.parquet` | Tours propres (26 colonnes), toutes les courses de l'année |
| `pit_rejected.parquet` | Arrêts écartés avec la raison, toutes les courses de l'année (colonne `course`) |
| `quality_report_<annee>.csv` | Statut de chaque course (`ok`, `to_review`, `special_regime`, `truncated`) |

## Sources non utilisées dans le Silver

| Source | Statut |
|---|---|
| `position`, `intervals`, `team_radio` | Prévues pour le Gold (jointure par `date_start`) |
| `starting_grid` | Non utilisée. À dédupliquer si ajoutée (plusieurs `session_key` en week-end sprint) |
| `session_result`, `overtakes`, `drivers` | Non utilisées (informations du futur ou peu utiles) |
