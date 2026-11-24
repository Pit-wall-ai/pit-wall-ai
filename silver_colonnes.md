# Silver OpenF1 : liste des colonnes

Une ligne = un (session, pilote, tour). Clé de jointure : `(session_key, driver_number, lap_number)`.
Fichier produit : `silver/openf1/<annee>/<course>/laps_silver.parquet` (18 colonnes).

## Les couches

| Couche | Contenu |
|---|---|
| **Bronze** | JSON bruts d'OpenF1, jamais modifiés |
| **Silver** | Données nettoyées et fiables, vrais arrêts confirmés, contexte SC/VSC |
| **Gold** | Features glissantes + label « arrêt dans les 2 prochains tours » + découpage walk-forward |

## Colonnes du Silver

| # | Colonne | Type | Rôle | Source | Description |
|---|---|---|---|---|---|
| 1 | `meeting_key` | int | Clé | laps | Identifiant du week-end |
| 2 | `session_key` | int | Clé | laps | Identifiant de la course |
| 3 | `driver_number` | int | Clé | laps | Numéro du pilote |
| 4 | `lap_number` | int | Clé | laps | Numéro du tour |
| 5 | `date_start` | datetime UTC | Clé de jointure | laps | Début du tour, sert à joindre `position`, `intervals`, `team_radio` dans le Gold |
| 6 | `lap_duration` | float | Feature candidate | laps | Durée du tour (s) |
| 7 | `has_valid_lap_duration` | bool | Feature candidate | calculé | Faux si la durée est absente (le tour est gardé) |
| 8 | `stint_number` | float | Contrôle | stints | Numéro de relais brut de l'API |
| 9 | `real_stint_number` | int | Feature candidate | calculé | Numéro de relais après filtre des relais fantômes |
| 10 | `compound` | str | Feature candidate | stints | Gomme (SOFT, MEDIUM, HARD, INTERMEDIATE, WET) |
| 11 | `tyre_age_laps` | int | Feature candidate | calculé | Tours depuis le début du vrai relais (à valider : test replay = batch) |
| 12 | `tyre_age_at_start` | float | Feature candidate | stints | Âge du pneu au début du relais (pneus d'occasion) |
| 13 | `is_pit_lap` | bool | Label (futur) | pit | Une ligne existe dans `pit.json` pour ce tour |
| 14 | `is_pit_out_lap` | bool | Feature candidate | laps | Tour de sortie des stands |
| 15 | `is_real_stop` | bool | Label (futur) | calculé | Vrai arrêt confirmé, jamais au tour 1 |
| 16 | `is_safety_car` | bool | Feature candidate | race_control | Tour sous Safety Car |
| 17 | `is_vsc` | bool | Feature candidate | race_control | Tour sous Virtual Safety Car |
| 18 | `under_neutral` | bool | Feature candidate | calculé | SC ou VSC (inclut la neutralisation manuelle Belgique, tours 1-4) |

Silver = colonnes propres conservées. Features = ce qu'on donne au modèle, construit dans le Gold.

## Règles métier

- **Vrai arrêt** : début d'un nouveau relais avec changement de gomme, ou deux relais consécutifs d'au moins 3 tours (filtre des relais fantômes), confirmé dans `pit.json` au tour `lap_start` ou `lap_start - 1` (écart « +1 lap »). Jamais au tour 1.
- **SC/VSC** : fenêtres construites par dates dans `race_control`. Un tour est neutralisé s'il chevauche `[date_start, date_start + lap_duration]`.
- **`tyre_age_laps`** : calculé depuis le début du vrai relais avec `merge_asof`.

## Anti-fuite

Ne jamais utiliser en feature : `stints.lap_end`, `pit.lap_number`, `pit_duration`, `session_result`. Ces champs servent au label ou à la validation.
`is_real_stop` et `is_pit_lap` servent à construire le label, pas à prédire.

## Fichiers produits

| Fichier | Contenu |
|---|---|
| `laps_silver.parquet` | Tours propres (18 colonnes), par course |
| `pit_rejected.parquet` | Arrêts écartés avec la raison, par course |
| `quality_report_<annee>.csv` | Statut de chaque course (`ok`, `to_review`, `special_regime`, `truncated`) |

## Sources non utilisées dans le Silver

| Source | Statut |
|---|---|
| `position`, `intervals`, `team_radio` | Prévues pour le Gold (jointure par `date_start`) |
| `weather` | Laissée de côté pour la v1 |
| `starting_grid` | Non utilisée. À dédupliquer si ajoutée (plusieurs `session_key` en week-end sprint) |
| `session_result`, `overtakes`, `drivers` | Non utilisées (informations du futur ou peu utiles) |
