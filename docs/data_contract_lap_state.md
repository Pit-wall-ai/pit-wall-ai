# 📋 Data Contract: `lap_state`

**Version:** 1.0
**Status:** Active
**Granularity:** One row per Grand Prix (`session_key`), driver (`driver_number`), and completed lap (`lap_number`).

## 1. Architectural Separation: `lap_state` vs. Derived Features

1. **`lap_state` (This Contract — Clean Zone "Silver")**: Contains **point-in-time factual observations** extracted and computed from the raw OpenF1 tables (`laps`, `stints`, `pit`, `race_control`, `weather`, `team_radio`). This schema is frozen so the ETL, Replayer, LLM Agent, and Streamlit UI can be built independently.
2. **`features_matrix` (Downstream Shared Module)**: Computed *from* `lap_state` by the shared feature engineering module (`src/processing/features.py`) using strictly causal windows ($\le N$).

## 2. Core Principles & Anti-Leakage Rules

1. **Strict Point-in-Time Knowledge (End of Lap $N$)**: Every field in a row for `lap_number = N` must represent **only** facts known at the exact moment the driver crosses the finish line to complete lap $N$. Future fields (such as `stints.lap_end`) are strictly forbidden.
2. **Primary Key Uniqueness**: The composite key `(session_key, driver_number, lap_number)` must be strictly unique. Sprint qualifying grids must be filtered out during cleaning to prevent duplicate driver rows.
3. **True Pit Stops Only**: `pit_stops_so_far`, `is_pit_lap`, and downstream target labels reflect actual tire changes under green, yellow, or Safety Car/VSC conditions (excluding Red Flag tire changes > 60s and drive-throughs without tire changes).

## 3. Core `lap_state` Schema (Direct & Joined Observations)

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description (Known at end of Lap $N$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `season` | `int64` | No | `2023..2026` | Bronze folder name | Championship year. |
| `session_key` | `int64` | No | `> 0` | `laps` | Unique OpenF1 identifier for the Grand Prix race session. |
| `driver_number` | `int64` | No | `1..99` | `laps` | Official FIA racing number of the driver. |
| `lap_number` | `int64` | No | `>= 1` | `laps` | Number of the lap just completed ($N$). |
| `date_start` | `datetime UTC` | No | Valid UTC timestamp | `laps` | Date/time of the start of lap $N$, used to join `team_radio` and `weather` and compute timing. |
| `lap_duration_sec` | `float64` | Yes | `> 0.0` | `laps` | Duration of lap $N$ in seconds (`NaN` if missing in telemetry or on lap 1). |
| `total_laps` | `int64` | No | `>= lap_number` | Static reference dict | Scheduled total laps for the Grand Prix (known pre-race). |
| `is_pit_out_lap` | `bool` | No | `True`, `False` | `laps` | `True` if the driver exited the pit lane at the start of lap $N$. |
| `stint_number` | `int64` | No | `>= 1` | `stints` | Current stint count for the driver up to lap $N$. |
| `compound` | `string` | No | `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET` | `stints` | Tire compound fitted on the car during lap $N$. |
| `tyre_age_laps` | `int64` | No | `>= 1` | `stints` | Laps completed on the current set of tires at the end of lap $N$. |
| `tyre_age_at_start` | `int64` | No | `>= 0` | `stints` | Tire age at the start of the stint (accounts for scrubbed/used tires). |
| `pit_stops_so_far` | `int64` | No | `>= 0` | `pit` | Cumulative true pit stops completed up to and including lap $N$. |
| `track_status` | `string` | No | `GREEN`, `YELLOW`, `VSC`, `SC`, `RED` | `race_control` | Most restrictive track status active during lap $N$. |
| `rainfall` | `bool` | No | `True`, `False` | `weather` | `True` if rain was detected on track during lap $N$. |
| `track_temperature` | `float64` | Yes | `-10.0..70.0` | `weather` | Track surface temperature in Celsius at the end of lap $N$. |
| `air_temperature` | `float64` | Yes | `-10.0..70.0` | `weather` | Air temperature in Celsius at the end of lap $N$. |
| `humidity` | `float64` | Yes | `0..100` | `weather` | Relative humidity in `%` at the end of lap $N$. |
| `pressure` | `float64` | Yes | `700..1100` | `weather` | Atmospheric pressure in `mbar` at the end of lap $N$. |
| `wind_speed` | `float64` | Yes | `0..300` | `weather` | Wind speed in `m/s` at the end of lap $N$. |
| `wind_direction` | `float64` | Yes | `0..359` | `weather` | Wind direction (`0`–`359°`) at the end of lap $N$. |
| `team_radio` | `bool` | No | `True`, `False` | `team_radio` | `True` if at least one team radio transmission occurred during lap $N$. |
| `is_pit_lap` | `bool` | No | `True`, `False` | `pit` | `True` if a true pit stop occurred at the end of lap $N$ (used to construct target labels). |

## 4. Computed Race-State Columns (Derived from `laps`)

> These fields are computed deterministically during ETL / Replay from lap completion timestamps (`date_start + lap_duration_sec`) rather than ingested from the heavy raw `intervals` or `position` endpoints.

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description (Known at end of Lap $N$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `position` | `int64` | No | `1..22` | `laps` (computed) | Race classification position at the end of lap $N$. |
| `gap_to_leader` | `float64` | Yes | `>= 0.0` | `laps` (computed) | Gap to race leader at the end of lap $N$ in milliseconds (`0.0` for P1; `NaN` if lapped). |
| `gap_to_ahead` | `float64` | Yes | `>= 0.0` | `laps` (computed) | Gap to the car directly ahead at the end of lap $N$ in milliseconds (`NaN` for P1). |
| `gap_to_behind` | `float64` | Yes | `>= 0.0` | `laps` (computed) | Gap to the car directly behind at the end of lap $N$ in milliseconds (`NaN` for last car). |

