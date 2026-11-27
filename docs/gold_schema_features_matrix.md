# 🏆 Gold Layer Schema: `features_matrix`

**Version:** 1.2

**Status:** Active

**Granularity:** One row per Grand Prix (`session_key`), driver (`driver_number`), and completed lap (`lap_number`).

**Produced by:** Shared Feature Engineering Module (`src/pitwall/processing/features.py`)

### Publish to S3

Airflow publishes Gold after Silver and passes the Silver object key from the same DAG run.
To publish a season from its current Silver manifest, run from the repository root with AWS credentials configured:

```sh
AWS_PROFILE=pitwall AWS_DEFAULT_REGION=eu-north-1 \
  uv run --locked python -m pitwall.processing.gold_s3 2026 --bucket pitwall-ai-data
```

Consumers can read `gold/openf1/<year>/latest.json` and fetch the object named by
`files["features_matrix.csv"]`. The manifest also records the source Silver object key
and the Gold row count. The publisher updates the manifest after uploading the CSV.

## 1. Purpose & Parity Guarantee

The `features_matrix` represents the **Gold layer** consumed identically by:

1. **Batch Training & Walk-Forward Backtesting** (`src/pitwall/models/`), where target labels (`stop_k1`, `stop_k2`, `stop_k3`) are attached.

2. **Real-Time / Replay Inference** (`src/pitwall/replay/`), where target labels are omitted (`NaN` / stripped) and features are computed strictly using causal windows ($\le N$).

## 2. Primary Keys (Composite Identifier)

> **Note:** `session_key` is carried over from Silver `lap_state` strictly as a row identifier and grouping key (e.g., for walk-forward race splits and causal groupbys). It must **not** be passed as a numeric input feature to ML models.

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description (Known at end of Lap $N$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `session_key` | `int64` | No | `> 0` | `laps` | Unique OpenF1 identifier for the Grand Prix race session. |
| `driver_number` | `int64` | No | `1..99` | `laps` | Official FIA racing number of the driver. |
| `lap_number` | `int64` | No | `>= 1` | `laps` | Number of the lap just completed ($N$). |

## 3. Base Features (Carried Over from Silver `lap_state`)

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description (Known at end of Lap $N$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `season` | `int64` | No | `2023..2026` | Bronze folder name | Championship year. |
| `is_pit_out_lap` | `bool` | No | `True`, `False` | `laps` | `True` if the driver exited the pit lane at the start of lap $N$. |
| `stint_number` | `Int64` | Yes | `>= 1` | `stints` | Current stint count for the driver up to lap $N$ (empty when the tyre set is not known). |
| `compound` | `string` | Yes | `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`, `UNKNOWN` | `stints` | Tire compound fitted on the car during lap $N$ (empty when the tyre set is not known). |
| `lap_number_stint` | `Int64` | Yes | `>= 1` | Silver | Laps completed on the current stint at the end of lap $N$ (1 on the first lap of the stint, empty when the tyre set is not known). |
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
| `position` | `int64` | No | `1..22` | `laps` (computed) | Race classification position at the end of lap $N$. |
| `gap_to_leader` | `float64` | Yes | `>= 0.0` | `laps` (computed) | Gap to race leader at the end of lap $N$ in seconds (`0.0` for P1). Raw value: it is not empty for a lapped car. |
| `gap_to_ahead` | `float64` | Yes | `>= 0.0` | `laps` (computed) | Gap to the car directly ahead at the end of lap $N$ in seconds (`NaN` for P1). |

## 4. Engineered Features (Computed from Silver `lap_state`)

> **Note:** All rolling windows and historical reference statistics (e.g., `tyre_age_compound`) must be computed strictly using data available up to lap $N$ (and prior races only for historical averages) to prevent data leakage.

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description (Known at end of Lap $N$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `started_raining` | `bool` | No | `True`, `False` | Silver (computed) | `True` if `rainfall(N) == True` and `rainfall(N-1)` for the same driver and session was `False`. |
| `stopped_raining` | `bool` | No | `True`, `False` | Silver (computed) | `True` if `rainfall(N) == False` and `rainfall(N-1)` for the same driver and session was `True`. |
| `lap_speed_variation` | `float64` | Yes | Any float | Silver (computed) | 3-lap rolling average pace difference between lap $N$ and lap $N-2$ (`NaN` if `lap_number_stint <= 5`). |
| `lap_delta_to_stint_best` | `float64` | Yes | `>= 0.0` | Silver (computed) | `lap_duration_sec - min(lap_duration_sec for same stint up to lap N)` (`NaN` if `lap_number_stint <= 5`). |
| `race_completed_pct` | `float64` | No | `0.0..100.0` | Silver (computed) | Percentage of race distance completed: `(lap_number / total_laps) * 100`. `total_laps` is the scheduled number of laps. |
| `laps_remaining` | `Int64` | No | `>= 0` | Silver (computed) | Scheduled laps left after lap $N$: `total_laps - lap_number`. |
| `total_tyre_age` | `Int64` | Yes | `>= 1` | Silver (computed) | Cumulative age of the tire set: `tyre_age_at_start + lap_number_stint` (empty when the tyre set is not known). |
| `tyre_age_compound` | `float64` | Yes | `>= 0.0` | Silver (computed) | Tire age normalized by compound lifespan: `total_tyre_age / average_age_at_pit_stop(compound)` (computed strictly from prior races). Empty for the first race of the file, for a compound never seen in a stop before, or when the tyre set is not known. |
| `lap_delta_to_ahead` | `float64` | Yes | Any float | Silver (computed) | Pace delta vs. the car directly ahead: `lap_duration_sec(driver) - lap_duration_sec(driver at position - 1)` (`NaN` for P1 or missing lap times). |

## 5. Target Labels (Training & Evaluation Only)

> **Warning:** These columns look ahead into laps $N+1 \dots N+3$ and must **never** be included in the inference feature vector (`X`). They are only populated in offline batch datasets for training and backtesting.

| Column Name | Type | Nullable | Constraints / Allowed Values | Source | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `stop_k1` | `Int64` | Yes | `0`, `1` | Silver (computed) | `True` if `is_pit_lap(N+1) == True` (`NaN` on the final lap or during live/replay inference). |
| `stop_k2` | `Int64` | Yes | `0`, `1` | Silver (computed) | **Primary target.** `True` if `is_pit_lap(N+1) == True` or `is_pit_lap(N+2) == True`. |
| `stop_k3` | `Int64` | Yes | `0`, `1` | Silver (computed) | `True` if `is_pit_lap(N+1) == True` or `is_pit_lap(N+2) == True` or `is_pit_lap(N+3) == True`. |

## 6. Control Columns (Not Model Inputs)

| Column Name | Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `race_date` | `date` | No | Date of the race (first lap start). Used to order races in the walk-forward and for `tyre_age_compound`. |
| `split` | `string` | No | `train` or `inference` (Las Vegas 2026 is held out of training and used for the replay). |
