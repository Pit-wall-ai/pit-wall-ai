# Dashboard prediction input contract

At the selected lap, the dashboard shows each driver's probability of making
a pit stop within the next two laps. It opens on lap 21 of a simulated race
at Lusail. Use **Importer un CSV** (Import CSV) in the header to replace the
simulated data, and **Réglages du rejeu** (Replay settings) to select a session
and lap.

Provide a UTF-8 CSV with a header row and commas as separators.

| Column | Format |
| --- | --- |
| `session_key` | Positive integer session identifier |
| `driver_number` | Integer from 1 to 99 |
| `lap_number` | Positive integer for the lap the driver just completed |
| `probability` | Probability from 0 to 1, using a decimal point. Leave blank if the prediction is unavailable. |

All four columns are required. Each `(session_key, driver_number, lap_number)`
combination must be unique. The CSV can also include the following context.

| Optional column | Use |
| --- | --- |
| `race_name`, `total_laps` | Race name and total number of laps. Use consistent values within each session. |
| `driver_name`, `position` | Driver name and race position on the selected lap |
| `compound`, `lap_number_stint` | Tyre compound and laps completed in the current stint. The stint count starts at 1. Leave it blank when unknown. |
| `is_pit_lap` | Whether the driver made a pit stop on the lap in this row. Use `True`, `False`, or a blank cell if unknown. |

For prediction exports enriched with Gold data, use `lap_number_stint` from
Gold. If `total_laps` is blank, the dashboard can derive it by adding
`lap_number` and `laps_remaining`. The model supplies `probability`, and
`is_pit_lap` records observed stops. The dashboard ignores other columns,
including the training label `stop_k2`.

The score uses pit stops observed up to the selected lap. A probability of
30% or higher triggers an alert, which is evaluated after two laps. An alert
counts as false if both laps were observed and neither included a pit stop.
Each correctly predicted stop counts once, even if multiple alerts predicted it.

```csv
session_key,driver_number,lap_number,probability
11291,16,30,0.42
11291,44,30,
11291,16,31,0.55
```

On lap 30 in this example, the dashboard shows 42% for driver #16 and marks
the prediction for driver #44 as unavailable.
