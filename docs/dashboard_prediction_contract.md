# Dashboard prediction data contract

At the selected lap, the dashboard shows each driver's probability of making
a pit stop within the next two laps. With the prediction API configured, it
opens Las Vegas (session `11420`). Without an API URL, it uses a simulated
race at Las Vegas. Playback starts automatically at the first available lap,
advances every second by default, and stops at the last available lap. Use
**Seconds per lap** to adjust the speed, or **Pause** or the lap selector to stop playback.

Both replay modes render records with the same fields.

| Column | Format |
| --- | --- |
| `session_key` | Positive integer session identifier |
| `driver_number` | Integer from 1 to 99 |
| `lap_number` | Positive integer for the lap the driver just completed |
| `probability` | Probability from 0 to 1, or null if the prediction is unavailable |

All four columns are required. Each `(session_key, driver_number, lap_number)`
combination must be unique. A record can also include the following context.

| Optional column | Use |
| --- | --- |
| `race_name`, `total_laps` | Race name and total number of laps. Use consistent values within each session. |
| `driver_name`, `position` | Driver name and race position on the selected lap |
| `compound`, `lap_number_stint` | Tyre compound and laps completed in the current stint. The stint count starts at 1 and can be null when unknown. |
| `is_pit_lap` | Whether the driver made a pit stop on the lap in this row, or null when unknown |

In model replay, `lap_number_stint` and `position` come from Gold. The dashboard
derives `total_laps` by adding `lap_number` and `laps_remaining`. FastAPI provides
`probability` and the matching Silver snapshot provides `is_pit_lap`. The dashboard ignores other fields,
including the training label `stop_k2`.

The score uses pit stops observed up to the selected lap. A probability of
15% or higher triggers an alert, which is evaluated after two laps. An alert
counts as false if both laps were observed and neither included a pit stop.
Each correctly predicted stop counts once, even if multiple alerts predicted it.

```json
[
  {"session_key": 11291, "driver_number": 16, "lap_number": 30, "probability": 0.42},
  {"session_key": 11291, "driver_number": 44, "lap_number": 30, "probability": null},
  {"session_key": 11291, "driver_number": 16, "lap_number": 31, "probability": 0.55}
]
```

On lap 30 in this example, the dashboard shows 42% for driver #16 and marks
the prediction for driver #44 as unavailable.
