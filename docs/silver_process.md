# Silver OpenF1: how it is built, and why

## 1. In one sentence
Silver turns the raw OpenF1 JSON files (Bronze) into **one CSV per year**: `lap_state.csv`, one row per **driver and per lap**, with only what is known **at the end of the lap**. No model, no features: that is the job of Gold.

| Layer | Content |
|---|---|
| Bronze | raw JSON, never modified |
| Silver | `lap_state`: cleaned data, one row per driver and per lap (28 columns, Guillaume's data contract + `course`) |
| Gold | features, label "stop within the next 2 laps", walk-forward split |

Code: `src/processing/silver.py` (one function per step), tests in `tests/test_silver.py`.
Outputs in `data/silver/openf1/<YEAR>/`: `lap_state.csv`, `pit_rejected.csv` (rejected stops + reason), `quality_report_<YEAR>.csv`.

## 2. The 7 steps (one race at a time)
1. **Laps**: read `laps.json`, remove duplicates, compute the end time of each lap. A lap without an end time (last lap of a driver who retires) is dropped.
2. **Stints**: remove "ghost" stints (same compound and fewer than 3 laps). From the rest we get compound, stint number and tyre age.
3. **Pit stops**: a stop from `pit.json` is a *real stop* if it matches the start of a real stint. Otherwise it is rejected with a reason.
4. **Track status**: GREEN, YELLOW, VSC, SC or RED, from `race_control.json` (the most severe one during the lap).
5. **Weather**: last known measure at the end of the lap (10 minutes old at most).
6. **Radio**: `team_radio` = the driver had a message during the lap.
7. **Position and gaps**: computed from the order of arrival on the line at each lap (gaps in milliseconds).

## 3. Exceptions found in 2026
| Problem | What we saw | What we do |
|---|---|---|
| Different VSC wording | 2026 writes `VSC DEPLOYED` / `VSC ENDING` | both wordings (2025 and 2026) are accepted |
| Safety Car without end message | 15 `SAFETY CAR DEPLOYED` for 12 `SAFETY CAR IN THIS LAP` (3 missing) | the neutralisation ends at the next green flag / track clear, with a warning |
| Red flag announced by a message | Italy: "RED FLAG - RACE SUSPENDED" in category `Other`, no `flag = RED` row | a message starting with `RED FLAG` opens a RED window (Monaco, Dutch, Italy, Mexico) |
| Very long stops | up to 2150 s under a red flag | stops longer than 60 s are rejected (`pit_rejected.csv`), as in the contract |
| Inconsistent `pit.json` (Australia) | stops on the wrong lap or missing, while `stints.json` and `laps.json` agree | stop recovered with the pit out lap (`is_pit_out_lap`): 14 stops |
| Wind direction at 360° | the contract goes from 0 to 359 | 360 becomes 0 |
| Pressure in Mexico (~780 mbar) | outside the contract bounds 900-2000 | bounds to review (see §4) |
| Las Vegas, driver 30, lap 1 | `date_start` is empty | the lap end time comes from the lap duration; the empty `date_start` stays empty |

## 4. Points to validate together
- `compound`: 2 `UNKNOWN` rows. Add it to the allowed values?
- `pressure`: contract bounds from 900-2000 to about 700-1100.
- Gaps in **milliseconds** (lap duration is in seconds): intended?
- `gap_to_leader` empty for a lapped driver ("+1 LAP"). OK?
- `gap_to_behind` uses the arrival time of the car behind: a few seconds "from the future". To avoid as a feature?
- 60 s threshold: a few stops of 62 to 66 s (Monaco, laps 67-68) are rejected.

## 5. 2026 result
21 races, 24 524 laps, 28 columns, 0 duplicates on the key (session, driver, lap), **1.52 stops per driver** on average. Races in `special_regime` (red flag): Monaco, Dutch, Italy, Mexico.

## 6. What is left
- Ticket #12: a test checking there is one session per race (sprint grids not duplicated).
- Next: Gold (features, label, walk-forward), then XGBoost.
