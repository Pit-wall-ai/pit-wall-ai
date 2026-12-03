"""Shared data contract for the dashboard's simulated and model predictions."""

from collections.abc import Iterable, Mapping

import pandas as pd


KEYS = ["session_key", "driver_number", "lap_number"]
COLUMNS = [*KEYS, "probability"]
CONTEXT_COLUMNS = [
    "driver_name",
    "position",
    "compound",
    "lap_number_stint",
    "race_name",
    "total_laps",
    "is_pit_lap",
    "track_status",
    "rainfall",
    "track_temperature",
    "air_temperature",
]
ALERT_THRESHOLD = 0.15
HORIZON = 2
REPLAY_RACE = "Qatar"


def optional_int(record, column, minimum, index):
    value = record.get(column)
    if value is None or not str(value).strip():
        return None
    text = str(value).strip()
    if not text.isascii() or not text.isdecimal() or int(text) < minimum:
        raise ValueError(f"Prediction {index} requires {column} to be an integer of at least {minimum}.")
    return int(text)


def optional_float(record, column, index):
    value = record.get(column)
    if value is None or not str(value).strip():
        return None
    try:
        return float(str(value).strip())
    except ValueError as error:
        raise ValueError(f"Prediction {index} requires {column} to be a valid number.") from error


def optional_bool(record, column, index):
    value = record.get(column)
    text = "" if value is None else str(value).strip().lower()
    if not text:
        return None
    if text not in {"true", "false", "1", "0"}:
        raise ValueError(f"Prediction {index} requires a boolean value for {column}.")
    return text in {"true", "1"}


def prediction_frame(records: Iterable[Mapping[str, object]]) -> pd.DataFrame:
    """Validate the required predictions and any recognized context columns."""
    rows = []
    seen = set()
    for index, record in enumerate(records, start=1):
        if not set(COLUMNS).issubset(record):
            raise ValueError(f"Prediction {index} is missing required columns.")

        row = {}
        for column in KEYS:
            value = str(record[column]).strip()
            if not value.isascii() or not value.isdecimal():
                raise ValueError(f"Prediction {index} requires {column} to be a positive integer.")
            number = int(value)
            if number < 1 or (column == "driver_number" and number > 99):
                raise ValueError(f"Prediction {index} has an out-of-range value for {column}.")
            row[column] = number

        key = tuple(row[column] for column in KEYS)
        if key in seen:
            raise ValueError(f"Prediction {index} has a duplicate key {key}.")
        seen.add(key)

        raw_probability = record["probability"]
        probability = None
        if raw_probability is not None and str(raw_probability).strip():
            try:
                probability = float(str(raw_probability))
            except ValueError as error:
                raise ValueError(f"Prediction {index} has an invalid probability.") from error
            if not 0 <= probability <= 1:
                raise ValueError(f"Prediction {index} requires a probability between 0 and 1.")
        row["probability"] = probability
        for column in ("driver_name", "compound", "race_name", "track_status"):
            value = record.get(column)
            row[column] = (str(value).strip() or None) if value is not None else None
        row["position"] = optional_int(record, "position", 1, index)
        row["lap_number_stint"] = optional_int(record, "lap_number_stint", 1, index)
        row["total_laps"] = optional_int(record, "total_laps", row["lap_number"], index)
        if row["total_laps"] is None:
            laps_remaining = optional_int(record, "laps_remaining", 0, index)
            if laps_remaining is not None:
                row["total_laps"] = row["lap_number"] + laps_remaining
        row["is_pit_lap"] = optional_bool(record, "is_pit_lap", index)
        row["rainfall"] = optional_bool(record, "rainfall", index)
        row["track_temperature"] = optional_float(record, "track_temperature", index)
        row["air_temperature"] = optional_float(record, "air_temperature", index)
        rows.append(row)
    if not rows:
        raise ValueError("No predictions are available.")
    return pd.DataFrame(rows, columns=[*COLUMNS, *CONTEXT_COLUMNS]).astype({
        "probability": "Float64",
        "position": "Int64",
        "lap_number_stint": "Int64",
        "total_laps": "Int64",
        "is_pit_lap": "boolean",
        "rainfall": "boolean",
        "track_temperature": "Float64",
        "air_temperature": "Float64",
    })


def score_at_lap(predictions: pd.DataFrame, lap: int) -> tuple[int, int, int, int] | None:
    """Score one session using confirmed stop detections and completed alert windows."""
    history = predictions.query("lap_number <= @lap")
    outcomes = history.set_index(["driver_number", "lap_number"])["is_pit_lap"].dropna().to_dict()
    if not outcomes:
        return None
    stops = {key for key, stopped in outcomes.items() if stopped}

    # Ignore alerts emitted on the pit-in lap itself (the stop is already happening),
    # and evaluate alerts up to lap - 1 so stops in {N+1, N+2} are counted as soon as observed.
    not_pitting_now = history["is_pit_lap"].fillna(False).eq(False)
    alerts = history.loc[
        history["lap_number"].lt(lap)
        & not_pitting_now
        & history["probability"].ge(ALERT_THRESHOLD)
    ]
    detected = set()
    false_alerts = judged = 0
    for alert in alerts.itertuples(index=False):
        window = {(alert.driver_number, alert.lap_number + offset) for offset in range(1, HORIZON + 1)}
        matching = window & stops
        if matching:
            detected.update(matching)
            judged += 1
        elif alert.lap_number <= lap - HORIZON and window.issubset(outcomes):
            false_alerts += 1
            judged += 1
    return len(detected), len(stops), false_alerts, judged


# Checkpoint values for the simulated grid at lap 21.
DEMO_GRID = [
    (7, "L. Ferrand", "HARD", 11, 2), (23, "K. Osei", "HARD", 9, 1),
    (12, "T. Lindqvist", "MEDIUM", 21, 37), (42, "R. Alvarez", "SOFT", 6, 2),
    (19, "M. Aubert", "MEDIUM", 24, 46), (57, "J. Nakamura", "HARD", 12, 3),
    (33, "S. Brandt", "MEDIUM", 22, 31), (88, "A. Costa", "HARD", 11, 2),
    (64, "E. Novak", "SOFT", 3, 1), (28, "P. Duval", "MEDIUM", 21, 22),
    (71, "H. Okafor", "HARD", 14, 3), (95, "C. Reyes", "MEDIUM", 23, 27),
    (36, "B. Moreau", "HARD", 21, 6), (9, "D. Varga", "MEDIUM", 13, 2),
    (48, "F. Lund", "HARD", 21, 5), (15, "G. Pereira", "MEDIUM", 22, 28),
    (26, "I. Kowalski", "HARD", 8, 1), (50, "O. Brennan", "MEDIUM", 19, 14),
    (90, "N. Ricci", "SOFT", 10, 4), (2, "W. Hart", "HARD", 15, 2),
]


def simulated_predictions() -> pd.DataFrame:
    """Generate a fictitious race with known alert outcomes at lap 21."""
    stops = {driver: [21 - age] for driver, _, _, age, _ in DEMO_GRID if age < 21}
    stops.update({12: [22], 19: [23], 33: [25]})
    alerts = {(driver, stops[driver][0] - HORIZON) for driver in (7, 23, 42, 57, 88, 64, 71)}
    alerts.update({(12, 4), (19, 6), (33, 8), (28, 10), (95, 12), (36, 14), (48, 15), (15, 17)})
    rows = []
    for position, (driver, name, compound, _, probability) in enumerate(DEMO_GRID, 1):
        other_compound = "MEDIUM" if compound == "HARD" else "HARD"
        driver_stops = stops.get(driver, [])
        for lap in range(1, 58):
            last_stop = max((stop for stop in driver_stops if stop < lap), default=0)
            fitted = compound
            if (driver_stops and lap <= driver_stops[0] < 21) or last_stop > 21:
                fitted = other_compound
            prediction = (3 + (position * 7 + lap * 3) % 24) / 100
            if (driver, lap) in alerts:
                prediction = 0.45
            if lap == 21:
                prediction = probability / 100
            rows.append({
                "session_key": 1,
                "driver_number": driver,
                "lap_number": lap,
                "probability": prediction,
                "driver_name": name,
                "position": position,
                "compound": fitted,
                "lap_number_stint": lap - last_stop,
                "race_name": REPLAY_RACE,
                "total_laps": 57,
                "is_pit_lap": lap in driver_stops,
                "track_status": "GREEN",
                "rainfall": False,
                "track_temperature": 34.0,
                "air_temperature": 26.0,
            })
    return prediction_frame(rows)
