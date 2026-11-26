"""Validate the Bronze fields consumed by Silver and preserve rejected rows."""

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd

if __package__:
    from .schema_lap_state import ALLOWED_COMPOUNDS, WEATHER_RANGES
else:
    from schema_lap_state import ALLOWED_COMPOUNDS, WEATHER_RANGES


REQUIRED_TABLES = {"laps.json", "stints.json", "pit.json"}
DRIVER = ("session_key", "driver_number")
LAP = (*DRIVER, "lap_number")
COMPOUND_ALIASES = {"TEST_UNKNOWN": "UNKNOWN"}


def integer(minimum=1, maximum=2**63 - 1):
    return lambda v: type(v) is int and minimum <= v <= maximum


def number(minimum=None, maximum=None, *, positive=False):
    def check(value):
        if type(value) not in (int, float):
            return False
        try:
            finite = math.isfinite(value)
        except OverflowError:
            return False
        return (
            finite
            and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum)
            and (not positive or value > 0)
        )

    return check


def timestamp(value):
    if not isinstance(value, str) or "T" not in value:
        return False
    try:
        pd.Timestamp(datetime.fromisoformat(value)).as_unit("ns")
    except (ValueError, OverflowError):
        return False
    return True


def text(value):
    return isinstance(value, str) and bool(value.strip())


def flag(value):
    return type(value) is bool or type(value) is int and value in (0, 1)


# Required and nullable fields are limited to the values Silver actually consumes.
SESSION = {"session_key": integer()}
DRIVERS = {**SESSION, "driver_number": integer(1, 99)}
LAPS = {**DRIVERS, "lap_number": integer()}
OBSERVATION = {**SESSION, "date": timestamp}
DRIVER_OBSERVATION = {**DRIVERS, "date": timestamp}
SCHEMAS = {
    "laps.json": (LAPS, {
        "date_start": timestamp, "lap_duration": number(maximum=pd.Timedelta.max.total_seconds(), positive=True),
        "is_pit_out_lap": flag,
    }, LAP),
    "stints.json": ({
        **DRIVERS, "lap_start": integer(),
        "compound": lambda v: isinstance(v, str) and (v in ALLOWED_COMPOUNDS or v in COMPOUND_ALIASES),
    }, {"lap_end": integer(), "tyre_age_at_start": integer(0)}, (*DRIVER, "lap_start")),
    "pit.json": (LAPS, {
        "date": timestamp, "pit_duration": number(0), "lane_duration": number(0), "stop_duration": number(0),
    }, LAP),
    "weather.json": (OBSERVATION, {
        "rainfall": lambda v: type(v) is bool or number(0)(v),
        **{name: number(*limits) for name, limits in WEATHER_RANGES.items()},
        "wind_direction": number(0, 360),
    }, ("session_key", "date")),
    "race_control.json": (OBSERVATION, {
        "category": text, "scope": text, "flag": text, "sector": integer(),
        "message": lambda v: isinstance(v, str), "lap_number": integer(0), "driver_number": integer(1, 99),
    }, ("session_key", "date", "category", "scope", "flag", "sector", "message", "lap_number", "driver_number")),
    "team_radio.json": (DRIVER_OBSERVATION, {
        "recording_url": text,
    }, (*DRIVER, "date", "recording_url")),
}


def validate_required(row, required, session):
    if not isinstance(row, dict):
        return "schema", "Expected a JSON object"
    missing = [name for name in required if row.get(name) is None]
    if missing:
        return "schema", "Missing required fields: " + ", ".join(missing)
    invalid = [
        name for name, check in required.items() if not check(row[name])
    ]
    if invalid:
        return "invalid_value", "Invalid type or value: " + ", ".join(invalid)
    if session is not None and row["session_key"] != session:
        return "invalid_value", f"Expected session_key {session}"
    return None


def clean_fields(row, table, optional):
    issues = {
        name: "Invalid type or value"
        for name, check in optional.items() if row.get(name) is not None and not check(row[name])
    }
    clean = {**row, **dict.fromkeys(issues)} if issues else row
    if table == "stints.json" and row["compound"] in COMPOUND_ALIASES:
        compound = COMPOUND_ALIASES[row["compound"]]
        issues["compound"] = f"Normalized {row['compound']} to {compound}"
        clean = {**clean, "compound": compound}
    if table == "stints.json" and clean.get("lap_end") is not None and clean["lap_end"] < clean["lap_start"]:
        issues["lap_end"] = "lap_end precedes lap_start"
        clean = {**clean, "lap_end": None}
    if table == "laps.json" and clean.get("date_start") is not None and clean.get("lap_duration") is not None:
        try:
            pd.Timestamp(clean["date_start"]).as_unit("ns") + pd.Timedelta(seconds=clean["lap_duration"])
        except (ValueError, OverflowError):
            issues["lap_duration"] = "Lap end timestamp is out of range"
            clean = {**clean, "lap_duration": None}
    return clean, issues


def lap_gaps(rows):
    by_driver = defaultdict(list)
    for row in rows:
        by_driver[(row["session_key"], row["driver_number"])].append(row["lap_number"])
    gaps = []
    for (session, driver), numbers in sorted(by_driver.items()):
        previous = 0
        for number in sorted(numbers):
            if number > previous + 1:
                gaps.append({"session_key": session, "driver_number": driver,
                             "first_missing_lap": previous + 1, "last_missing_lap": number - 1})
            previous = number
    return gaps


class ValidationAudit:
    def __init__(self):
        self.load_id = uuid4().hex
        self.tables = []
        self.rejected = []
        self.failures = []

    def read(self, folder, table, session=None):
        required, optional, keys = SCHEMAS[table]
        path = folder / table
        stats = {
            "course": folder.name, "table": table, "status": "ok",
            "input_rows": 0, "accepted_rows": 0, "rejected_rows": 0,
            "rejection_counts": {}, "missing_laps": 0, "corrected_fields": 0,
        }
        self.tables.append(stats)
        if not path.exists():
            stats["status"] = "missing"
            if table in REQUIRED_TABLES:
                raise ValueError(f"Missing {table}")
            return pd.DataFrame()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError("Expected a JSON array")
        except (ValueError, UnicodeError) as error:
            stats.update(status="invalid_file", error=str(error))
            if table in REQUIRED_TABLES:
                raise ValueError(f"Invalid {table}: {error}") from error
            return pd.DataFrame()

        stats["input_rows"] = len(data)
        reasons = Counter()

        def reject(index, row, code, reason):
            reasons[code] += 1
            self.rejected.append({
                "course": folder.name, "table": table, "source_row": index,
                "reason_code": code, "reason": reason, "raw_json": json.dumps(row, ensure_ascii=False),
            })

        candidates = []
        for index, row in enumerate(data, 1):
            issue = validate_required(row, required, session)
            if issue:
                reject(index, row, *issue)
            else:
                clean, field_issues = clean_fields(row, table, optional)
                candidates.append((index, clean, field_issues))

        if table == "laps.json":
            # Check later lap numbers first so a fallback only uses a retained row.
            candidates.sort(key=lambda pair: -pair[1]["lap_number"])
        timed_starts = set()
        accepted = []
        seen = set()
        corrections = []
        for index, row, field_issues in candidates:
            if table == "laps.json":
                next_key = (row["session_key"], row["driver_number"], row["lap_number"] + 1)
                if (row.get("date_start") is None or row.get("lap_duration") is None) and next_key not in timed_starts:
                    detail = f" ({', '.join(field_issues)})" if field_issues else ""
                    reject(index, data[index - 1], "missing_timing", f"No lap end or consecutive next-lap start{detail}")
                    continue
            key = tuple(row.get(name) for name in keys)
            if key in seen:
                reject(index, data[index - 1], "duplicate", f"Duplicate key {key}")
                continue
            seen.add(key)
            accepted.append(row)
            if field_issues:
                corrections.append({"source_row": index, "fields": field_issues})
            if table == "laps.json" and row.get("date_start") is not None:
                timed_starts.add(key)

        stats.update(accepted_rows=len(accepted), rejected_rows=sum(reasons.values()), rejection_counts=dict(reasons))
        if corrections:
            stats["field_corrections"] = sorted(corrections, key=lambda row: row["source_row"])
            counts = Counter(name for row in corrections for name in row["fields"])
            stats["field_correction_counts"] = dict(counts)
            stats["corrected_fields"] = counts.total()
        stats["accepted_null_counts"] = {
            name: count for name in optional if (count := sum(row.get(name) is None for row in accepted))
        }
        if table == "laps.json":
            gaps = lap_gaps(accepted)
            stats["lap_gaps"] = gaps
            stats["missing_laps"] = sum(gap["last_missing_lap"] - gap["first_missing_lap"] + 1 for gap in gaps)
        if accepted:
            # Keep additional source columns, including the raw stop audit fields.
            frame = pd.DataFrame(accepted)
            return frame.reindex(columns=sorted(set(frame.columns) | set(required) | set(optional)))
        return pd.DataFrame({name: pd.Series(dtype="int64" if name in required else "object")
                             for name in required | optional})

    def write(self, folder, year, status, *, error=None):
        folder = folder / "loads" / self.load_id
        rejected = folder / "rejected" / "rows.csv"
        rejected.parent.mkdir(parents=True, exist_ok=True)
        with rejected.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["course", "table", "source_row", "reason_code", "reason", "raw_json"])
            writer.writeheader()
            writer.writerows(sorted(self.rejected, key=lambda row: (row["course"], row["table"], row["source_row"])))
        report = folder / "load_report.json"
        report.write_text(json.dumps({
            "load_id": self.load_id, "season": int(year), "reported_at": datetime.now(timezone.utc).isoformat(),
            "status": status, "error": error, "table_checks": self.tables, "race_errors": self.failures,
            "summary": {field: sum(row[field] for row in self.tables)
                        for field in ("input_rows", "accepted_rows", "rejected_rows", "missing_laps",
                                      "corrected_fields")},
        }, indent=2) + "\n", encoding="utf-8")
        return report, rejected
