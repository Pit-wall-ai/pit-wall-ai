#!/usr/bin/env python3
"""Download free historical OpenF1 data as one JSON file per race and table.

For each completed race in the requested season, download drivers, laps, pit stops,
tyre stints, weather, race control messages, positions, gaps, overtakes, results,
the starting grid and team radio. Store the files in this layout:

    data/raw/2026/meetings.json, sessions.json    season calendar
    data/raw/2026/11412_sao-paulo-grand-prix/     race folder with one JSON file per table
    data/journal.csv                             request log

    python3 download_openf1.py                    # 2026 races
    python3 download_openf1.py --years 2025 2026   # two seasons

The script can run with the Python 3.9+ standard library and resumes by skipping
files already on disk.

The Bronze module uses Client, TABLES and describe to write the same files to S3.

Source: https://openf1.org, an unofficial project for non-commercial use.
The script spaces requests to stay within the free limit of 30 requests per minute.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import ssl
import sys
import time
import unicodedata
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://api.openf1.org/v1"
USER_AGENT = "pit-wall-jedha/1.0 (student project, non-commercial use)"
MIN_INTERVAL = 2.1  # seconds between two requests: the free tier allows 30 a minute
TIMEOUT = 60  # seconds for one request
LIVE_WINDOW = timedelta(minutes=30)  # a session stays paid until 30 minutes after its end
RETRY_PAUSES = (5, 15, 45)  # seconds to wait after a network or server error
RATE_LIMIT_PAUSE = 65  # seconds to wait after an HTTP 429

# (table in the API, key it is filtered on)
TABLES = [
    ("drivers", "session_key"),
    ("laps", "session_key"),
    ("pit", "session_key"),
    ("stints", "session_key"),
    ("weather", "session_key"),
    ("race_control", "session_key"),
    ("position", "session_key"),
    ("intervals", "session_key"),
    ("overtakes", "session_key"),
    ("session_result", "session_key"),
    ("starting_grid", "meeting_key"),
    ("team_radio", "session_key"),
]

CALENDAR = [
    ("meetings", "All Grands Prix in the season, including cancelled events"),
    ("sessions", "All practice, qualifying, sprint and race sessions in the season"),
]


# ---------------------------------------------------------------- small helpers

def say(text=""):
    print(text, flush=True)


def slug(text):
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    # Preserve the fallback used in existing race folder names.
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "sans-nom"


def parse_date(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def format_count(number, singular, plural):
    formatted = "{:,}".format(number).replace(",", " ")
    return "{} {}".format(formatted, singular if number == 1 else plural)


def read_json(path):
    """The list stored in a JSON file, or None if the file is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


def write_json(path, data):
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
    partial.replace(path)


# ------------------------------------------------------------------- the client

class ApiError(Exception):
    """The request failed for good, after the retries."""


class TooMuchData(ApiError):
    """HTTP 422: the API wants a narrower request."""


def retry_after(error):
    try:
        return min(300, max(1, int(error.headers.get("Retry-After", ""))))
    except (TypeError, ValueError, AttributeError):
        return None


class Client:
    """Talks to the API one request at a time, slowly enough for the free tier."""

    def __init__(self, base_url, min_interval, journal_path=None, pause_scale=1.0):
        self.base_url = base_url.rstrip("/")
        self.min_interval = min_interval
        self.journal_path = journal_path
        self.pause_scale = pause_scale
        self.calls = 0
        self._last = 0.0
        try:
            import certifi  # present in most data environments; not required
            self._ssl = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            self._ssl = ssl.create_default_context()

    def _pause(self, seconds, why):
        seconds = seconds * self.pause_scale
        if seconds > 0:
            say("      {}. Waiting {:.0f} s.".format(why, seconds))
            time.sleep(seconds)

    def _log(self, table, params, status, rows, seconds):
        if self.journal_path is None:
            return
        is_new = not self.journal_path.exists()
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.journal_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if is_new:
                # Keep the existing request journal schema.
                writer.writerow(["quand", "table", "filtre", "statut", "lignes", "secondes"])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"), table, urlencode(params),
                status, "" if rows is None else rows, "{:.2f}".format(seconds),
            ])

    def get(self, table, params):
        """The rows of one table for one filter. An empty answer is an empty list."""
        url = "{}/{}?{}".format(self.base_url, table, urlencode(params))
        errors = 0
        rate_hits = 0
        while True:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            started = time.monotonic()
            self._last = started
            self.calls += 1
            try:
                request = Request(url, headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip",
                })
                with urlopen(request, timeout=TIMEOUT, context=self._ssl) as response:
                    body = response.read()
                    if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
                        body = gzip.decompress(body)
                data = json.loads(body.decode("utf-8"))
                if not isinstance(data, list):
                    raise ValueError("Unexpected response: expected a JSON list")
                self._log(table, params, 200, len(data), time.monotonic() - started)
                return data
            except HTTPError as error:
                self._log(table, params, error.code, None, time.monotonic() - started)
                if error.code == 404:  # the API answers "No results found." this way
                    return []
                if error.code == 401:
                    raise ApiError(
                        f"OpenF1 denied anonymous access to {table} (HTTP 401). "
                        "Free access, including access to historical data, may be suspended "
                        "during a live session. Retry after the live window ends."
                    ) from error
                if error.code == 422:
                    raise TooMuchData("The request covers too much data (HTTP 422)")
                if error.code == 429:
                    rate_hits += 1
                    if rate_hits > 6:
                        raise ApiError("Rate limit exceeded (HTTP 429)")
                    self._pause(retry_after(error) or RATE_LIMIT_PAUSE,
                                "Rate limit reached")
                    continue
                if error.code < 500:
                    raise ApiError("The server rejected the request (HTTP {})".format(error.code))
                problem = "Server error (HTTP {})".format(error.code)
            except (OSError, ValueError, EOFError, zlib.error) as error:
                # Preserve the error status used by existing request journals.
                self._log(table, params, "erreur", None, time.monotonic() - started)
                problem = "{} ({})".format(error, type(error).__name__)
            errors += 1
            if errors > len(RETRY_PAUSES):
                raise ApiError(problem)
            self._pause(RETRY_PAUSES[errors - 1], problem)


# ----------------------------------------------------------- what to download

def load_calendar(client, year, year_dir):
    """Meetings and sessions of one season. Asked again on every run: the calendar moves."""
    found = {}
    for name, _about in CALENDAR:
        path = year_dir / (name + ".json")
        rows = None
        try:
            rows = client.get(name, {"year": year})
        except ApiError as error:
            if not path.exists():
                raise
            say("  {} {}: {}. Using the calendar saved on disk.".format(
                name, year, error))
        if rows:
            write_json(path, rows)
        found[name] = rows or read_json(path) or []
    return found["meetings"], found["sessions"]


def pick_sessions(sessions, wanted, now):
    """Finished sessions of the wanted kinds, oldest first, plus two counts."""
    wanted = {name.lower() for name in wanted}
    done, cancelled, upcoming = [], 0, 0
    for session in sessions:
        if str(session.get("session_name", "")).lower() not in wanted:
            continue
        if session.get("is_cancelled"):
            cancelled += 1
            continue
        end = parse_date(session.get("date_end"))
        if end is None or end + LIVE_WINDOW > now:
            upcoming += 1
            continue
        done.append(session)
    done.sort(key=lambda session: str(session.get("date_start")))
    return done, cancelled, upcoming


def describe(session, meetings_by_key, year_dir):
    meeting = meetings_by_key.get(session.get("meeting_key"), {})
    name = meeting.get("meeting_name") or "{} ({})".format(
        session.get("country_name"), session.get("location"))
    session_name = str(session.get("session_name", ""))
    folder = "{}_{}".format(session.get("session_key"), slug(name))
    if session_name.lower() != "race":
        folder += "_" + slug(session_name)
    return {
        "session_key": session.get("session_key"),
        "meeting_key": session.get("meeting_key"),
        "name": name,
        "session_name": session_name,
        "place": session.get("location") or "",
        "day": str(session.get("date_start", ""))[:10],
        "dir": year_dir / folder,
    }


def download_table(client, race, table, key):
    params = {key: race[key]}
    try:
        return client.get(table, params)
    except TooMuchData:
        # Ask again, one driver at a time.
        drivers = read_json(race["dir"] / "drivers.json") or []
        numbers = sorted({d.get("driver_number") for d in drivers
                          if d.get("driver_number") is not None})
        if not numbers:
            raise
        rows = []
        for number in numbers:
            rows.extend(client.get(table, dict(params, driver_number=number)))
        return rows


def download_year(client, races, tables, refresh):
    todo = [(race, table, key) for race in races for table, key in tables
            if refresh or not (race["dir"] / (table + ".json")).exists()]
    if not todo:
        say("  All requested files are already on disk.")
        return []
    minutes = len(todo) * max(client.min_interval, 0.3) / 60
    say("  {} remaining, about {:.0f} min (free tier: 30 requests per minute).".format(
        format_count(len(todo), "request", "requests"), max(1, minutes)))
    failures = []
    width = len(str(len(todo)))
    for index, (race, table, key) in enumerate(todo, 1):
        label = "[{}/{}] {} · {}".format(str(index).rjust(width), len(todo), race["name"], table)
        try:
            rows = download_table(client, race, table, key)
        except ApiError as error:
            failures.append((race["name"], table, str(error)))
            say("  {}: Failed. {}".format(label, error))
            continue
        write_json(race["dir"] / (table + ".json"), rows)
        say("  {}: {}".format(label, format_count(len(rows), "row", "rows")))
    return failures


# ------------------------------------------------------------------------ main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Download free historical OpenF1 race data as JSON files.")
    parser.add_argument("--years", nargs="+", type=int, default=[2026], metavar="YEAR",
                        help="seasons to download, starting from 2023 (default: 2026)")
    parser.add_argument("--sessions", nargs="+", default=["Race"], metavar="SESSION",
                        help="session types, for example Race Sprint (default: Race)")
    parser.add_argument("--no-intervals", action="store_true",
                        help="skip the intervals table, the largest download")
    parser.add_argument("--refresh", action="store_true",
                        help="download all files again, including those already on disk")
    parser.add_argument("--out", default=None, metavar="DIRECTORY",
                        help="output directory (default: data next to the script)")
    parser.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    parser.add_argument("--min-interval", type=float, default=MIN_INTERVAL, help=argparse.SUPPRESS)
    parser.add_argument("--pause-scale", type=float, default=1.0, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

    out = (Path(args.out).expanduser().resolve() if args.out
           else Path(__file__).resolve().parent / "data")
    tables = [t for t in TABLES if not (args.no_intervals and t[0] == "intervals")]
    min_interval = args.min_interval
    if args.base_url == BASE_URL:
        min_interval = max(min_interval, 2.0)  # never faster than the free tier allows
    client = Client(args.base_url, min_interval, out / "journal.csv", args.pause_scale)
    now = datetime.now(timezone.utc)

    say("OpenF1 · Seasons: {} · Sessions: {}".format(
        ", ".join(str(y) for y in sorted(set(args.years))), ", ".join(args.sessions)))
    say("Output directory: {}".format(out))

    n_races, failures = 0, []
    try:
        for year in sorted(set(args.years)):
            year_dir = out / "raw" / str(year)
            say("")
            try:
                meetings, sessions = load_calendar(client, year, year_dir)
            except ApiError as error:
                say("Could not load the OpenF1 calendar: {}".format(error))
                say("Run the same command after resolving the error.")
                return 2
            done, cancelled, upcoming = pick_sessions(sessions, args.sessions, now)
            by_key = {meeting.get("meeting_key"): meeting for meeting in meetings}
            races = [describe(session, by_key, year_dir) for session in done]
            if not sessions:
                say("{}: No sessions found.".format(year))
            else:
                say("{} · Completed: {} · Cancelled: {} · Upcoming: {}".format(
                    year, len(races), cancelled, upcoming))
            if races:
                failures += download_year(client, races, tables, args.refresh)
            n_races += len(races)
    except KeyboardInterrupt:
        say("")
        say("Interrupted. Run the same command to resume the download.")
        return 130

    say("")
    if not n_races:
        say("No completed sessions to process.")
        return 1
    say("Finished processing {}. JSON files are in {}.".format(
        format_count(n_races, "session", "sessions"), out / "raw"))
    if failures:
        say("")
        say("{} failed. Run the command again without --refresh to download the remaining files.".format(
            format_count(len(failures), "request", "requests")))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
