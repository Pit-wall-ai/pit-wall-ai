#!/usr/bin/env python3
"""Télécharge l'historique gratuit d'OpenF1 : un fichier JSON par course et par table.

Pour chaque course terminée de la saison demandée, le script récupère les pilotes,
les tours, les arrêts aux stands, les relais de pneus, la météo, les messages de la
direction de course, les positions, les écarts, les dépassements, le classement, la
grille et les radios, puis les range ainsi :

    data/raw/2026/meetings.json, sessions.json    le calendrier de la saison
    data/raw/2026/11412_sao-paulo-grand-prix/     une course : un fichier JSON par table
    data/journal.csv                              toutes les requêtes faites

    python3 download_openf1.py                     # les courses de 2026
    python3 download_openf1.py --years 2025 2026   # deux saisons

Rien à installer : le script n'utilise que la bibliothèque standard (Python 3.9+).
On peut le relancer : ce qui est déjà sur le disque n'est pas retéléchargé.

Le module sert aussi de bibliothèque : bronze.py y prend Client, TABLES et describe
pour écrire les mêmes fichiers directement dans S3.

Source : https://openf1.org, projet non officiel, usage non commercial,
30 requêtes par minute en accès gratuit (d'où la pause entre deux requêtes).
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
USER_AGENT = "pit-wall-jedha/1.0 (projet etudiant, usage non commercial)"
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
    ("meetings", "le calendrier : tous les Grands Prix de la saison, annulés compris"),
    ("sessions", "toutes les séances de la saison : essais, qualifications, sprints, courses"),
]


# ---------------------------------------------------------------- small helpers

def say(text=""):
    print(text, flush=True)


def slug(text):
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "sans-nom"


def parse_date(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def fr_int(number):
    return "{:,}".format(number).replace(",", " ")


def fr_count(number, one, many):
    return "{} {}".format(fr_int(number), one if number < 2 else many)


def fr_lines(number):
    return fr_count(number, "ligne", "lignes")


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
            say("      {} : pause de {:.0f} s".format(why, seconds))
            time.sleep(seconds)

    def _log(self, table, params, status, rows, seconds):
        if self.journal_path is None:
            return
        is_new = not self.journal_path.exists()
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.journal_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if is_new:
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
                    raise ValueError("réponse inattendue (ce n'est pas une liste)")
                self._log(table, params, 200, len(data), time.monotonic() - started)
                return data
            except HTTPError as error:
                self._log(table, params, error.code, None, time.monotonic() - started)
                if error.code == 404:  # the API answers "No results found." this way
                    return []
                if error.code == 422:
                    raise TooMuchData("trop de données demandées d'un coup (HTTP 422)")
                if error.code == 429:
                    rate_hits += 1
                    if rate_hits > 6:
                        raise ApiError("limite de requêtes dépassée (HTTP 429)")
                    self._pause(retry_after(error) or RATE_LIMIT_PAUSE,
                                "limite de requêtes atteinte")
                    continue
                if error.code < 500:
                    raise ApiError("refus du serveur (HTTP {})".format(error.code))
                problem = "erreur du serveur (HTTP {})".format(error.code)
            except (OSError, ValueError, EOFError, zlib.error) as error:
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
            say("  {} {} : {}. Le calendrier déjà sur le disque est utilisé.".format(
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
        say("  Tout est déjà sur le disque.")
        return []
    minutes = len(todo) * max(client.min_interval, 0.3) / 60
    say("  {} à faire, environ {:.0f} min (accès gratuit : 30 requêtes par minute).".format(
        fr_count(len(todo), "requête", "requêtes"), max(1, minutes)))
    failures = []
    width = len(str(len(todo)))
    for index, (race, table, key) in enumerate(todo, 1):
        label = "[{}/{}] {} · {}".format(str(index).rjust(width), len(todo), race["name"], table)
        try:
            rows = download_table(client, race, table, key)
        except ApiError as error:
            failures.append((race["name"], table, str(error)))
            say("  {} : ÉCHEC, {}".format(label, error))
            continue
        write_json(race["dir"] / (table + ".json"), rows)
        say("  {} : {}".format(label, fr_lines(len(rows))))
    return failures


# ------------------------------------------------------------------------ main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Télécharge l'historique gratuit d'OpenF1 (courses) en fichiers JSON.")
    parser.add_argument("--years", nargs="+", type=int, default=[2026], metavar="ANNEE",
                        help="saisons à télécharger, 2023 au plus tôt (défaut : 2026)")
    parser.add_argument("--sessions", nargs="+", default=["Race"], metavar="SEANCE",
                        help="types de séance, par exemple Race Sprint (défaut : Race)")
    parser.add_argument("--no-intervals", action="store_true",
                        help="ne pas télécharger les écarts, la table la plus lourde")
    parser.add_argument("--refresh", action="store_true",
                        help="tout retélécharger, même ce qui est déjà sur le disque")
    parser.add_argument("--out", default=None, metavar="DOSSIER",
                        help="dossier de sortie (défaut : data, à côté du script)")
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

    say("OpenF1 · saisons : {} · séances : {}".format(
        ", ".join(str(y) for y in sorted(set(args.years))), ", ".join(args.sessions)))
    say("Dossier : {}".format(out))

    n_races, failures = 0, []
    try:
        for year in sorted(set(args.years)):
            year_dir = out / "raw" / str(year)
            say("")
            try:
                meetings, sessions = load_calendar(client, year, year_dir)
            except ApiError as error:
                say("Impossible de joindre OpenF1 : {}".format(error))
                say("Vérifie ta connexion Internet, puis relance la même commande.")
                return 2
            done, cancelled, upcoming = pick_sessions(sessions, args.sessions, now)
            by_key = {meeting.get("meeting_key"): meeting for meeting in meetings}
            races = [describe(session, by_key, year_dir) for session in done]
            if not sessions:
                say("{} : rien trouvé.".format(year))
            else:
                say("{} · terminées : {} · annulées : {} · à venir : {}".format(
                    year, len(races), cancelled, upcoming))
            if races:
                failures += download_year(client, races, tables, args.refresh)
            n_races += len(races)
    except KeyboardInterrupt:
        say("")
        say("Interrompu. Relance la même commande : le téléchargement reprendra où il en était.")
        return 130

    say("")
    if not n_races:
        say("Aucune séance terminée à traiter.")
        return 1
    say("Terminé : {}, fichiers JSON dans {}".format(
        fr_count(n_races, "séance", "séances"), out / "raw"))
    if failures:
        say("")
        say("{} en échec. Relance la même commande : seul ce qui manque sera redemandé.".format(
            fr_count(len(failures), "requête", "requêtes")))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
