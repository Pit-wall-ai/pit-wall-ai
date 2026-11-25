""" The pipeline to transport the raw data from the OpenF1 API to the Bronze layer in the S3 bucket.

    V1: We have reused the Client we had already created to download the previous data in the disk.
    In this case, the Client extrats the data of the new available race and store it in the bucket.
    It is triggered running the file and calling the function with the session Key and the name of 
    the bucket.
    There is also a checker which check all the tables are in the bucket and they are not empty."""


import json
import boto3
from pathlib import Path


from pitwall.ingestion.download_openf1 import (
    BASE_URL, MIN_INTERVAL, TABLES, Client, TooMuchData, describe)

# --- helper ---#

def put_json(s3, bucket, s3_key, rows):
    #send a list to S3 as a compact json
    body = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    s3.put_object(Bucket=bucket, Key=s3_key, Body=body, ContentType="application/json")

def get_json(s3, bucket, s3_key):
    """Read one JSON file back from S3 (the mirror of put_json)."""
    body = s3.get_object(Bucket=bucket, Key=s3_key)["Body"].read()
    return json.loads(body)


# --- ingestor --- #


def ingest_race(session_key, bucket, *, expected_year=None):
    api = Client(BASE_URL, MIN_INTERVAL)
    s3 = boto3.client("s3")

    found = api.get("sessions", {"session_key" : session_key})
    if not found:
        raise ValueError(f"Unknown session {session_key}")
    session = found[0]
    year = session["year"]
    if expected_year is not None and (
        str(year) != str(expected_year) or str(session.get("session_name", "")).lower() != "race"
    ):
        raise ValueError(f"Session {session_key} is not a Race in {expected_year}")

    sessions = api.get("sessions", {"year": year})
    meetings = api.get("meetings", {"year": year})
    put_json(s3, bucket, f"bronze/openf1/{year}/sessions.json",sessions)
    put_json(s3, bucket, f"bronze/openf1/{year}/meetings.json",meetings)

    meetings_by_key = {m["meeting_key"]: m for m in meetings}
    race = describe(session, meetings_by_key, Path("."))
    
    folder = race["dir"].name            # "11420_las-vegas-grand-prix"
    ids = {"session_key": session_key, "meeting_key": race["meeting_key"]}

    counts = {}
    drivers = []
    for table, key in TABLES:
        params = {key : ids[key]}
        try:
            rows = api.get(table, params)
        except TooMuchData:
            numbers = sorted({d["driver_number"] for d in drivers if d.get("driver_number") is not None})
            if not numbers:
                raise
            rows = []
            for number in numbers:
                rows.extend(api.get(table, dict(params, driver_number = number)))
        if table == "drivers":
            drivers = rows
        s3_key = f"bronze/openf1/{year}/{folder}/{table}.json"
        put_json(s3, bucket, s3_key, rows)
        counts[table] = len(rows)
    return counts

            
def check_race(bucket, prefix):
    """Read one race back from S3 and raise ValueError listing every problem."""
    s3 = boto3.client("s3")

    # all 12 files are there; if one is missing, stop here
    rows = {}
    missing = []
    for table, _key in TABLES:
        try:
            rows[table] = get_json(s3, bucket, f"{prefix}{table}.json")
        except s3.exceptions.NoSuchKey:
            missing.append(f"{table}.json")
    if missing:
        raise ValueError(f"{prefix}: missing files: {', '.join(missing)}")

    problems = []

    # every table has rows, except team_radio
    for table, table_rows in rows.items():
        if table != "team_radio" and not table_rows:
            problems.append(f"{table} is empty")

    # add more checks, each appending to problems

    if problems:
        raise ValueError(f"{prefix}: bronze check failed: " + "; ".join(problems))
