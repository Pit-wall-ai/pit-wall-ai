"""Build annual Silver outputs from the Race sessions stored in S3 Bronze."""

import json
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from processing.silver import main as build_silver


REQUIRED_TABLES = {"laps.json", "stints.json", "pit.json"}
OPTIONAL_TABLES = {"race_control.json", "weather.json", "team_radio.json", "position.json", "intervals.json"}


def stage_bronze(s3, bucket, year, root, required_session=None):
    prefix = f"bronze/openf1/{year}/"
    with s3.get_object(Bucket=bucket, Key=f"{prefix}sessions.json")["Body"] as body:
        sessions = json.load(body)
    race_keys = {
        str(row["session_key"]) for row in sessions
        if str(row.get("session_name", "")).strip().lower() == "race" and not row.get("is_cancelled")
    }
    files_by_race = defaultdict(set)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            relative = item["Key"].removeprefix(prefix)
            folder, _, filename = relative.partition("/")
            session = folder.split("_", 1)[0]
            if session in race_keys and filename and "/" not in filename:
                files_by_race[folder].add(filename)

    staged_keys = set()
    for folder, files in sorted(files_by_race.items()):
        session = folder.split("_", 1)[0]
        if session in staged_keys:
            raise ValueError(f"More than one Bronze folder for Race session {session}")
        missing = REQUIRED_TABLES - files
        if missing:
            raise ValueError(f"Incomplete S3 Bronze folder {folder}: missing {', '.join(sorted(missing))}")
        staged_keys.add(session)
        destination = root / prefix / folder
        destination.mkdir(parents=True, exist_ok=True)
        for filename in sorted(files & (REQUIRED_TABLES | OPTIONAL_TABLES)):
            s3.download_file(bucket, f"{prefix}{folder}/{filename}", str(destination / filename))

    if not staged_keys:
        raise ValueError(f"No Race sessions found under s3://{bucket}/{prefix}")
    if required_session is not None and str(required_session) not in staged_keys:
        raise ValueError(f"Race session {required_session} is missing from s3://{bucket}/{prefix}")
    return len(staged_keys)


def publish_season(s3, bucket, year, *, required_session=None):
    """Refresh one season from S3 and upload only after all staged races process."""
    year = str(year)
    if len(year) != 4 or not year.isascii() or not year.isdigit():
        raise ValueError("Expected a four-digit season")
    with TemporaryDirectory(prefix="pitwall-silver-") as directory:
        root = Path(directory)
        races = stage_bronze(s3, bucket, year, root, required_session)
        outputs = build_silver(year, root=root, strict=True)
        digest = sha256()
        for path in outputs:
            with path.open("rb") as source:
                digest.update(file_digest(source, "sha256").digest())
        prefix = f"silver/openf1/{year}/"
        files = {}
        for path in outputs:
            key = f"{prefix}runs/{digest.hexdigest()}/{path.name}"
            s3.upload_file(str(path), bucket, key, ExtraArgs={"ContentType": "text/csv"})
            files[path.name] = key
        # Switch readers to this snapshot only after every object is in S3.
        manifest = f"{prefix}latest.json"
        s3.put_object(
            Bucket=bucket, Key=manifest, ContentType="application/json",
            Body=json.dumps({"season": int(year), "files": files}).encode(),
        )
        locations = [f"s3://{bucket}/{key}" for key in files.values()]
        locations.append(f"s3://{bucket}/{manifest}")
    print(f"Published Silver for {races} staged Race sessions: {locations}")
    return locations
