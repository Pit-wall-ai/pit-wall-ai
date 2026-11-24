"""Pit Wall: copy one F1 race from OpenF1 to the bronze layer in S3.

V1: a single task. Triggered by hand with the race's session_key
(11420 = Las Vegas 2026, 11428 = Qatar 2026). Next versions add
wait_for_race (sensor) before it and check_bronze after it.
"""

import os
from datetime import datetime, timedelta, timezone

from airflow.sdk import Param, dag, task


@dag(
    schedule=None,  # no timetable: the DAG runs only when you trigger it
    start_date=datetime(2026, 11, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,  # one race at a time: the free API allows 30 requests a minute
    is_paused_upon_creation=False,  # ready to trigger as soon as Airflow has read the file
    params={
        "session_key": Param(
            11420, type="integer", description="OpenF1 race session (11420 = Las Vegas 2026)"
        ),
    },
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["pitwall", "bronze"],
    doc_md=__doc__,
)
def openf1_race_ingest():
    @task
    def ingest_to_bronze(**context):
        """API to S3: the season's calendars and the race's 12 tables."""
        from pitwall.ingestion.bronze import ingest_race

        session_key = context["params"]["session_key"]
        bucket = os.environ["PITWALL_S3_BUCKET"]
        counts = ingest_race(session_key, bucket)
        print(f"Race {session_key} written to s3://{bucket}: {counts}")
        return counts

    ingest_to_bronze()


openf1_race_ingest()
