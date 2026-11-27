"""Ingest a Race into S3 Bronze, then refresh the season's Silver and Gold files."""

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
        "year": Param(2026, type="integer", minimum=2023, maximum=9999, description="Race season"),
        "reuse_bronze": Param(
            False, type="boolean", description="Rebuild Silver and Gold from existing S3 Bronze data",
        ),
    },
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["pitwall", "bronze", "silver", "gold"],
    doc_md=__doc__,
)
def openf1_race_ingest():
    @task
    def ingest_to_bronze(**context):
        """Fetch the season calendars and 12 race tables unless Bronze is reused."""
        session_key = context["params"]["session_key"]
        year = context["params"]["year"]
        if context["params"].get("reuse_bronze", False):
            print(f"Using existing S3 Bronze data for {year}, including Race {session_key}")
            return

        from pitwall.ingestion.bronze import ingest_race

        bucket = os.environ["PITWALL_S3_BUCKET"]
        counts = ingest_race(session_key, bucket, expected_year=year)
        print(f"Race {session_key} written to s3://{bucket}: {counts}")
        return counts

    @task
    def publish_silver(**context):
        """Build the annual Silver lap state from S3 and publish the CSVs."""
        import boto3

        from pitwall.processing.silver_s3 import publish_season

        bucket = os.environ["PITWALL_S3_BUCKET"]
        locations = publish_season(
            boto3.client("s3"), bucket, context["params"]["year"],
            required_session=context["params"]["session_key"],
        )
        return next(uri.removeprefix(f"s3://{bucket}/") for uri in locations if uri.endswith("/lap_state.csv"))

    @task
    def publish_gold(silver_key, **context):
        """Publish Gold from the exact Silver snapshot produced by this run."""
        import boto3

        from pitwall.processing.gold_s3 import publish_season

        return publish_season(
            boto3.client("s3"), os.environ["PITWALL_S3_BUCKET"], context["params"]["year"],
            silver_key=silver_key,
        )

    silver_key = publish_silver()
    ingest_to_bronze() >> silver_key
    publish_gold(silver_key)


openf1_race_ingest()
