## What
- `pitwall` package (uv): `download_openf1.py` (OpenF1 client) and `bronze.py`
  (`ingest_race`: one race, API → S3 bronze, 12 tables + season calendars)
- Airflow in Docker (`docker-compose.yml`, `airflow standalone`) and DAG
  `openf1_race_ingest` (parameters `year`, `session_key` and `reuse_bronze`).
  Silver and Gold publish season snapshots to S3 after Bronze ingestion.

## Tested
- Las Vegas 2026 (session_key 11420): 12 files in
  `s3://pitwall-ai-data/bronze/openf1/2026/11420_las-vegas-grand-prix/`

## How to try it
1. `install boto3[crt]` (uv add "boto3[crt]") or `brew install awscli`
2. `aws login --profile pitwall`
3. `docker compose -f docker-compose.airflow.dev.yml up`, then <http://localhost:8080> (user `admin`; password:
   `docker compose -f docker-compose.airflow.dev.yml logs airflow | grep "Password for user"`)
4. Trigger `openf1_race_ingest` with a season and session key (e.g. 2026 and
   11412 for São Paulo). After successful publication, read
   `silver/openf1/2026/latest.json` for the Silver CSV keys.

The DAG is manually triggered. The Silver task validates the staged Bronze
inputs before publishing. See [Silver outputs](README_silver.md).

## OpenF1 HTTP 401

During a live session, OpenF1 may restrict anonymous requests to historical
data as well. For a new race, trigger the DAG again after the live window.
To rebuild Silver and Gold for a race already in S3 Bronze, trigger the DAG
with `{"year": 2026, "session_key": 11420, "reuse_bronze": true}`. The Silver
task still checks that the requested race exists in the staged Bronze inputs.
