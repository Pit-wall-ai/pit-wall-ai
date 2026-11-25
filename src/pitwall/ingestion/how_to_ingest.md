## What
- `pitwall` package (uv): `download_openf1.py` (OpenF1 client) and `bronze.py`
  (`ingest_race`: one race, API → S3 bronze, 12 tables + season calendars)
- Airflow in Docker (`docker-compose.yml`, `airflow standalone`) and DAG
  `openf1_race_ingest` (parameters `year` and `session_key`). Silver runs after
  Bronze ingestion and publishes a season snapshot to S3.

## Tested
- Las Vegas 2026 (session_key 11420): 12 files in
  `s3://pitwall-ai-data/bronze/openf1/2026/11420_las-vegas-grand-prix/`

## How to try it
1. `install boto3[crt]` (uv add "boto3[crt]") or `brew install awscli`
2. `aws login --profile pitwall`
3. `docker compose up`, then http://localhost:8080 (user `admin`; password:
   `docker compose logs airflow | grep "Password for user"`)
4. Trigger `openf1_race_ingest` with a season and session key (e.g. 2026 and
   11412 for São Paulo). After successful publication, read
   `silver/openf1/2026/latest.json` for the Silver CSV keys.

The DAG is manually triggered. The Silver task validates the staged Bronze
inputs before publishing. See [Silver outputs](../../../docs/README_silver.md).
