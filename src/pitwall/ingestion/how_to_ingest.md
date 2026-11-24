## What
- `pitwall` package (uv): `download_openf1.py` (OpenF1 client) and `bronze.py`
  (`ingest_race`: one race, API → S3 bronze, 12 tables + season calendars)
- Airflow 3.3.2 in Docker (`docker-compose.yml`, `airflow standalone`) and DAG
  `openf1_race_ingest` (one task, parameter `session_key`)

## Tested
- Las Vegas 2026 (session_key 11420): 12 files in
  `s3://pitwall-ai-data/bronze/openf1/2026/11420_las-vegas-grand-prix/`

## How to try it
1. `install boto3[crt]` (uv add "boto3[crt]")
2. `aws login --profile pitwall`
3. `docker compose up`, then http://localhost:8080 (user `admin`; password:
   `docker compose logs airflow | grep "Password for user"`)
4. Trigger `openf1_race_ingest` with a session_key (e.g. 11412 = São Paulo).
   It rewrites that race's files in the bucket; versioning keeps the old ones.
   AWS_PROFILE=pitwall uv run python -c "from pitwall.ingestion.bronze import ingest_race; print(ingest_race(11412, 'pitwall-ai-data'))"

## Not in this PR
- DAG v2: wait for the race results, then check the files in S3