# Silver OpenF1 (cleaning ETL)

```
src/processing/silver.py       # historical and replay Silver views
src/processing/silver_s3.py    # S3 staging and publication
```

Run: `python src/processing/silver.py 2026` (with `PITWALL_DATA_DIR` = the `data` folder, defaults to `data`).
Tests: `pytest tests`.
Outputs under `data/silver/openf1/<year>/`:

- `lap_state.csv` contains historical reconstruction. Use its reviewed stop events to build prediction targets.
- `replay_lap_state.csv` contains one row per directly timed lap, sorted by UTC `date_end`. Join labels separately on `(session_key, driver_number, lap_number)`.
- `pit_rejected.csv` and `quality_report_<year>.csv` contain the stop audit and coverage counts.

New historical exports use seconds for all three gap columns. Older exports
use milliseconds. Regenerate them before combining exports or update any
consumer that divides the historical gaps by 1,000.

The replay view uses the opening tyre set at the first timed lap. It switches
sets only when a completed out-lap has a unique stint start on that lap or
the preceding lap. Historical stint records lack publication times, so these
are replay availability estimates. The replay tyre age includes prior usage.
Traffic fields use the latest position or interval observation at or before
`date_end`, matched by session and driver. Position is carried forward with
its observation time. Intervals expire after 60 seconds. Numeric gaps are in
seconds and raw values retain lap-down markers.

## Airflow and S3

Trigger `openf1_race_ingest` with `year` and `session_key`. After Bronze ingestion,
the DAG stages the season's available Race sessions from S3, builds the two
views, and uploads all four CSVs. The task writes the CSVs under
`silver/openf1/<year>/runs/<snapshot>/`, then replaces
`silver/openf1/<year>/latest.json`. Consumers read `latest.json` once and use the
object keys in its `files` mapping. If processing or an upload fails, readers
can continue using the previously published snapshot.

The Airflow AWS identity needs `s3:ListBucket` for the Bronze prefix,
`s3:GetObject` on Bronze objects, and `s3:PutObject` on the Silver prefix.
