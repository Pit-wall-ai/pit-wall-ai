# Silver OpenF1 (cleaning ETL)

```
src/pitwall/processing/silver.py       # shared lap state and stop audit
src/pitwall/processing/silver_s3.py    # S3 staging and publication
```

Run `uv run --locked python -m pitwall.processing.silver 2026`. `PITWALL_DATA_DIR` defaults to `data`.
Tests: `pytest tests`.
Outputs under `data/silver/openf1/<year>/`:

- `lap_state.csv` is the shared input for batch and replay. Its historical `is_pit_lap` annotations are used to build prediction targets.
- `pit_rejected.csv` and `quality_report_<year>.csv` contain the stop audit and coverage counts.

Each load also writes `loads/<load_id>/load_report.json` and
`loads/<load_id>/rejected/rows.csv`. The report counts accepted and rejected
rows by Bronze table, records missing fields in accepted rows, and lists
leading and internal lap-number gaps for each driver. It cannot infer missing
laps after the last observed lap. The rejection file preserves each rejected or
duplicate row with its race folder, Bronze table, one-based row number, and reason.
Invalid optional values are set to null on retained rows. The report records
these corrections by source row and field. Required identifiers and observation
timestamps still have to pass validation. A lap needs either valid direct
timing or the start of its next consecutive lap for historical reconstruction.
Stints with a missing or invalid ending lap can supply replay tyre observations.
Historical stint filtering still requires a valid ending lap.
Silver continues with valid rows and skips a race with zero usable laps.

Silver validates the exported CSV against the Pandera contract before
replacing the local lap state or publishing it to S3. Batch and replay
consumers can use `processing.schema_lap_state.read_lap_state_csv` to load the
same types. The parser preserves `False` and empty boolean cells.

Batch and replay use rows with both `date_start` and `lap_duration_sec` as
prediction inputs. Replay orders those rows by the UTC lap end computed from
the two fields. Gold builds targets from the full lap table before applying
that filter. Keep `is_pit_lap`, `pit_stops_so_far`, and `total_laps` out of
model inputs since they use historical evidence.

Tyre state uses the opening set and switches on a directly timed out-lap
with a unique matching stint start. Historical stint records lack publication
times, so this is an availability estimate. Tyre age includes known prior
usage. Position and the two gaps come from same-lap crossings, in seconds
for the gaps.

## Airflow and S3

Trigger `openf1_race_ingest` with `year` and `session_key`. After Bronze ingestion,
the DAG stages the season's available Race sessions from S3 and uploads the
shared lap state, rejected stops, and annual quality report. It writes them under
`silver/openf1/<year>/runs/<snapshot>/`, then replaces
`silver/openf1/<year>/latest.json`. Consumers read `latest.json` once and use the
object keys in its `files` mapping. If processing or an upload fails, readers
can continue using the previously published snapshot.

The manifest also lists the per-load report and row-rejection file under
`silver/openf1/<year>/loads/<load_id>/`. Failed loads attempt to publish their
reports there without switching `latest.json`. Missing or unreadable required
Bronze files are load failures. Missing optional feeds are recorded in the report.

The Airflow AWS identity needs `s3:ListBucket` for the Bronze prefix,
`s3:GetObject` on Bronze objects, and `s3:PutObject` on the Silver prefix.
