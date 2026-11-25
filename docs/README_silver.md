# Silver OpenF1 (cleaning ETL)

```
src/processing/silver.py    # the code (one function per step)
tests/test_silver.py        # 5 pytest tests
```

Run: `python src/processing/silver.py 2026` (with `PITWALL_DATA_DIR` = the `data` folder, defaults to `data`).
Tests: `pytest tests`.
Outputs: `data/silver/openf1/<year>/lap_state.csv`, `pit_rejected.csv`, `quality_report_<year>.csv`.
