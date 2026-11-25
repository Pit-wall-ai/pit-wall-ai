# Silver OpenF1 (ETL de nettoyage)

```
src/processing/silver.py    # le code (une fonction par étape)
tests/test_silver.py        # 5 tests pytest
```

Lancer : `python src/processing/silver.py 2026` (avec `PITWALL_DATA_DIR` = dossier `data`, par défaut `data`).
Tests : `pytest tests`.
Sorties : `data/silver/openf1/<annee>/lap_state.csv`, `pit_rejected.csv`, `quality_report_<annee>.csv`.
