import numpy as np
import pandas as pd

from src.pitwall.models.xgboost_model import COLUMNS, FEATURES, CATEGORIES, EXCLUDED, prepare


def _minimal_gold(compounds, statuses):
    n = len(compounds)
    data = {c: np.zeros(n) for c in FEATURES}
    data["compound"] = compounds
    data["track_status"] = statuses
    data["is_pit_out_lap"] = np.zeros(n, dtype=bool)
    data["rainfall"] = np.zeros(n, dtype=bool)
    data["team_radio"] = np.zeros(n, dtype=bool)
    data["started_raining"] = np.zeros(n, dtype=bool)
    data["stopped_raining"] = np.zeros(n, dtype=bool)
    return pd.DataFrame(data)


def test_fixed_and_excluded_columns():
    assert len(COLUMNS) == 29
    assert not set(EXCLUDED) & set(COLUMNS)
    for c, values in CATEGORIES.items():
        assert all(f"{c}_{v}" in COLUMNS for v in values)


def test_prepare_always_gives_the_same_columns():
    # a race without wet tyres or flags: the columns must exist anyway
    d = prepare(_minimal_gold(["SOFT", "HARD"], ["GREEN", "GREEN"]))
    assert all(c in d.columns for c in COLUMNS)
    assert d["compound_WET"].sum() == 0 and d["compound_SOFT"].sum() == 1
    assert all(d[c].dtype != bool for c in COLUMNS)
