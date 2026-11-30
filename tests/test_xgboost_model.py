import numpy as np
import pandas as pd

from src.pitwall.models.xgboost_model import COLONNES, FEATURES, VALEURS, A_RETIRER, preparer


def _gold_minimal(compounds, statuses):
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


def test_colonnes_fixes_et_retirees():
    assert len(COLONNES) == 29
    assert not set(A_RETIRER) & set(COLONNES)
    for c, valeurs in VALEURS.items():
        assert all(f"{c}_{v}" in COLONNES for v in valeurs)


def test_preparer_donne_toujours_les_memes_colonnes():
    # une course sans pneus pluie ni drapeaux : les colonnes doivent exister quand même
    d = preparer(_gold_minimal(["SOFT", "HARD"], ["GREEN", "GREEN"]))
    assert all(c in d.columns for c in COLONNES)
    assert d["compound_WET"].sum() == 0 and d["compound_SOFT"].sum() == 1
    assert all(d[c].dtype != bool for c in COLONNES)
