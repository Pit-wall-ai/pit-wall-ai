import numpy as np
import pandas as pd
import pytest

from pitwall.models import eval_xgboost
from pitwall.models.xgboost_model import (
    COLUMNS, FEATURES, CATEGORIES, EXCLUDED, prepare, select_training_rows,
)
from test_baseline import gold_season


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


def test_training_rows_follow_the_shared_filter():
    # stop_k1 on lap 2 marks the stop on lap 3. Lap 3 is also under a red flag.
    df = pd.DataFrame({
        "session_key": [1, 1, 1],
        "driver_number": [44, 44, 44],
        "lap_number": [1, 2, 3],
        "stop_k1": [0, 1, 0],
        "stop_k2": [1, 0, 0],
        "track_status": ["GREEN", "GREEN", "RED"],
    })
    kept = select_training_rows(df)
    assert kept["lap_number"].tolist() == [1, 2]


def test_prepare_converts_nullable_booleans():
    frame = _minimal_gold(["SOFT"], ["GREEN"])
    frame["is_pit_out_lap"] = pd.Series([pd.NA], dtype="boolean")
    frame["rainfall"] = pd.Series([True], dtype="boolean")
    out = prepare(frame)
    assert out["is_pit_out_lap"].iloc[0] == 0
    assert out["rainfall"].iloc[0] == 1
    assert str(out["is_pit_out_lap"].dtype) != "boolean"


def test_prepare_always_gives_the_same_columns():
    # a race without wet tyres or flags: the columns must exist anyway
    d = prepare(_minimal_gold(["SOFT", "HARD"], ["GREEN", "GREEN"]))
    assert all(c in d.columns for c in COLUMNS)
    assert d["compound_WET"].sum() == 0 and d["compound_SOFT"].sum() == 1
    assert all(d[c].dtype != bool for c in COLUMNS)


@pytest.fixture
def evaluation_csv(tmp_path):
    gold = gold_season(n_races=6)
    gold["split"] = np.where(gold["session_key"].eq(11420), "inference", "train")
    path = tmp_path / "features_matrix.csv"
    gold.to_csv(path, index=False)
    return path


def test_evaluation_requires_a_test_race(evaluation_csv):
    with pytest.raises(eval_xgboost.EvaluationInputError, match="selected 5 eligible races"):
        eval_xgboost.main(evaluation_csv, nb_courses=5)


def test_evaluation_reports_a_single_test_race(evaluation_csv, monkeypatch, capsys):
    monkeypatch.setattr(eval_xgboost, "predict_xgboost", lambda train, test: np.full(len(test), 0.2))
    report, comparison = eval_xgboost.main(evaluation_csv, nb_courses=6)

    assert report["session_key"].unique().tolist() == [1005]
    assert comparison.index.tolist() == [6]
    output = capsys.readouterr().out
    assert "Races up to 10" in output
    assert "Races 11 onward" not in output
    assert "standard error N/A" in output


def test_evaluation_trains_with_missing_booleans_in_csv(evaluation_csv):
    gold = pd.read_csv(evaluation_csv)
    gold = gold.assign(**{column: 0 for column in FEATURES if column not in gold})
    gold["rainfall"] = np.resize(np.array([True, None, False], dtype=object), len(gold))
    gold.to_csv(evaluation_csv, index=False)

    from_csv = pd.read_csv(evaluation_csv)
    assert pd.api.types.is_object_dtype(from_csv["rainfall"])
    assert prepare(from_csv)["rainfall"].head(3).tolist() == [1, 0, 0]

    report, comparison = eval_xgboost.main(evaluation_csv, nb_courses=6)
    assert comparison.index.tolist() == [6]
    assert np.isfinite(report.loc[report["model"].eq("xgboost"), "brier_score"]).all()


def test_prepare_rejects_invalid_boolean_values():
    frame = _minimal_gold(["SOFT"], ["GREEN"])
    frame["rainfall"] = "unknown"
    with pytest.raises(ValueError, match="Invalid boolean value in rainfall"):
        prepare(frame)
