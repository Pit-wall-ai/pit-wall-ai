import json

import numpy as np
import pandas as pd
import pytest

from pitwall.models.logistic import (
    DRY_COMPOUNDS, feature_frame, fit_logistic, logistic_baseline, predict_logistic,
)
from pitwall.models.run_logistic import run_logistic
from pitwall.models.store import load_model, predict
from test_baseline import gold_season
from pitwall.processing.features import INFERENCE_SESSIONS



def dry_race(n_laps=20, pit_lap=10, session=1):
    rows = []
    for lap in range(1, n_laps + 1):
        first = lap <= pit_lap
        age = lap if first else lap - pit_lap
        rows.append({
            "session_key": session, "driver_number": 44, "lap_number": lap,
            "compound": "MEDIUM" if first else "HARD",
            "total_tyre_age": age, "lap_number_stint": age, "laps_remaining": n_laps - lap,
            "stint_number": 1 if first else 2, "track_status": "GREEN",
            "stop_k1": pd.NA if lap == n_laps else int(lap + 1 == pit_lap),
            "stop_k2": pd.NA if lap >= n_laps - 1 else int(pit_lap in (lap + 1, lap + 2)),
        })
    return pd.DataFrame(rows).astype({"stop_k1": "Int64", "stop_k2": "Int64"})


def test_feature_frame_masks_wet_compounds_and_flags_neutralisation():
    df = pd.DataFrame({
        "compound": ["SOFT", "INTERMEDIATE", None],
        "total_tyre_age": [5, 5, 5], "lap_number_stint": [5, 5, 5],
        "laps_remaining": [20, 20, 20], "stint_number": [1, 1, 1],
        "track_status": ["GREEN", "SC", "VSC"],
    })
    out = feature_frame(df)
    assert out["compound"].tolist()[0] == "SOFT"
    assert pd.isna(out["compound"].tolist()[1]) and pd.isna(out["compound"].tolist()[2])
    assert out["is_neutralised"].tolist() == [0.0, 1.0, 1.0]


def test_logistic_learns_higher_risk_on_older_tyres():
    # Many short-stint negatives and a few old-tyre positives.
    rows = []
    for i in range(40):
        rows.append(dry_race(pit_lap=8, session=i).assign(driver_number=1))
    for i in range(40, 80):
        rows.append(dry_race(pit_lap=16, session=i).assign(driver_number=1))
    train = pd.concat(rows, ignore_index=True)
    model = fit_logistic(train)
    young = predict_logistic(model, pd.DataFrame({
        "compound": ["MEDIUM"], "total_tyre_age": [3], "lap_number_stint": [3],
        "laps_remaining": [40], "stint_number": [1], "track_status": ["GREEN"],
    }))[0]
    old = predict_logistic(model, pd.DataFrame({
        "compound": ["MEDIUM"], "total_tyre_age": [18], "lap_number_stint": [18],
        "laps_remaining": [5], "stint_number": [1], "track_status": ["GREEN"],
    }))[0]
    assert 0 <= young < old <= 1


def test_predictions_have_no_nan_on_wet_or_missing_inputs():
    train = pd.concat([dry_race(session=i) for i in range(5)], ignore_index=True)
    test = pd.DataFrame({
        "compound": ["WET", None, "SOFT"],
        "total_tyre_age": [None, 10, None], "lap_number_stint": [None, 10, 4],
        "laps_remaining": [None, 20, 30], "stint_number": [None, 1, 1],
        "track_status": ["GREEN", "SC", "GREEN"],
    })
    probs = logistic_baseline(train, test)
    assert len(probs) == 3 and not np.isnan(probs).any()


def test_predictions_do_not_look_at_test_labels():
    gold = gold_season()
    train, test = gold[gold["session_key"] < 1005], gold[gold["session_key"] == 1005].copy()
    shuffled = test.assign(stop_k1=test["stop_k1"].sample(frac=1, random_state=0).to_numpy(),
                           stop_k2=test["stop_k2"].sample(frac=1, random_state=1).to_numpy())
    np.testing.assert_array_equal(logistic_baseline(train, test), logistic_baseline(train, shuffled))


def test_run_records_predictions_and_beats_chance_on_synthetic_data(tmp_path):
    gold = gold_season(n_races=8)
    run_dir = run_logistic(gold, 2026, out_root=tmp_path, min_train_races=5)

    predictions = pd.read_csv(run_dir / "predictions.csv")
    summary = json.loads((run_dir / "summary.json").read_text())
    coeffs = pd.DataFrame(summary["frozen_model"]["coefficients"])

    assert set(summary["params"]["features"]) == set(["total_tyre_age", "laps_remaining",
                                                       "stint_number", "is_neutralised", "compound"])
    assert set(summary["params"]["dry_compounds"]) == set(DRY_COMPOUNDS)
    assert 11420 not in set(predictions["session_key"])
    assert summary["pooled"]["pr_auc"] > summary["pooled"]["positive_rate"]
    assert summary["artifact"] == "model.joblib"
    assert not (run_dir / "coefficients.csv").exists()
    assert coeffs["feature"].str.contains("total_tyre_age").any()
    training = gold[~gold["session_key"].isin(INFERENCE_SESSIONS)]
    sample = training.head(3)
    np.testing.assert_allclose(
        predict(load_model(run_dir), sample), predict_logistic(fit_logistic(training), sample),
    )
