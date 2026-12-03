import json

import numpy as np
import pandas as pd
import pytest

from pitwall.models.backtest import run_backtest
from pitwall.models.baseline import (
    fit_tyre_hazard, predict_tyre_hazard, training_rows, tyre_baseline,
)
from pitwall.models.run_baseline import run_baseline
from pitwall.models.store import load_model, predict
from pitwall.processing.features import INFERENCE_SESSIONS


def cells(*groups):
    """Independent rows (one driver per row): (compound, age, n rows, n positives)."""
    rows = []
    for compound, age, n, positives in groups:
        for i in range(n):
            rows.append({
                "session_key": 1, "driver_number": len(rows) % 99 + 1, "lap_number": len(rows) // 99 + 1,
                "compound": compound, "total_tyre_age": age, "lap_number_stint": age,
                "track_status": "GREEN", "stop_k1": 0, "stop_k2": int(i < positives),
            })
    return pd.DataFrame(rows)


def gold_season(n_races=8, holdout=[11396]):
    """Gold-like rows: 6 drivers, 20 laps, one stop from MEDIUM to HARD at a driver-specific lap."""
    rows = []
    sessions = [1000 + i for i in range(n_races)] + holdout
    for race, session in enumerate(sessions):
        for driver in range(1, 7):
            pit_lap = 7 + (driver + race) % 6
            for lap in range(1, 21):
                first_stint = lap <= pit_lap
                age = lap if first_stint else lap - pit_lap
                rows.append({
                    "season": 2026, "session_key": session, "race_date": f"2026-{race + 3:02d}-01",
                    "driver_number": driver, "lap_number": lap,
                    "compound": "MEDIUM" if first_stint else "HARD",
                    "total_tyre_age": age, "lap_number_stint": age, "laps_remaining": 20 - lap,
                    "stint_number": 1 if first_stint else 2,
                    "track_status": "SC" if lap == 15 else "GREEN",
                    "stop_k1": pd.NA if lap == 20 else int(lap + 1 == pit_lap),
                    "stop_k2": pd.NA if lap >= 19 else int(pit_lap in (lap + 1, lap + 2)),
                })
    return pd.DataFrame(rows).astype({"stop_k1": "Int64", "stop_k2": "Int64"})


def rate(model, compound, age):
    return predict_tyre_hazard(model, pd.DataFrame({
        "compound": [compound], "total_tyre_age": [age], "lap_number_stint": [age]}))[0]


def test_cell_rate_is_the_observed_share_without_smoothing():
    model = fit_tyre_hazard(cells(("MEDIUM", 5, 4, 1)), prior_strength=0, monotonic=False)
    assert rate(model, "MEDIUM", 5) == pytest.approx(0.25)


def test_sparse_cell_is_pulled_towards_the_compound_rate():
    model = fit_tyre_hazard(cells(("MEDIUM", 3, 100, 10), ("MEDIUM", 30, 1, 1)), monotonic=False)
    compound_rate = model.compound_rates["MEDIUM"]
    assert compound_rate < rate(model, "MEDIUM", 30) < 0.2      # 1 positive out of 1 is not 100%
    assert rate(model, "MEDIUM", 3) == pytest.approx(0.1, abs=0.01)


def test_rate_never_decreases_with_tyre_age():
    model = fit_tyre_hazard(cells(("SOFT", 5, 50, 20), ("SOFT", 10, 50, 5), ("SOFT", 15, 50, 25)))
    curve = model.table.loc[model.table["compound"] == "SOFT", "p"].to_numpy()
    assert (np.diff(curve) >= -1e-12).all()


def test_fallbacks_for_unseen_compound_missing_age_and_old_tyres():
    model = fit_tyre_hazard(cells(("MEDIUM", 5, 40, 4), ("HARD", 40, 30, 9)))
    probs = predict_tyre_hazard(model, pd.DataFrame({
        "compound": ["WET", "MEDIUM", None, "HARD", "HARD"],
        "total_tyre_age": [5, None, 5, 55, 40], "lap_number_stint": [5, None, 5, 55, 40]}))
    assert not np.isnan(probs).any()
    assert probs[0] == pytest.approx(model.global_rate)
    assert probs[1] == pytest.approx(model.compound_rates["MEDIUM"])
    assert probs[2] == pytest.approx(model.global_rate)
    assert probs[3] == probs[4]                                  # ages above the cap share its cell


def test_stint_laps_are_used_when_total_age_is_unknown():
    model = fit_tyre_hazard(cells(("MEDIUM", 5, 20, 2), ("MEDIUM", 25, 20, 18)))
    probs = predict_tyre_hazard(model, pd.DataFrame({
        "compound": ["MEDIUM"], "total_tyre_age": [None], "lap_number_stint": [25]}))
    assert probs[0] == pytest.approx(rate(model, "MEDIUM", 25))


def test_training_rows_drop_unknown_labels_red_flags_and_stop_laps():
    df = pd.DataFrame({
        "session_key": 1, "driver_number": 44, "lap_number": [1, 2, 3, 4, 5],
        "track_status": ["GREEN", "GREEN", "GREEN", "RED", "GREEN"],
        "stop_k1": pd.array([0, 1, 0, 0, pd.NA], dtype="Int64"),     # stop at the end of lap 3
        "stop_k2": pd.array([1, 1, 0, 0, pd.NA], dtype="Int64"),
    })
    assert training_rows(df)["lap_number"].tolist() == [1, 2]


def test_predictions_do_not_look_at_test_labels():
    gold = gold_season()
    train, test = gold[gold["session_key"] < 1005], gold[gold["session_key"] == 1005]
    shuffled = test.assign(stop_k1=test["stop_k1"].sample(frac=1, random_state=0).to_numpy(),
                           stop_k2=test["stop_k2"].sample(frac=1, random_state=1).to_numpy())
    np.testing.assert_array_equal(tyre_baseline(train, test), tyre_baseline(train, shuffled))


def test_run_records_predictions_metrics_and_frozen_table(tmp_path):
    gold = gold_season(n_races=8)
    run_dir = run_baseline(gold, 2026, out_root=tmp_path, min_train_races=5)

    predictions = pd.read_csv(run_dir / "predictions.csv")
    metrics = pd.read_csv(run_dir / "metrics_per_race.csv")
    summary = json.loads((run_dir / "summary.json").read_text())
    table = load_model(run_dir).table

    assert 11396 not in set(predictions["session_key"]) | set(metrics["session_key"])
    assert 11396 not in summary["frozen_model"]["trained_on_sessions"]
    assert metrics["session_key"].tolist() == [1005, 1006, 1007]
    assert {"session_key", "driver_number", "lap_number", "probability", "compound",
            "lap_number_stint", "total_laps"} <= set(predictions.columns)
    assert predictions["probability"].between(0, 1).all()

    scored = predictions[predictions["scored"]]
    assert not (scored["track_status"] == "SC").any() and scored["stop_k2"].notna().all()
    pooled = summary["pooled"]
    assert pooled["rows"] == len(scored)
    assert pooled["positive_rate"] == pytest.approx(scored["stop_k2"].mean())
    assert pooled["pr_auc_lift"] == pytest.approx(pooled["pr_auc"] / pooled["positive_rate"])
    assert pooled["pr_auc"] > pooled["positive_rate"]          # tyre age carries signal here
    assert summary["params"]["holdout_sessions"] == INFERENCE_SESSIONS
    assert summary["artifact"] == "model.joblib"
    assert not (run_dir / "model_table.csv").exists()
    assert set(table["compound"]) == {"HARD", "MEDIUM"}
    training = gold[(gold["season"] <= 2026) & ~gold["session_key"].isin([11396])]
    sample = training.head(3)
    np.testing.assert_allclose(
        predict(load_model(run_dir), sample), predict_tyre_hazard(fit_tyre_hazard(training), sample),
    )


def test_exported_scores_match_backtest_with_the_same_races_and_threshold(tmp_path):
    gold = gold_season()
    threshold = 0.08
    run_dir = run_baseline(gold, 2026, out_root=tmp_path, threshold=threshold)
    predictions = pd.read_csv(run_dir / "predictions.csv")
    exported_metrics = pd.read_csv(run_dir / "metrics_per_race.csv")

    expected_scored = predictions["stop_k2"].notna() & ~predictions["track_status"].isin(["SC", "VSC"])
    pd.testing.assert_series_equal(predictions["scored"], expected_scored.rename("scored"))
    pd.testing.assert_series_equal(
        predictions["alert"], predictions["probability"].ge(threshold).rename("alert"),
    )
    assert exported_metrics["rows"].tolist() == predictions.groupby("session_key")["scored"].sum().tolist()

    direct_metrics = run_backtest(
        gold, {"baseline_tyre": tyre_baseline}, target_season=2026,
        min_train_races=5, holdout_sessions={11396}, threshold=threshold, output_csv=None,
    ).rename(columns={"brier_score": "brier"})
    pd.testing.assert_frame_equal(exported_metrics[direct_metrics.columns].round(4), direct_metrics)
