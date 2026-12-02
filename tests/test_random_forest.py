import json

import joblib
import numpy as np
import pandas as pd
import pytest

from pitwall.models import logistic
from pitwall.models.random_forest import (
    feature_columns, feature_frame, fit_random_forest, importance_table, make_predict_fn,
    predict_random_forest,
)
from pitwall.models.run_random_forest import main as random_forest_main
from pitwall.models.run_random_forest import merge_extra_features, model_name, run_random_forest
from pitwall.models.store import _load_pyfunc, load_model, predict
from test_baseline import gold_season
from test_logistic import dry_race

SMALL = dict(n_estimators=50)   # fewer trees keep the tests fast
# With n_jobs=-1 the trees' probabilities are added in whatever order the threads finish, so two
# predictions of the same forest can differ in the last digit (about 1e-16): compare with a tolerance.
SAME = dict(rtol=0, atol=1e-12)
RUN_FILES = {"predictions.csv", "metrics_per_race.csv", "summary.json", "model.joblib"}


def extended_columns(df, seed=0):
    """Add the extra Gold columns of the extended set, with gaps, text booleans and odd categories."""
    rng = np.random.default_rng(seed)
    n = len(df)
    out = df.copy()
    for column in ["track_temperature", "air_temperature", "gap_to_leader", "gap_to_ahead",
                   "lap_speed_variation", "lap_delta_to_stint_best", "lap_delta_to_ahead"]:
        out[column] = rng.normal(size=n)
    out["lap_delta_to_stint_best"] = out["lap_delta_to_stint_best"].where(out["lap_number_stint"] > 5)
    out["position"] = rng.integers(1, 21, size=n)
    out["race_completed_pct"] = 1 - out["laps_remaining"] / 20
    out["tyre_age_compound"] = out["total_tyre_age"] / 12
    for column in ["is_pit_out_lap", "rainfall", "team_radio", "started_raining", "stopped_raining"]:
        out[column] = False
    out["team_radio"] = np.where(np.arange(n) % 7 == 0, "True", "False")   # booleans read as text
    return out


def test_base_inputs_are_the_logistic_inputs():
    df = dry_race()
    pd.testing.assert_frame_equal(feature_frame(df, "base"), logistic.feature_frame(df))
    assert feature_columns("base") == ["total_tyre_age", "laps_remaining", "stint_number",
                                       "is_neutralised", "compound"]


def test_extended_inputs_give_the_xgboost_29_columns():
    train = extended_columns(pd.concat([dry_race(session=i) for i in range(6)], ignore_index=True))
    model = fit_random_forest(train, feature_set="extended", **SMALL)
    assert len(feature_columns("extended")) == 21
    assert len(model.feature_names) == 29
    frame = feature_frame(train.assign(compound="UNKNOWN"), "extended")
    assert frame["compound"].isna().all()                         # outside the fixed categories
    assert set(frame["team_radio"].unique()) == {0.0, 1.0}        # "True" / "False" text -> 1 / 0


def test_forest_learns_higher_risk_on_older_tyres():
    rows = []
    for i in range(40):
        rows.append(dry_race(pit_lap=8, session=i).assign(driver_number=1))
    for i in range(40, 80):
        rows.append(dry_race(pit_lap=16, session=i).assign(driver_number=1))
    model = fit_random_forest(pd.concat(rows, ignore_index=True), **SMALL)
    young = predict_random_forest(model, pd.DataFrame({
        "compound": ["MEDIUM"], "total_tyre_age": [3], "lap_number_stint": [3],
        "laps_remaining": [40], "stint_number": [1], "track_status": ["GREEN"],
    }))[0]
    old = predict_random_forest(model, pd.DataFrame({
        "compound": ["MEDIUM"], "total_tyre_age": [15], "lap_number_stint": [15],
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
    probs = make_predict_fn(**SMALL)(train, test)
    assert len(probs) == 3 and not np.isnan(probs).any()


def test_predictions_do_not_look_at_test_labels():
    gold = gold_season()
    train, test = gold[gold["session_key"] < 1005], gold[gold["session_key"] == 1005].copy()
    shuffled = test.assign(stop_k1=test["stop_k1"].sample(frac=1, random_state=0).to_numpy(),
                           stop_k2=test["stop_k2"].sample(frac=1, random_state=1).to_numpy())
    predict_fn = make_predict_fn(**SMALL)
    np.testing.assert_allclose(predict_fn(train, test), predict_fn(train, shuffled), **SAME)


def test_same_seed_gives_the_same_forest_and_another_seed_does_not():
    gold = gold_season()
    train, test = gold[gold["session_key"] < 1005], gold[gold["session_key"] == 1005]
    first = make_predict_fn(random_state=0, **SMALL)(train, test)
    np.testing.assert_allclose(first, make_predict_fn(random_state=0, **SMALL)(train, test), **SAME)
    assert not np.allclose(first, make_predict_fn(random_state=1, **SMALL)(train, test), **SAME)


def test_unknown_feature_set_is_refused():
    with pytest.raises(ValueError, match="Unknown feature set"):
        fit_random_forest(gold_season(), feature_set="everything")


def test_importance_is_measured_per_input():
    gold = gold_season()
    model = fit_random_forest(gold[gold["session_key"] < 1005], **SMALL)
    table = importance_table(model, gold[gold["session_key"].isin([1005, 1006, 1007])])
    assert set(table["feature"]) == set(feature_columns("base"))  # compound counted once
    assert table["impurity_importance"].sum() == pytest.approx(1.0)


def test_model_name_follows_the_input_set():
    assert model_name("base") == "random_forest_v1"
    assert model_name("extended") == "random_forest_extended_v1"


def test_run_writes_the_shared_folder_and_a_loadable_forest(tmp_path):
    gold = gold_season(n_races=8)
    run_dir = run_random_forest(gold, 2026, out_root=tmp_path, min_train_races=5, **SMALL)

    predictions = pd.read_csv(run_dir / "predictions.csv")
    summary = json.loads((run_dir / "summary.json").read_text())

    assert {path.name for path in run_dir.iterdir()} == RUN_FILES
    assert summary["model"] == "random_forest_v1" and summary["artifact"] == "model.joblib"
    assert summary["params"]["feature_set"] == "base"
    assert set(summary["params"]["features"]) == set(feature_columns("base"))
    assert summary["params"]["min_samples_leaf"] == 30 and summary["params"]["class_weight"] is None
    assert 11420 not in set(predictions["session_key"])
    assert summary["pooled"]["pr_auc"] > summary["pooled"]["positive_rate"]

    frozen = summary["frozen_model"]
    assert 11420 not in frozen["trained_on_sessions"]
    importance = frozen["importance"]
    assert set(importance["measured_on_sessions"]).isdisjoint(importance["trained_on_sessions"])
    assert {row["feature"] for row in importance["table"]} == set(feature_columns("base"))

    training = gold[gold["session_key"] != 11420]
    sample = training.head(5)
    expected = predict_random_forest(fit_random_forest(training, **SMALL), sample)
    np.testing.assert_allclose(predict(load_model(run_dir), sample), expected, **SAME)


def test_extended_run_gets_its_own_name(tmp_path):
    gold = extended_columns(gold_season(n_races=8))
    run_dir = run_random_forest(gold, 2026, out_root=tmp_path, min_train_races=5,
                                feature_set="extended", **SMALL)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["model"] == "random_forest_extended_v1"
    assert len(summary["frozen_model"]["model_columns"]) == 29


def test_extended_rivals_is_the_extended_set_plus_rival_stops():
    assert set(feature_columns("extended_rivals")) == set(feature_columns("extended")) | {"rivals_stopped_2laps"}
    assert model_name("extended_rivals") == "random_forest_extended_rivals_v1"


def test_extra_features_are_merged_and_recorded(tmp_path):
    gold = extended_columns(gold_season(n_races=8))
    extra = gold[["session_key", "driver_number", "lap_number"]].assign(
        rivals_stopped_2laps=(gold["lap_number"] % 3).astype(float))
    path = tmp_path / "rival_stops.csv"
    extra.to_csv(path, index=False)

    merged, record = merge_extra_features(gold, path)
    assert len(merged) == len(gold)
    assert record["columns"] == ["rivals_stopped_2laps"] and len(record["sha256"]) == 64

    run_dir = run_random_forest(merged, 2026, out_root=tmp_path / "runs", min_train_races=5,
                                feature_set="extended_rivals", extra_features=record, **SMALL)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["model"] == "random_forest_extended_rivals_v1"
    assert summary["params"]["extra_features"] == record
    assert "rivals_stopped_2laps" in summary["params"]["features"]


def test_extra_features_cannot_repeat_gold_columns_or_rows(tmp_path):
    gold = gold_season(n_races=2)
    keys = ["session_key", "driver_number", "lap_number"]
    repeats = tmp_path / "repeats.csv"
    gold[keys + ["stop_k1"]].to_csv(repeats, index=False)
    with pytest.raises(ValueError, match="repeats Gold columns"):
        merge_extra_features(gold, repeats)
    doubled = tmp_path / "doubled.csv"
    pd.concat([gold[keys]] * 2).assign(rivals_stopped_2laps=1.0).to_csv(doubled, index=False)
    with pytest.raises(pd.errors.MergeError):
        merge_extra_features(gold, doubled)


def test_script_refuses_rival_set_without_the_column(tmp_path):
    gold = tmp_path / "gold.csv"
    extended_columns(gold_season(n_races=2)).to_csv(gold, index=False)
    with pytest.raises(SystemExit):
        random_forest_main(["2026", "--gold", str(gold), "--features", "extended_rivals"])


def test_registered_loader_scores_with_the_saved_forest(tmp_path):
    gold = gold_season()
    model = fit_random_forest(gold[gold["session_key"] < 1005], **SMALL)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    sample = gold[gold["session_key"] == 1005].head(4)
    np.testing.assert_allclose(_load_pyfunc(path).predict(sample), predict(model, sample), **SAME)
    np.testing.assert_allclose(model.predict(sample), predict_random_forest(model, sample), **SAME)


def test_script_publishes_and_logs_only_when_asked(tmp_path, monkeypatch):
    gold = tmp_path / "gold.csv"
    gold.write_text("session_key\n1\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({
        "test_races": 1,
        "pooled": {"rows": 1, "positive_rate": 0.1, "pr_auc": 0.2, "pr_auc_lift": 2.0,
                   "brier": 0.1, "brier_skill": 0.0},
    }))
    calls = []
    monkeypatch.setattr("pitwall.models.run_random_forest.run_random_forest", lambda *a, **k: run_dir)
    monkeypatch.setattr("pitwall.models.run_random_forest.publish_if_requested",
                        lambda bucket, path: calls.append(("publish", bucket, path)))
    monkeypatch.setattr("pitwall.models.run_random_forest.log_if_requested",
                        lambda enabled, path: calls.append(("mlflow", enabled, path)))

    argv = ["2026", "--gold", str(gold)]
    random_forest_main(argv)
    random_forest_main([*argv, "--bucket", "pitwall-ai-data", "--mlflow"])
    assert calls == [
        ("publish", None, run_dir), ("mlflow", False, run_dir),
        ("publish", "pitwall-ai-data", run_dir), ("mlflow", True, run_dir),
    ]
