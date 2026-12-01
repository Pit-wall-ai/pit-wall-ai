import json
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pitwall.models.eval_xgboost import compare_runs
from pitwall.models.run_baseline import main as baseline_main
from pitwall.models.run_logistic import main as logistic_main
from pitwall.models.run_xgboost import main as xgboost_main
from pitwall.models.run_xgboost import run_xgboost
from pitwall.models.store import load_model, log_run, predict, publish_run
from pitwall.models.xgboost_model import (
    COLUMNS, FEATURES, CATEGORIES, EXCLUDED, fit_xgboost, prepare, select_training_rows,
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


def _with_model_columns(frame):
    missing = {column: 0 for column in FEATURES if column not in frame}
    return frame.assign(**missing) if missing else frame


@pytest.fixture
def evaluation_csv(tmp_path):
    gold = _with_model_columns(gold_season(n_races=6))
    gold["split"] = np.where(gold["session_key"].eq(11420), "inference", "train")
    path = tmp_path / "features_matrix.csv"
    gold.to_csv(path, index=False)
    return path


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
    d = prepare(_minimal_gold(["SOFT", "HARD"], ["GREEN", "GREEN"]))
    assert all(c in d.columns for c in COLUMNS)
    assert d["compound_WET"].sum() == 0 and d["compound_SOFT"].sum() == 1
    assert all(d[c].dtype != bool for c in COLUMNS)


def test_prepare_rejects_invalid_boolean_values():
    frame = _minimal_gold(["SOFT"], ["GREEN"])
    frame["rainfall"] = "unknown"
    with pytest.raises(ValueError, match="Invalid boolean value in rainfall"):
        prepare(frame)


def test_csv_booleans_survive_prepare(evaluation_csv):
    gold = pd.read_csv(evaluation_csv)
    gold["rainfall"] = np.resize(np.array([True, None, False], dtype=object), len(gold))
    gold.to_csv(evaluation_csv, index=False)

    from_csv = pd.read_csv(evaluation_csv)
    assert pd.api.types.is_object_dtype(from_csv["rainfall"])
    assert prepare(from_csv)["rainfall"].head(3).tolist() == [1, 0, 0]


def test_model_round_trip_preserves_calibrated_predictions(evaluation_csv, tmp_path):
    import joblib

    gold = pd.read_csv(evaluation_csv)
    gold = gold.assign(**{column: 0 for column in FEATURES if column not in gold})
    model = fit_xgboost(gold.loc[gold["split"].eq("train")])
    inference = gold.loc[gold["split"].eq("inference"), FEATURES]
    expected = model.predict(inference)

    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    assert loaded.feature_columns == tuple(COLUMNS)
    np.testing.assert_array_equal(loaded.predict(inference.iloc[:, ::-1]), expected)


def test_run_requires_enough_races(tmp_path):
    gold = _with_model_columns(gold_season(n_races=4))
    with pytest.raises(ValueError, match="Not enough 2026 races"):
        run_xgboost(gold, 2026, out_root=tmp_path, min_train_races=5)


def test_run_writes_the_shared_folder(tmp_path, monkeypatch):
    gold = _with_model_columns(gold_season(n_races=6))
    monkeypatch.setattr("pitwall.models.run_xgboost.predict_xgboost", lambda train, test: np.full(len(test), 0.2))
    run_dir = run_xgboost(gold, 2026, out_root=tmp_path, min_train_races=5)

    predictions = pd.read_csv(run_dir / "predictions.csv")
    summary = json.loads((run_dir / "summary.json").read_text())
    assert predictions["session_key"].unique().tolist() == [1005]
    assert summary["model"] == "xgboost_v1"
    assert summary["artifact"] == "model.joblib"
    assert summary["params"]["alert_threshold"] == 0.15
    assert (run_dir / "metrics_per_race.csv").is_file()
    assert not (run_dir / "model_table.csv").exists()
    loaded = load_model(run_dir)
    sample = gold.head(2)
    np.testing.assert_array_equal(predict(loaded, sample), loaded.predict(sample))


def test_compare_runs_reads_the_shared_summaries(tmp_path, monkeypatch):
    gold = _with_model_columns(gold_season(n_races=6))
    monkeypatch.setattr("pitwall.models.run_xgboost.predict_xgboost", lambda train, test: np.full(len(test), 0.2))
    run_dir = run_xgboost(gold, 2026, out_root=tmp_path, min_train_races=5)
    comparison = compare_runs([run_dir])
    assert comparison["model"].tolist() == ["xgboost_v1"]
    assert comparison["artifact"].tolist() == ["model.joblib"]


def test_publish_run_points_latest_at_the_same_files(tmp_path, monkeypatch):
    gold = _with_model_columns(gold_season(n_races=6))
    monkeypatch.setattr("pitwall.models.run_xgboost.predict_xgboost", lambda train, test: np.full(len(test), 0.2))
    run_dir = run_xgboost(gold, 2026, out_root=tmp_path, min_train_races=5)
    summary = json.loads((run_dir / "summary.json").read_text())

    s3 = MagicMock()
    uploaded = {}

    def upload(filename, bucket, key, ExtraArgs):
        uploaded[key] = ExtraArgs["ContentType"]

    manifests = {}

    def put_object(*, Bucket, Key, ContentType, Body):
        manifests[Key] = json.loads(Body)

    s3.upload_file.side_effect = upload
    s3.put_object.side_effect = put_object
    location = publish_run(s3, "test-bucket", run_dir)

    prefix = f"models/xgboost_v1/{summary['run_id']}"
    assert location == "s3://test-bucket/models/xgboost_v1/latest.json"
    assert uploaded[f"{prefix}/predictions.csv"] == "text/csv"
    assert uploaded[f"{prefix}/model.joblib"] == "application/octet-stream"
    manifest = manifests["models/xgboost_v1/latest.json"]
    assert manifest["run_id"] == summary["run_id"]
    assert manifest["artifact"] == "model.joblib"
    assert manifest["files"]["summary.json"] == f"{prefix}/summary.json"


def test_log_run_rejects_a_database_url(tmp_path):
    with pytest.raises(ValueError, match="HTTP"):
        log_run(tmp_path, uri="postgresql://pitwall@ep.neon.tech/mlflow")


def test_log_run_records_metadata_and_registers_model(tmp_path, monkeypatch):
    run_dir = tmp_path / "20260101T000000Z"
    run_dir.mkdir()
    (run_dir / "model.joblib").write_bytes(b"model")
    (run_dir / "summary.json").write_text(json.dumps({
        "model": "logistic_v1",
        "run_id": "20260101T000000Z",
        "artifact": "model.joblib",
        "params": {
            "season": 2026,
            "alert_threshold": 0.3,
            "min_train_races": 5,
            "holdout_sessions": [11420],
        },
        "pooled": {"rows": 12, "pr_auc": 0.2, "brier": 0.1, "pr_auc_lift": None},
    }))
    mlflow = MagicMock()
    active = MagicMock()
    active.info.run_id = "mlflow-1"
    mlflow.start_run.return_value.__enter__.return_value = active
    mlflow.pyfunc.log_model.return_value.model_uri = "models:/m-123"
    mlflow.register_model.return_value.version = "1"
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)

    assert log_run(run_dir, uri="https://mlflow.pitwall-ai.duckdns.org") == "mlflow-1"
    mlflow.set_tracking_uri.assert_called_once_with("https://mlflow.pitwall-ai.duckdns.org")
    mlflow.set_experiment.assert_called_once_with("logistic_v1")
    mlflow.start_run.assert_called_once_with(run_name="20260101T000000Z")
    mlflow.log_params.assert_called_once_with({
        "season": 2026, "alert_threshold": 0.3, "min_train_races": 5, "holdout_sessions": "[11420]",
    })
    mlflow.log_metrics.assert_called_once_with({"rows": 12.0, "pr_auc": 0.2, "brier": 0.1})
    mlflow.log_artifact.assert_called_once_with(str(run_dir / "summary.json"))
    logged_model = mlflow.pyfunc.log_model.call_args.kwargs
    assert logged_model["name"] == "model"
    assert logged_model["loader_module"] == "pitwall.models.store"
    assert logged_model["data_path"] == str(run_dir / "model.joblib")
    mlflow.register_model.assert_called_once_with("models:/m-123", "logistic_v1")


def test_registered_loader_scores_with_the_saved_model(tmp_path):
    import joblib

    from pitwall.models.baseline import fit_tyre_hazard
    from pitwall.models.store import _load_pyfunc
    from test_baseline import cells

    frame = cells(("MEDIUM", 5, 4, 1))
    model = fit_tyre_hazard(frame, prior_strength=0, monotonic=False)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = _load_pyfunc(path)
    np.testing.assert_allclose(loaded.predict(frame.head(1)), predict(model, frame.head(1)))


def test_each_script_logs_the_written_run(tmp_path, monkeypatch):
    gold = tmp_path / "gold.csv"
    gold.write_text("session_key\n1\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({
        "test_races": 1,
        "pooled": {
            "rows": 1, "positive_rate": 0.1, "pr_auc": 0.2, "pr_auc_lift": 2.0,
            "brier": 0.1, "brier_skill": 0.0,
        },
    }))
    logged = []
    for module_name, runner_name in (
        ("pitwall.models.run_baseline", "run_baseline"),
        ("pitwall.models.run_logistic", "run_logistic"),
        ("pitwall.models.run_xgboost", "run_xgboost"),
    ):
        monkeypatch.setattr(f"{module_name}.{runner_name}", lambda *args, **kwargs: run_dir)
        monkeypatch.setattr(
            f"{module_name}.log_if_requested",
            lambda enabled, path, name=runner_name: logged.append((name, enabled, path)),
        )

    argv = ["2026", "--gold", str(gold), "--out", str(tmp_path)]
    baseline_main(argv)
    logistic_main(argv)
    xgboost_main(argv)
    assert logged == [
        ("run_baseline", False, run_dir),
        ("run_logistic", False, run_dir),
        ("run_xgboost", False, run_dir),
    ]

    baseline_main([*argv, "--mlflow"])
    logistic_main([*argv, "--mlflow"])
    xgboost_main([*argv, "--mlflow"])
    assert logged[-3:] == [
        ("run_baseline", True, run_dir),
        ("run_logistic", True, run_dir),
        ("run_xgboost", True, run_dir),
    ]
