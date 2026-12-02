import numpy as np
import pandas as pd
import pytest

from pitwall.models.backtest import _label_horizon, evaluate_race_predictions, iter_walk_forward, run_backtest


def _make_synthetic_gold_df() -> pd.DataFrame:
    """Build a synthetic multi-race Gold dataset across 2025 and 2026."""
    races = [
        # Historical season (2025)
        {"season": 2025, "session_key": 9001, "race_date": "2025-11-30"},
        # 2026 chronological races
        {"season": 2026, "session_key": 11234, "race_date": "2026-03-08"},
        {"season": 2026, "session_key": 11245, "race_date": "2026-03-15"},
        {"season": 2026, "session_key": 11253, "race_date": "2026-03-29"},
        {"season": 2026, "session_key": 11280, "race_date": "2026-05-03"},
        # Blind holdout race (e.g. Las Vegas)
        {"season": 2026, "session_key": 11420, "race_date": "2026-11-29"},
    ]

    rows = []
    for race in races:
        for driver in [1, 16]:
            for lap in range(1, 11):
                rows.append(
                    {
                        "season": race["season"],
                        "session_key": race["session_key"],
                        "race_date": race["race_date"],
                        "driver_number": driver,
                        "lap_number": lap,
                        "track_status": "GREEN",
                        "total_tyre_age": lap,
                        "stop_k1": 0,
                        "stop_k2": 0,
                    }
                )
    return pd.DataFrame(rows)


def test_iter_walk_forward_strict_chronological_order_and_no_leakage():
    """Verify strict temporal ordering, zero train/test overlap, and holdout exclusion."""
    gold_df = _make_synthetic_gold_df()
    # Intentionally shuffle rows to verify internal sorting
    gold_df = gold_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    holdout = {11420}
    steps = list(
        iter_walk_forward(
            gold_df,
            target_season=2026,
            min_train_races=2,
            holdout_sessions=holdout,
        )
    )

    # 4 non-holdout races in 2026 with min_train_races=2 -> 2 test steps (indices 2 and 3)
    assert len(steps) == 2
    assert [s.session_key for s in steps] == [11253, 11280]

    for step in steps:
        train_sessions = set(step.train_df["session_key"].unique())
        test_sessions = set(step.test_df["session_key"].unique())

        # 1. Test set contains only the target race
        assert test_sessions == {step.session_key}

        # 2. Zero overlap between train and test sessions
        assert train_sessions.isdisjoint(test_sessions)

        # 3. Holdout race never appears in train or test
        assert holdout.isdisjoint(train_sessions)
        assert holdout.isdisjoint(test_sessions)

        # 4. Historical 2025 data is preserved in train
        assert 9001 in train_sessions

        # 5. All training race dates are strictly earlier than the test race date
        assert (step.train_df["race_date"] < step.race_date).all()


def test_evaluate_race_predictions_lead_time_and_false_alarms():
    """Verify lead time calculation, false alarm episode grouping, and SC filtering."""
    # Single race, 2 drivers, 10 laps
    rows = []
    for driver in [1, 44]:
        for lap in range(1, 11):
            rows.append(
                {
                    "session_key": 11234,
                    "driver_number": driver,
                    "lap_number": lap,
                    "track_status": "GREEN",
                    "stop_k1": 0,
                    "stop_k2": 0,
                    "prob": 0.05,
                }
            )
    df = pd.DataFrame(rows)

    # --- Scenario Driver 1 ---
    # True pit stop on Lap 7 -> stop_k1 == 1 on Lap 6, stop_k2 == 1 on Laps 5 & 6
    df.loc[(df["driver_number"] == 1) & (df["lap_number"] == 6), "stop_k1"] = 1
    df.loc[(df["driver_number"] == 1) & (df["lap_number"].isin([5, 6])), "stop_k2"] = 1

    # Model alerts on Lap 5 (2 laps before pit stop on Lap 7) and stays above threshold on Lap 6
    df.loc[(df["driver_number"] == 1) & (df["lap_number"].isin([5, 6])), "prob"] = 0.75

    # Consecutive false alarms on Laps 1 & 2 (no stop within 2 laps -> counts as 1 episode)
    df.loc[(df["driver_number"] == 1) & (df["lap_number"].isin([1, 2])), "prob"] = 0.60

    # --- Scenario Driver 44 ---
    # Opportunistic pit stop under SC on Lap 5 (stop_k1 == 1 on Lap 4) -> should be ignored if exclude_sc_stops=True
    df.loc[(df["driver_number"] == 44) & (df["lap_number"] == 4), "track_status"] = "SC"
    df.loc[(df["driver_number"] == 44) & (df["lap_number"] == 4), "stop_k1"] = 1
    df.loc[(df["driver_number"] == 44) & (df["lap_number"].isin([3, 4])), "stop_k2"] = 1

    # Isolated false alarm on Lap 8 for Driver 44 -> counts as 1 episode
    df.loc[(df["driver_number"] == 44) & (df["lap_number"] == 8), "prob"] = 0.55

    metrics = evaluate_race_predictions(
        race_df=df,
        probs=df["prob"].to_numpy(),
        target_col="stop_k2",
        threshold=0.40,
        exclude_sc_stops=True,
    )

    # Only Driver 1's green-flag stop on Lap 7 is counted (Driver 44's SC stop is excluded)
    assert metrics["true_stops"] == 1
    assert metrics["detected_stops"] == 1
    assert metrics["recall_stops"] == 1.0
    # First alert was at Lap 5 for a pit stop at Lap 7 -> 2 laps of lead time
    assert metrics["mean_lead_laps"] == 2.0
    # 1 consecutive episode for Driver 1 (Laps 1-2) + 1 episode for Driver 44 (Lap 8) = 2 false alarms
    assert metrics["false_alarms"] == 2
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert not np.isnan(metrics["pr_auc"])


def test_evaluate_race_predictions_missed_stop():
    """Verify that a stop with no alert in the [pit_lap - 3, pit_lap - 1] window yields 0 recall."""
    df = pd.DataFrame(
        {
            "session_key": [11234] * 6,
            "driver_number": [16] * 6,
            "lap_number": [1, 2, 3, 4, 5, 6],
            "track_status": ["GREEN"] * 6,
            "stop_k1": [0, 0, 0, 1, 0, 0],  # Pit stop on Lap 5
            "stop_k2": [0, 0, 1, 1, 0, 0],
        }
    )
    # Model stays below threshold on all laps
    probs = np.array([0.05, 0.08, 0.12, 0.20, 0.02, 0.02])

    metrics = evaluate_race_predictions(
        race_df=df,
        probs=probs,
        target_col="stop_k2",
        threshold=0.40,
    )

    assert metrics["true_stops"] == 1
    assert metrics["detected_stops"] == 0
    assert metrics["recall_stops"] == 0.0
    assert metrics["mean_lead_laps"] == 0.0
    assert metrics["false_alarms"] == 0

def _one_car_stopping_on_lap_10():
    """One car, laps 1-10, real stop on lap 10 (stop_k1 == 1 on lap 9)."""
    return pd.DataFrame(
        {
            "session_key": [11234] * 10,
            "driver_number": [16] * 10,
            "lap_number": list(range(1, 11)),
            "track_status": ["GREEN"] * 10,
            "stop_k1": [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "stop_k2": [0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
            "stop_k3": [0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
        }
    )


@pytest.mark.parametrize(
    "target_col, caught, false_alarms", [("stop_k1", 0, 1), ("stop_k2", 0, 1), ("stop_k3", 1, 0)]
)
def test_alert_3_laps_before_a_stop_is_judged_by_the_label(target_col, caught, false_alarms):
    """An alert on lap 7 for a stop on lap 10 catches it only when the label looks 3 laps ahead (k = 3).
    At k = 1 or 2, lap 7 is labelled 0: the alert is a false alarm only, not also a catch."""
    df = _one_car_stopping_on_lap_10()
    probs = np.full(10, 0.05)
    probs[6] = 0.90  # lap 7 only

    metrics = evaluate_race_predictions(df, probs, target_col=target_col, threshold=0.40)

    assert metrics["detected_stops"] == caught
    assert metrics["false_alarms"] == false_alarms


@pytest.mark.parametrize("target_col, lap", [("stop_k1", 9), ("stop_k2", 8), ("stop_k3", 7)])
def test_alert_k_laps_before_a_stop_is_a_catch(target_col, lap):
    """An alert exactly k laps before the stop (the earliest lap labelled 1) catches it, k laps ahead."""
    df = _one_car_stopping_on_lap_10()
    probs = np.full(10, 0.05)
    probs[lap - 1] = 0.90

    metrics = evaluate_race_predictions(df, probs, target_col=target_col, threshold=0.40)

    assert metrics["detected_stops"] == 1
    assert metrics["mean_lead_laps"] == 10 - lap
    assert metrics["false_alarms"] == 0


def test_alert_long_before_a_stop_is_a_false_alarm():
    """Alerts on laps 5-6 (4-5 laps before the stop) catch nothing and count as one false-alarm episode."""
    df = _one_car_stopping_on_lap_10()
    probs = np.full(10, 0.05)
    probs[[4, 5]] = 0.90  # laps 5 and 6

    metrics = evaluate_race_predictions(df, probs, target_col="stop_k2", threshold=0.40)

    assert metrics["detected_stops"] == 0
    assert metrics["false_alarms"] == 1


def test_alert_streak_crossing_into_the_label_horizon():
    """At k = 2, laps 5-8 alerted: laps 5-7 (labelled 0) are one false-alarm episode,
    lap 8 (labelled 1) catches the stop, 2 laps ahead."""
    df = _one_car_stopping_on_lap_10()
    probs = np.full(10, 0.05)
    probs[[4, 5, 6, 7]] = 0.90  # laps 5 to 8

    metrics = evaluate_race_predictions(df, probs, target_col="stop_k2", threshold=0.40)

    assert metrics["detected_stops"] == 1
    assert metrics["mean_lead_laps"] == 2.0
    assert metrics["false_alarms"] == 1


@pytest.mark.parametrize("target_col, laps", [("stop_k1", 1), ("stop_k2", 2), ("stop_k3", 3)])
def test_label_horizon_is_read_from_the_label_name(target_col, laps):
    assert _label_horizon(target_col) == laps


@pytest.mark.parametrize("target_col", ["stop", "stop_k", "stop_kx", "pit_k2"])
def test_label_horizon_refuses_other_label_names(target_col):
    with pytest.raises(ValueError):
        _label_horizon(target_col)


def test_run_backtest_baseline_comparison_and_csv_export(tmp_path):
    """Verify multi-model orchestration, delta calculation vs baseline, and CSV output."""
    gold_df = _make_synthetic_gold_df()

    # Inject a true pit stop on Lap 7 (stop_k1 == 1 on Lap 6, stop_k2 == 1 on Laps 5 & 6)
    # for Driver 1 in the first test session (11253)
    mask_stop = (gold_df["session_key"] == 11253) & (gold_df["driver_number"] == 1)
    gold_df.loc[mask_stop & (gold_df["lap_number"] == 6), "stop_k1"] = 1
    gold_df.loc[mask_stop & (gold_df["lap_number"].isin([5, 6])), "stop_k2"] = 1

    def dummy_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
        # Alerts 1 lap before pit stop (Lap 6) + 2 false alarms (Laps 1 & 3)
        probs = np.full(len(test_df), 0.05)
        cond_d1 = (test_df["session_key"] == 11253) & (test_df["driver_number"] == 1)
        probs[(cond_d1 & test_df["lap_number"].isin([1, 3, 6])).to_numpy()] = 0.60
        return probs

    def dummy_ml(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
        # Alerts 2 laps before pit stop (Lap 5) + 0 false alarms
        probs = np.full(len(test_df), 0.05)
        cond_d1 = (test_df["session_key"] == 11253) & (test_df["driver_number"] == 1)
        probs[(cond_d1 & test_df["lap_number"].isin([5, 6])).to_numpy()] = 0.80
        return probs

    csv_file = tmp_path / "reports" / "walk_forward_2026.csv"
    report = run_backtest(
        gold_df=gold_df,
        models={"baseline": dummy_baseline, "ml_candidate": dummy_ml},
        target_season=2026,
        min_train_races=2,
        holdout_sessions={11420},
        threshold=0.40,
        output_csv=csv_file,
    )

    assert csv_file.exists()
    # 2 test races x 2 models = 4 rows
    assert len(report) == 4

    ml_race1 = report[
        (report["session_key"] == 11253) & (report["model"] == "ml_candidate")
    ].iloc[0]

    # ML gets 2 laps lead time vs 1 for baseline -> +1.0 lap
    assert ml_race1["delta_lead_laps_vs_base"] == 1.0
    # ML gets 0 false alarms vs 2 for baseline -> -2 false alarms
    assert ml_race1["delta_false_alarms_vs_base"] == -2
