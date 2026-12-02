import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

MIN_TRAIN_RACES = 5
ALERT_METRICS = ["true_stops", "detected_stops", "recall_stops", "mean_lead_laps", "false_alarms"]
PROBABILITY_METRICS = ["positive_rate", "pr_auc", "pr_auc_lift", "brier", "brier_skill"]


@dataclass
class WalkForwardStep:
    step_idx: int
    session_key: int
    race_date: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame


@dataclass
class RaceResult:
    step: WalkForwardStep
    model_name: str
    probabilities: np.ndarray
    alerts: np.ndarray
    scored: np.ndarray
    metrics: dict

def load_gold_seasons(
    root: str | Path | None = None,
    max_year: int | None = None,
    seasons: list[int] | None = None,
    gold_path: str | Path | None = None,
) -> tuple[pd.DataFrame, Path | list[Path]]:
    """Load a single Gold CSV (--gold) or concatenate multiple seasons from PITWALL_DATA_DIR."""
    if gold_path is not None:
        path = Path(gold_path)
        return pd.read_csv(path), path

    data_root = Path(root or os.environ.get("PITWALL_DATA_DIR", "data"))
    gold_root = data_root / "gold" / "openf1"

    if seasons:
        paths = [gold_root / str(y) / "features_matrix.csv" for y in sorted(seasons)]
    else:
        paths = sorted(
            p / "features_matrix.csv"
            for p in gold_root.iterdir()
            if p.is_dir()
            and p.name.isdigit()
            and (max_year is None or int(p.name) <= max_year)
            and (p / "features_matrix.csv").exists()
        )

    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Gold files: {[str(p) for p in missing]}")
    if not paths:
        raise FileNotFoundError(f"No features_matrix.csv found under {gold_root}")

    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)

    # Guard against accidental duplicate rows if a season was merged twice
    if {"session_key", "driver_number", "lap_number"}.issubset(df.columns):
        df = df.drop_duplicates(subset=["session_key", "driver_number", "lap_number"], keep="last")

    return df, paths


def add_gold_arguments(parser: argparse.ArgumentParser, default_seasons=(2023, 2024, 2025, 2026)) -> None:
    """Register --gold and --seasons CLI flags for model runner scripts."""
    parser.add_argument("--gold", help="Path to a pre-merged Gold features_matrix.csv")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=list(default_seasons),
        help="Seasons to load from PITWALL_DATA_DIR/gold/openf1/<year>/ (default: 2023 2024 2025 2026)",
    )


def iter_walk_forward(
    gold_df: pd.DataFrame,
    target_season: int = 2026,
    min_train_races: int = MIN_TRAIN_RACES,
    holdout_sessions: set[int] | None = {11420}, # Las Vegas => Don't train on holdout
) -> Iterator[WalkForwardStep]:
    """Yield chronological (train_df, test_df) splits for a given season."""
    holdout_sessions = holdout_sessions or set()
    df = gold_df[~gold_df["session_key"].isin(holdout_sessions)].copy()

    # Order 2026 races chronologically
    season_races = (
        df[df["season"] == target_season][["session_key", "race_date"]]
        .drop_duplicates()
        .sort_values(["race_date", "session_key"])
        .reset_index(drop=True)
    )

    historical_df = df[df["season"] < target_season]

    for idx in range(min_train_races, len(season_races)):
        test_row = season_races.iloc[idx]
        test_session = int(test_row["session_key"])
        past_sessions = set(season_races.iloc[:idx]["session_key"])

        train_df = pd.concat(
            [historical_df, df[df["session_key"].isin(past_sessions)]],
            ignore_index=True,
        )
        test_df = df[df["session_key"] == test_session].copy()

        yield WalkForwardStep(
            step_idx=idx,
            session_key=test_session,
            race_date=str(test_row["race_date"]),
            train_df=train_df,
            test_df=test_df,
        )


def scored_mask(df: pd.DataFrame, target_col: str, exclude_sc_stops: bool = True) -> np.ndarray:
    """Select labelled laps and optionally exclude SC/VSC."""
    scored = df[target_col].notna()
    if exclude_sc_stops and "track_status" in df.columns:
        scored = scored & ~df["track_status"].isin(["SC", "VSC"])
    return scored.to_numpy()


def probability_metrics(y_true, y_prob) -> dict:
    """Compute probability metrics and their no-skill references on the same rows."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    positive_rate = float(y_true.mean()) if len(y_true) else np.nan
    both_classes = 0 < positive_rate < 1
    pr_auc = float(average_precision_score(y_true, y_prob)) if both_classes else np.nan
    brier = float(brier_score_loss(y_true, y_prob)) if len(y_true) else np.nan
    return {
        "rows": len(y_true),
        "positive_rate": positive_rate,
        "pr_auc": pr_auc,
        "pr_auc_lift": pr_auc / positive_rate if both_classes else np.nan,
        "brier": brier,
        "brier_skill": 1 - brier / (positive_rate * (1 - positive_rate)) if both_classes else np.nan,
    }


# A stop counts as caught when the car was alerted 1 to DETECTION_WINDOW laps before it.
DETECTION_WINDOW = 3


def _alert_metrics(df: pd.DataFrame, target_col: str) -> dict:
    """Stops caught, lead time and false-alarm episodes for one race.

    A stop is caught when the car was alerted 1 to DETECTION_WINDOW laps before it. An alerted lap is a
    false alarm when no stop follows within the label's k laps (target_col == 0) and the lap is not inside
    a stop's detection window: at k = 2, an alert raised exactly 3 laps before a stop counts as a catch
    only, not also as a false alarm.
    """
    lead_times = []
    false_alarms = 0
    total_true_stops = 0

    for _, d_laps in df.groupby("driver_number"):
        # Identify actual pit stop laps (where stop_k1 transitions to 1)
        pit_laps = d_laps.loc[d_laps["stop_k1"] == 1, "lap_number"] + 1
        in_detection_window = pd.Series(False, index=d_laps.index)
        for pit_lap in pit_laps:
            total_true_stops += 1
            # Alerts raised 1 to DETECTION_WINDOW laps before the pit stop count as a catch
            before_stop = (
                (d_laps["lap_number"] >= pit_lap - DETECTION_WINDOW)
                & (d_laps["lap_number"] <= pit_lap - 1)
            )
            in_detection_window |= before_stop
            window = d_laps[before_stop & d_laps["alert"]]
            if not window.empty:
                first_alert_lap = int(window["lap_number"].min())
                lead_times.append(int(pit_lap - first_alert_lap))

        # False alarms: alert raised when no pit stop occurs within the next k laps (target_col),
        # outside every stop's detection window (an alert inside it is already counted as a catch)
        fa_mask = d_laps["alert"] & (d_laps[target_col] == 0) & ~in_detection_window
        # Count distinct false-alarm episodes (avoid double-counting consecutive laps)
        fa_episodes = fa_mask & (~fa_mask.shift(1, fill_value=False))
        false_alarms += int(fa_episodes.sum())

    return {
        "true_stops": total_true_stops,
        "detected_stops": len(lead_times),
        "recall_stops": round(len(lead_times) / total_true_stops, 3) if total_true_stops else np.nan,
        "mean_lead_laps": round(float(np.mean(lead_times)), 2) if lead_times else 0.0,
        "false_alarms": false_alarms,
    }


def _score_race(race_df, probs, target_col, threshold, exclude_sc_stops=True):
    scored = scored_mask(race_df, target_col, exclude_sc_stops)
    alerts = probs >= threshold
    laps = race_df.loc[scored].assign(alert=alerts[scored]).sort_values(["driver_number", "lap_number"])
    metrics = probability_metrics(race_df.loc[scored, target_col], probs[scored])
    metrics.update(_alert_metrics(laps, target_col))
    return scored, alerts, metrics


def _legacy_metrics(metrics: dict) -> dict:
    # The original API reports AP as 1.0 on all-positive races.
    pr_auc = 1.0 if metrics["positive_rate"] == 1.0 else metrics["pr_auc"]
    return {
        **{name: metrics[name] for name in ALERT_METRICS},
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(metrics["brier"], 4),
    }


def evaluate_race_predictions(
    race_df: pd.DataFrame,
    probs: np.ndarray,
    target_col: str = "stop_k2",
    threshold: float = 0.40,
    exclude_sc_stops: bool = True,
) -> dict:
    """Compute pit-wall metrics for one Grand Prix using the original result format."""
    _, _, metrics = _score_race(race_df, np.asarray(probs), target_col, threshold, exclude_sc_stops)
    return _legacy_metrics(metrics)


def iter_backtest_results(
    gold_df: pd.DataFrame,
    models: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]],
    *,
    target_season: int,
    min_train_races: int,
    holdout_sessions: set[int] | None,
    target_col: str,
    threshold: float,
) -> Iterator[RaceResult]:
    """Fit and score each model on each chronological walk-forward split."""
    for step in iter_walk_forward(gold_df, target_season, min_train_races, holdout_sessions):
        for model_name, predict_fn in models.items():
            probabilities = np.asarray(predict_fn(step.train_df, step.test_df))
            scored, alerts, metrics = _score_race(step.test_df, probabilities, target_col, threshold)
            yield RaceResult(step, model_name, probabilities, alerts, scored, metrics)


def run_backtest(
    gold_df: pd.DataFrame,
    models: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]],
    target_season: int = 2026,
    min_train_races: int = MIN_TRAIN_RACES,
    holdout_sessions: set[int] | None = None,
    target_col: str = "stop_k2",
    threshold: float = 0.40,
    output_csv: str | Path | None = "reports/walk_forward_2026.csv",
) -> pd.DataFrame:
    """
    Run walk-forward evaluation across all GP of target_season for multiple models,
    compare against baseline, and optionally export a per-GP CSV report.
    """
    records = []

    for result in iter_backtest_results(
        gold_df,
        models,
        target_season=target_season,
        min_train_races=min_train_races,
        holdout_sessions=holdout_sessions,
        target_col=target_col,
        threshold=threshold,
    ):
        step = result.step
        records.append({
            "step": step.step_idx,
            "session_key": step.session_key,
            "race_date": step.race_date,
            "model": result.model_name,
            **_legacy_metrics(result.metrics),
        })

    report_df = pd.DataFrame(records)

    # Add delta columns vs baseline if a "baseline" model is provided
    if not report_df.empty and "baseline" in models:
        base = (
            report_df[report_df["model"] == "baseline"]
            .set_index("session_key")[["mean_lead_laps", "false_alarms", "pr_auc"]]
            .rename(
                columns={
                    "mean_lead_laps": "base_lead_laps",
                    "false_alarms": "base_false_alarms",
                    "pr_auc": "base_pr_auc",
                }
            )
        )
        report_df = report_df.merge(base, on="session_key", how="left")
        report_df["delta_lead_laps_vs_base"] = (
            report_df["mean_lead_laps"] - report_df["base_lead_laps"]
        ).round(2)
        report_df["delta_false_alarms_vs_base"] = (
            report_df["false_alarms"] - report_df["base_false_alarms"]
        )
        report_df["delta_pr_auc_vs_base"] = (
            report_df["pr_auc"] - report_df["base_pr_auc"]
        ).round(4)
        report_df = report_df.drop(
            columns=["base_lead_laps", "base_false_alarms", "base_pr_auc"]
        )

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(out_path, index=False)

    return report_df

