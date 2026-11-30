"""Compare run folders that were written by the shared walk-forward.

Usage:
    python -m pitwall.models.eval_xgboost reports/baseline_tyre/<run_id> \\
        reports/logistic_v1/<run_id> reports/xgboost_v1/<run_id>

Reads each summary.json and prints the pooled metrics already stored there.
It does not train again and does not write a second report.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def compare_runs(run_dirs):
    """One row per run folder, using the pooled metrics from its summary."""
    rows = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            raise ValueError(f"No summary.json in {run_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append({
            "model": summary["model"],
            "run_id": summary["run_id"],
            "artifact": summary.get("artifact"),
            **summary["pooled"],
        })
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", help="Run folders produced by run_baseline, run_logistic, or run_xgboost")
    args = parser.parse_args(argv)
    comparison = compare_runs(args.run_dirs)
    print(comparison.to_string(index=False))
    return comparison


if __name__ == "__main__":
    main()
