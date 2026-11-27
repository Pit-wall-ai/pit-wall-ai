from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.dashboard.predictions import (
    COLUMNS,
    CONTEXT_COLUMNS,
    read_predictions,
    score_at_lap,
    simulated_predictions,
)


CSV = b"""session_key,driver_number,lap_number,probability,stop_k2
11291,16,30,0.42,0
11291,44,30,,1
11291,16,31,0.55,0
11234,16,1,1,1
"""


def test_mock_and_csv_share_the_prediction_contract():
    mock = simulated_predictions()
    imported = read_predictions(CSV)
    assert list(imported.columns) == list(mock.columns) == [*COLUMNS, *CONTEXT_COLUMNS]
    assert mock.groupby("lap_number").size().tolist() == [20] * 57
    stint_laps = mock.set_index(["driver_number", "lap_number"])["lap_number_stint"]
    assert stint_laps.loc[(19, 21)] == 21
    assert stint_laps.loc[(7, 11)] == 1
    assert imported["probability"].tolist() == [0.42, pd.NA, 0.55, 1.0]
    assert imported["is_pit_lap"].isna().all()


def test_prediction_csv_accepts_gold_context_and_preserves_explicit_values():
    imported = read_predictions(b"""session_key,driver_number,lap_number,probability,lap_number_stint,total_laps,total_tyre_age,laps_remaining,stop_k2
11420,16,30,0.42,10,,15,20,0
11420,44,30,0.18,,50,12,18,1
11420,44,50,0.20,,,,0,
""")
    assert imported["lap_number_stint"].tolist() == [10, pd.NA, pd.NA]
    assert imported["total_laps"].tolist() == [50, 50, 50]
    assert imported["probability"].tolist() == [0.42, 0.18, 0.20]
    assert imported["is_pit_lap"].isna().all()


@pytest.mark.parametrize(
    "csv",
    [
        b"session_key,driver_number,lap_number,stop_k2\n11291,16,30,1\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,1.1\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,NaN\n",
        b"session_key,driver_number,lap_number,probability,lap_number_stint\n11291,16,30,0.42,0\n",
        b"session_key,driver_number,lap_number,probability\n11291,16,30,0.42\n11291,16,30,0.24\n",
    ],
)
def test_invalid_csv_is_rejected(csv):
    with pytest.raises(ValueError):
        read_predictions(csv)


def test_dashboard_displays_mock_then_uses_same_ui_for_import(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"
    dashboard = AppTest.from_file(str(app)).run()
    assert not dashboard.exception
    assert [node.proto.popover.label for node in dashboard.get("popover")] == [
        "Importer un CSV", "Réglages du rejeu",
    ]
    assert dashboard.selectbox[1].value == 21
    panels = [element.proto.body for element in dashboard.get("html")]
    assert any("Lusail · Tour 21 / 57" in panel for panel in panels)
    assert any("Données fictives" in panel for panel in panels)
    table = next(panel for panel in panels if "<tbody>" in panel)
    assert table.count("<td class=\"pit-id\">") == 20
    assert table.count('class="pit-active"') == 3
    dashboard.selectbox[1].set_value(31).run()
    assert not dashboard.exception
    assert any("Lusail · Tour 31 / 57" in element.proto.body for element in dashboard.get("html"))

    uploaded = SimpleNamespace(name="predictions.csv", getvalue=lambda: CSV)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploaded)
    dashboard.run()
    assert not dashboard.exception
    dashboard.selectbox[0].set_value(11291).run()
    panels = [element.proto.body for element in dashboard.get("html")]
    assert any("Source · predictions.csv" in panel for panel in panels)
    assert any("42 %" in panel and "Indisponible" in panel for panel in panels)
    assert any("Les arrêts observés sont nécessaires" in panel for panel in panels)
    dashboard.selectbox[1].set_value(31).run()
    assert any("55 %" in element.proto.body for element in dashboard.get("html"))


def test_score_only_counts_completed_alert_windows_and_known_outcomes():
    demo = simulated_predictions()
    assert score_at_lap(demo, 21) == (7, 12, 8, 15)
    assert score_at_lap(demo, 22) == (7, 13, 8, 15)
    assert score_at_lap(demo, 23) == (9, 14, 9, 18)
    assert score_at_lap(read_predictions(CSV), 31) is None

    incomplete = read_predictions(b"""session_key,driver_number,lap_number,probability,is_pit_lap
11291,16,30,0.42,False
11291,16,32,0.10,False
""")
    assert score_at_lap(incomplete, 32) == (0, 0, 0, 0)
