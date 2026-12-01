"""HTML rendering for the dashboard panels."""

from html import escape

import pandas as pd

from .predictions import ALERT_THRESHOLD
from .drivers_data import DRIVER_NAMES, DRIVER_HEADSHOTS, DRIVER_TEAMS, DRIVER_TEAMS_COLOURS

TYRE_CODES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}

def label(value) -> str:
    return "—" if pd.isna(value) else escape(str(value))


def render_header(race: str, lap: int | None, total: int | None) -> str:
    lap_label = f" · Lap {lap}" if lap is not None else ""
    next_to_lap = f" / {total}" if total is not None else ""
    return f"""
      <header class="pit-header">
        <div class="pit-brand"><h1>PIT WALL</h1><span>Pit stop predictions</span></div>
        <div class="pit-context"><span class="pit-pill">Replay</span>
          <span class="pit-stage">{escape(race)}{lap_label}{next_to_lap}</span></div>
      </header>
    """


def render_score(score: tuple[int, int, int, int] | None) -> str:
    detected, stops, false_alerts, judged = score if score is not None else ("—", "—", "—", "—")
    return f"""
      <section class="pit-panel" aria-labelledby="score-title">
        <div class="pit-heading"><h2 id="score-title">Model score</h2><span>Since the start</span></div>
        <div class="pit-score-grid">
          <div class="pit-card"><strong class="pit-score pit-blue">{detected}</strong>
            <div><b>Stops detected</b><small>out of {stops} observed stops</small></div></div>
          <div class="pit-card"><strong class="pit-score pit-amber">{false_alerts}</strong>
            <div><b>False alerts</b><small>out of {judged} evaluated alerts</small></div></div>
          <div class="pit-rules"><h3>Scoring rules</h3>
            <dl>
              <dt>Alert</dt><dd>Pit stop probability of {ALERT_THRESHOLD:.0%} or higher</dd>
              <dt class="pit-blue">Correct prediction</dt><dd>Pit stop within two laps of the alert</dd>
              <dt class="pit-amber">False alert</dt><dd>No pit stop in those two laps</dd>
            </dl>
            <small>{'Observed pit stops are required to calculate the score.' if score is None else
                      'Alerts are evaluated after two laps when the outcome is known.'}</small>
          </div>
        </div>
      </section>
    """


def render_drivers(rows: pd.DataFrame) -> str:
    markup = []
    cutoff = ALERT_THRESHOLD * 100
    for row in rows.itertuples(index=False):
        tyre = TYRE_CODES.get(str(row.compound).upper())
        tyres = (f'<span class="pit-tyre pit-tyre-{tyre}">{tyre}</span>' if tyre
                 else '<span class="pit-tyre-unknown">—</span>')
        if pd.notna(row.lap_number_stint):
            unit = "lap" if row.lap_number_stint == 1 else "laps"
            tyres += f'<span>{label(row.lap_number_stint)} {unit}</span>'
        name = label(row.driver_name) if pd.notna(row.driver_name) else f"Driver #{row.driver_number}"
        alert = pd.notna(row.probability) and row.probability >= ALERT_THRESHOLD
        if pd.isna(row.probability):
            probability = '<span class="pit-unavailable">Unavailable</span>'
        else:
            bar = row.probability * 100
            formatted = f"{bar:.1f}".rstrip("0").rstrip(".")
            badge = '<span class="pit-pill pit-alert">Alert</span>' if alert else ""
            probability = f"""
              <span class="pit-bar" aria-hidden="true" style="--threshold:{cutoff:.0f}%">
                <span class="pit-fill" style="width:{bar:.6f}%"></span>
              </span>
              <strong class="pit-percent">{formatted}%</strong>
              <span class="pit-callout">{badge}</span>
            """
        active = "pit-active" if alert else ""
        markup.append(f"""
          <tr class="{active}">
            <td class="pit-pos">{label(row.position)}</td><td class="pit-id">#{row.driver_number}</td>
            <th scope="row">{name}</th><td><span class="pit-tyres">{tyres}</span></td>
            <td><div class="pit-probability">{probability}</div></td>
          </tr>
        """)
    return f"""
      <section class="pit-panel pit-table-panel" aria-labelledby="probability-title">
        <div class="pit-heading"><h2 id="probability-title">Pit stop probability</h2>
          <span>Updated each lap · Alert threshold {ALERT_THRESHOLD:.0%}</span></div>
        <div class="pit-scroll">
          <table class="pit-table">
            <thead><tr><th scope="col">Pos</th><th scope="col">No.</th><th scope="col">Driver</th>
              <th scope="col">Tyres</th><th scope="col">Pit stop in next 2 laps</th></tr></thead>
            <tbody>{''.join(markup)}</tbody>
          </table>
        </div>
      </section>
    """
