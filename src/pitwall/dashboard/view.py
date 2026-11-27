"""HTML rendering for the dashboard panels."""

from html import escape

import pandas as pd

from .predictions import ALERT_THRESHOLD


TYRE_CODES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}


def label(value) -> str:
    return "—" if pd.isna(value) else escape(str(value))


def render_header(race: str, lap: int | None, total: int | None) -> str:
    lap_label = f" · Tour {lap}" if lap is not None else ""
    next_to_lap = f" / {total}" if total is not None else ""
    return f"""
      <header class="pit-header">
        <div class="pit-brand"><h1>PIT WALL</h1><span>Prédiction des arrêts aux stands</span></div>
        <div class="pit-context"><span class="pit-pill">Rejeu</span>
          <span class="pit-stage">{escape(race)}{lap_label}{next_to_lap}</span></div>
      </header>
    """


def render_score(score: tuple[int, int, int, int] | None) -> str:
    detected, stops, false_alerts, judged = score if score is not None else ("—", "—", "—", "—")
    return f"""
      <section class="pit-panel" aria-labelledby="score-title">
        <div class="pit-heading"><h2 id="score-title">Score du modèle</h2><span>Depuis le départ</span></div>
        <div class="pit-score-grid">
          <div class="pit-card"><strong class="pit-score pit-blue">{detected}</strong>
            <div><b>bonnes prédictions</b><small>sur {stops} arrêts</small></div></div>
          <div class="pit-card"><strong class="pit-score pit-amber">{false_alerts}</strong>
            <div><b>fausses alertes</b><small>sur {judged} alertes jugées</small></div></div>
          <div class="pit-rules"><h3>Comment on compte</h3>
            <dl>
              <dt>Alerte</dt><dd>probabilité d’arrêt de {ALERT_THRESHOLD:.0%} ou plus</dd>
              <dt class="pit-blue">Bonne prédiction</dt><dd>arrêt dans les 2 tours qui suivent l’alerte</dd>
              <dt class="pit-amber">Fausse alerte</dt><dd>pas d’arrêt dans ces 2 tours</dd>
            </dl>
            <small>{'Les arrêts observés sont nécessaires pour calculer le score.' if score is None else
                      'Une alerte en cours est jugée après deux tours si son issue est connue.'}</small>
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
            tyres += f'<span>{label(row.lap_number_stint)} tours</span>'
        name = label(row.driver_name) if pd.notna(row.driver_name) else f"Pilote #{row.driver_number}"
        alert = pd.notna(row.probability) and row.probability >= ALERT_THRESHOLD
        if pd.isna(row.probability):
            probability = '<span class="pit-unavailable">Indisponible</span>'
        else:
            bar = row.probability * 100
            formatted = f"{bar:.1f}".rstrip("0").rstrip(".").replace(".", ",")
            badge = '<span class="pit-pill pit-alert">Alerte</span>' if alert else ""
            probability = f"""
              <span class="pit-bar" aria-hidden="true" style="--threshold:{cutoff:.0f}%">
                <span class="pit-fill" style="width:{bar:.6f}%"></span>
              </span>
              <strong class="pit-percent">{formatted} %</strong>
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
        <div class="pit-heading"><h2 id="probability-title">Probabilité d’arrêt</h2>
          <span>Mise à jour à chaque tour · Seuil d’alerte {ALERT_THRESHOLD:.0%}</span></div>
        <div class="pit-scroll">
          <table class="pit-table">
            <thead><tr><th scope="col">Pos</th><th scope="col">N°</th><th scope="col">Pilote</th>
              <th scope="col">Pneus</th><th scope="col">Arrêt d’ici 2 tours</th></tr></thead>
            <tbody>{''.join(markup)}</tbody>
          </table>
        </div>
      </section>
    """
