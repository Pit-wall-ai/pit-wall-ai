"""HTML rendering for the dashboard panels."""

from base64 import b64encode
from html import escape
from pathlib import Path

import pandas as pd

from .predictions import ALERT_THRESHOLD
from .drivers_data import DRIVER_NAMES, DRIVER_HEADSHOTS, DRIVER_TEAMS, DRIVER_TEAMS_COLOURS

LOGO_JPEG = b64encode(Path(__file__).with_name("pitwall_logo.jpeg").read_bytes()).decode("ascii")

TYRE_CODES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}

TRACK_STATUS_MAP: dict[str, tuple[str, str]] = {
    "GREEN": ("Track Clear", "green"),
    "YELLOW": ("Yellow Flag", "yellow"),
    "VSC": ("Virtual Safety Car", "sc"),
    "SC": ("Safety Car", "sc"),
    "RED": ("Red Flag", "red"),
}


def label(value) -> str:
    return "—" if pd.isna(value) else escape(str(value))


def team_info(driver_number: int) -> tuple[str | None, str | None]:
    """Return (team_name, css_hex_color) for a driver, or (None, None) if unknown."""
    team = DRIVER_TEAMS.get(driver_number)
    raw = DRIVER_TEAMS_COLOURS.get(driver_number)
    if not raw:
        return team, None
    color = str(raw).strip()
    return team, (color if color.startswith("#") else f"#{color}")


def render_driver_cell(driver_number: int) -> str:
    """Render the driver's square headshot, name, and team label colored by team."""
    name = DRIVER_NAMES.get(driver_number, "The STIG")
    safe_name = escape(name)
    team, color = team_info(driver_number)
    safe_color = escape(color, quote=True) if color else None
    border_style = f' style="border-left-color:{safe_color}"' if safe_color else ""

    image_url = DRIVER_HEADSHOTS.get(driver_number)
    if image_url:
        avatar = (
            f'<img class="pit-headshot"{border_style} src="{escape(image_url, quote=True)}" '
            f'alt="" loading="lazy" onerror="this.style.display=\'none\'">'
        )
    else:
        initials = "".join(part[0] for part in name.split()[:2]).upper() or "?"
        avatar = (
            f'<span class="pit-headshot pit-headshot-fallback"{border_style} '
            f'aria-hidden="true">{escape(initials)}</span>'
        )

    team_badge = ""
    if team:
        text_style = f' style="color:{safe_color}"' if safe_color else ""
        team_badge = f'<span class="pit-team"{text_style}>{escape(team)}</span>'

    return (
        f'<div class="pit-driver">{avatar}'
        f'<span class="pit-driver-meta"><span class="pit-driver-name">{safe_name}</span>{team_badge}</span>'
        f'</div>'
    )


def render_header() -> str:
    return f"""
      <header class="pit-header">
        <div class="pit-brand">
          <h1><img class="pit-logo" src="data:image/jpeg;base64,{LOGO_JPEG}" alt="Pit Wall"></h1>
          <span>Pit stop predictions</span>
        </div>
      </header>
    """


def render_lap(lap: int, total: int | None) -> str:
    total_label = f' / <span class="pit-lap-total">{total}</span>' if total is not None else ""
    return f'<span class="pit-stage">Lap <strong class="pit-lap-current">{lap}</strong>{total_label}</span>'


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

def render_race_conditions(status, rainfall, track_temp=None, air_temp=None) -> str:
    """Render track status and weather stacked vertically in a fixed-footprint box."""
    track_badge = render_track_status(status) or (
        '<span class="pit-track-status pit-track-empty" aria-hidden="true"></span>'
    )
    weather_badge = render_weather(rainfall, track_temp=track_temp, air_temp=air_temp) or (
        '<span class="pit-weather pit-weather-empty" aria-hidden="true"></span>'
    )
    return (
        '<div class="pit-conditions-stack">'
        f"{track_badge}"
        f"{weather_badge}"
        "</div>"
    )

def render_track_status(status) -> str:
    """Render a race-control badge for the current lap's Gold track_status."""
    if status is None or pd.isna(status):
        return ""
    code = str(status).strip().upper()
    label_text, tone = TRACK_STATUS_MAP.get(code, (code, "neutral"))
    return (
        f'<span class="pit-track-status pit-track-{escape(tone)}">'
        f'<span class="pit-track-dot" aria-hidden="true"></span>'
        f"{escape(label_text)}"
        f"</span>"
    )

def render_drivers(rows: pd.DataFrame) -> str:
    markup = []
    cutoff = ALERT_THRESHOLD * 100
    for row in rows.itertuples(index=False):
        driver_num = int(row.driver_number)
        tyre = TYRE_CODES.get(str(row.compound).upper())
        tyres = (f'<span class="pit-tyre pit-tyre-{tyre}">{tyre}</span>' if tyre
                 else '<span class="pit-tyre-unknown">—</span>')
        if pd.notna(row.lap_number_stint):
            unit = "lap" if row.lap_number_stint == 1 else "laps"
            tyres += f'<span>{label(row.lap_number_stint)} {unit}</span>'
        driver_cell = render_driver_cell(driver_num)

        pitting_now = bool(getattr(row, "is_pit_lap", False)) if pd.notna(getattr(row, "is_pit_lap", None)) else False
        alert = (not pitting_now) and pd.notna(row.probability) and row.probability >= ALERT_THRESHOLD

        if pd.isna(row.probability):
            probability = '<span class="pit-unavailable">Unavailable</span>'
        else:
            bar = row.probability * 100
            formatted = f"{bar:.1f}".rstrip("0").rstrip(".")
            if pitting_now:
                badge = '<span class="pit-pill pit-in-pit">In pit</span>'
            elif alert:
                badge = '<span class="pit-pill pit-alert">Alert</span>'
            else:
                badge = ""
            probability = f"""
              <span class="pit-bar" aria-hidden="true" style="--threshold:{cutoff:.0f}%">
                <span class="pit-fill" style="width:{bar:.6f}%"></span>
              </span>
              <strong class="pit-percent">{formatted}%</strong>
              <span class="pit-callout">{badge}</span>
            """

        row_class = "pit-pitting" if pitting_now else ("pit-active" if alert else "")
        markup.append(f"""
          <tr class="{row_class}">
            <td class="pit-pos">{label(row.position)}</td><td class="pit-id">#{driver_num}</td>
            <th scope="row">{driver_cell}</th><td><span class="pit-tyres">{tyres}</span></td>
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

def render_weather(rainfall, track_temp=None, air_temp=None) -> str:
    """Render a compact weather badge (Dry/Rain + track/air temperatures) for the current lap."""
    has_rain = rainfall is not None and not pd.isna(rainfall)
    has_track = track_temp is not None and not pd.isna(track_temp)
    has_air = air_temp is not None and not pd.isna(air_temp)

    if not (has_rain or has_track or has_air):
        return ""

    is_raining = bool(rainfall) if has_rain else False
    tone = "rain" if is_raining else "dry"
    parts: list[str] = []

    if has_rain:
        parts.append("Rain" if is_raining else "Dry")
    if has_track:
        parts.append(f"Track {float(track_temp):.0f}°C")
    if has_air:
        parts.append(f"Air {float(air_temp):.0f}°C")

    return (
        f'<span class="pit-weather pit-weather-{escape(tone)}">'
        f'<span class="pit-weather-dot" aria-hidden="true"></span>'
        f"{escape(' · '.join(parts))}"
        f"</span>"
    )
