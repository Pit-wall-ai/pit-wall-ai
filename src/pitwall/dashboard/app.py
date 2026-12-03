"""Streamlit dashboard for two-lap pit-stop predictions."""

import os
from html import escape
from pathlib import Path

import httpx
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from .model_replay import load_replay_inputs, replay_prediction_frame, request_lap
from .predictions import HORIZON, score_at_lap, simulated_predictions
from .view import render_drivers, render_header, render_lap, render_score, render_track_status, render_weather

FAVICON_PATH = Path(__file__).with_name("pitwall_favicon.jpeg")

st.set_page_config(
    page_title="PIT WALL AI",
    page_icon=str(FAVICON_PATH),
    layout="wide",
)



DEFAULT_REPLAY_SESSION_KEY = 11428

SESSION_NAMES: dict[int, str] = {
    11234: "Australian GP",
    11245: "Chinese GP",
    11253: "Japanese GP",
    11280: "Miami GP",
    11291: "Canadian GP",
    11299: "Monaco GP",
    11307: "Barcelona GP",
    11315: "Austrian GP",
    11326: "British GP",
    11334: "Belgian GP",
    11342: "Hungarian GP",
    11353: "Dutch GP",
    11361: "Italian GP",
    11369: "Spanish GP",
    11377: "Azerbaijan GP",
    11388: "Singapore GP",
    11396: "United States GP",
    11404: "Mexico City GP",
    11412: "São Paulo GP",
    11420: "Las Vegas GP",
    11428: "Qatar GP",
    11731: "Bahrain GP",
}


@st.cache_data(ttl=300)
def _load_replay(season, bucket, gold_csv, silver_csv):
    return load_replay_inputs(season, bucket=bucket, gold_csv=gold_csv, silver_csv=silver_csv)


def _pause_replay():
    st.session_state["replay_playing"] = False


def _change_session():
    st.session_state.pop("replay_cursor", None)
    st.session_state["replay_playing"] = True


def _session_label(session_key: int) -> str:
    """Return a clean Grand Prix label with holdout/trained status."""
    name = SESSION_NAMES.get(int(session_key), f"Session {session_key}")
    tag = "Holdout" if int(session_key) == DEFAULT_REPLAY_SESSION_KEY else "Trained"
    return f"{name} ({tag})"


def _seek_lap(lap_key, displayed_lap, widget_key):
    if st.session_state.get("replay_cursor") != (lap_key, displayed_lap):
        return
    _pause_replay()
    st.session_state["replay_cursor"] = lap_key, st.session_state[widget_key]


def _toggle_replay(lap_key, restart_lap):
    if st.session_state.get("replay_playing", True):
        _pause_replay()
        return
    if restart_lap is not None:
        st.session_state["replay_cursor"] = lap_key, restart_lap
    st.session_state["replay_playing"] = True


def _playback_interval():
    if st.session_state.get("replay_playing", True):
        return st.session_state.get("replay_interval", 1)
    return None


def main():
    st.set_page_config(page_title="Pit Wall AI · Pit stop predictions", layout="wide")
    st.html(f"<style>{Path(__file__).with_name('dashboard.css').read_text(encoding='utf-8')}</style>")
    interval = _playback_interval()
    initial_render = True

    @st.fragment(run_every=interval)
    def replay():
        nonlocal initial_render
        if _playback_interval() != interval:
            st.rerun()
        # The initial render displays the selected lap before the first timer tick.
        advance = interval is not None and not initial_render
        initial_render = False
        _render_replay(advance)

    replay()


def _render_replay(advance):
    api_url = os.environ.get("PITWALL_PREDICTION_URL")
    predictions = None
    snapshot = None
    sessions = [DEFAULT_REPLAY_SESSION_KEY]

    if api_url:
        try:
            season = int(os.environ.get("PITWALL_REPLAY_SEASON", "2026"))
            predictions, snapshot = _load_replay(
                season, os.environ.get("PITWALL_S3_BUCKET"),
                os.environ.get("PITWALL_GOLD_CSV"), os.environ.get("PITWALL_SILVER_CSV"),
            )
            if "race_date" in predictions.columns:
                ordered = (
                    predictions[["session_key", "race_date"]]
                    .drop_duplicates()
                    .sort_values(["race_date", "session_key"])["session_key"]
                    .astype(int)
                    .tolist()
                )
            else:
                ordered = sorted(int(s) for s in predictions["session_key"].unique())
            other_sessions = [s for s in ordered if s != DEFAULT_REPLAY_SESSION_KEY]
            sessions = ([DEFAULT_REPLAY_SESSION_KEY] if DEFAULT_REPLAY_SESSION_KEY in ordered else []) + other_sessions
            if not sessions:
                sessions = [DEFAULT_REPLAY_SESSION_KEY]
        except (BotoCoreError, ClientError, KeyError, OSError, ValueError) as error:
            _pause_replay()
            with st.container(key="pit-header"):
                st.html(render_header(), width="content")
            st.error(str(error))
            return

    with st.container(key="pit-header"):
        st.html(render_header(), width="content")
        # Keep the header slots in the layout while the prediction request runs.
        lap_display = st.container(key="pit-lap-display", width="content")
        controls = st.container(key="pit-controls", horizontal=True, vertical_alignment="bottom", width="content")
        with controls:
            session_key = st.selectbox(
                "Session",
                sessions,
                format_func=_session_label,
                key="pit-session",
                on_change=_change_session,
                width=235,
            )

    if api_url:
        session_predictions = predictions.loc[predictions["session_key"].eq(session_key)]
        if session_predictions.empty:
            _pause_replay()
            label = SESSION_NAMES.get(int(session_key), f"session {session_key}")
            st.error(f"No Gold data for {label} in {season}.")
            return
        lap_key = f"lap_model_{session_key}"
    else:
        session_predictions = simulated_predictions()
        source = "Simulated data"
        lap_key = "lap_demo"

    laps = sorted(session_predictions["lap_number"].unique())
    cursor_key, lap = st.session_state.get("replay_cursor", (None, None))
    if cursor_key != lap_key or lap not in laps:
        lap = laps[0]
    elif advance and lap != laps[-1]:
        lap = laps[laps.index(lap) + 1]
    st.session_state["replay_cursor"] = lap_key, lap

    restart_lap = laps[0] if lap == laps[-1] else None
    if restart_lap is not None and st.session_state.get("replay_playing", True):
        _pause_replay()
        st.rerun()

    with controls:
        # A fresh widget shows each automatic lap without triggering a manual seek.
        widget_key = f"{lap_key}_{lap}"
        st.selectbox(
            "Lap", laps, index=laps.index(lap), key=widget_key,
            on_change=_seek_lap, args=(lap_key, lap, widget_key), width=76,
        )
        st.selectbox("Seconds per lap", (1, 2, 3, 5, 10), key="replay_interval", width=120)
        playback_button = st.container(key="pit-playback-slot", width=76)

    score_ready = True
    prediction_error = None
    if api_url:
        current = session_predictions.loc[session_predictions["lap_number"].eq(lap)]
        try:
            reply = request_lap(api_url, session_key, lap, current)
            replay_key = (snapshot, session_key, reply.model_name, reply.model_version)
            previous_key, probabilities = st.session_state.get("model_replay", (None, {}))
            if previous_key != replay_key:
                probabilities = {}
            probabilities.update({(item.lap_number, item.driver_number): item.probability for item in reply.predictions})
            session_predictions = replay_prediction_frame(session_predictions, probabilities)
            st.session_state["model_replay"] = replay_key, probabilities
        except (httpx.HTTPError, ValueError) as error:
            _pause_replay()
            prediction_error = error
        else:
            split_tag = "holdout" if session_key == DEFAULT_REPLAY_SESSION_KEY else "in-sample · seen during training"
            source = f"Model · {reply.model_name} · version {reply.model_version} ({split_tag})"
            visited = {seen_lap for seen_lap, _ in probabilities}
            score_ready = all(earlier in visited for earlier in laps if earlier <= lap - HORIZON)

    playing = st.session_state.get("replay_playing", True)
    playback_button.button(
        "Pause" if playing else "Replay",
        key="pit-playback",
        on_click=_toggle_replay,
        args=(lap_key, restart_lap),
        disabled=len(laps) < 2,
    )
    if prediction_error is not None:
        lap_display.html(render_lap(lap, None), width="content")
        st.error(f"Could not load predictions. {prediction_error}")
        return

    totals = session_predictions["total_laps"].dropna().unique()
    total = int(totals[0]) if len(totals) == 1 and totals[0] >= laps[-1] else None

    drivers = session_predictions.loc[session_predictions["lap_number"].eq(lap)]
    drivers = drivers.sort_values(["position", "driver_number"])

    def _first_valid(col: str):
        if col not in drivers.columns:
            return None
        valid = drivers[col].dropna()
        return valid.iloc[0] if not valid.empty else None

    track_status = _first_valid("track_status")
    rainfall = _first_valid("rainfall")
    track_temp = _first_valid("track_temperature")
    air_temp = _first_valid("air_temperature")

    lap_display.html(
        f'<div class="pit-lap-header">'
        f"{render_lap(lap, total)}"
        f'<div class="pit-status-badges">'
        f"{render_track_status(track_status)}"
        f"{render_weather(rainfall, track_temp, air_temp)}"
        f"</div>"
        f"</div>",
        width="content",
    )

    if score_ready:
        st.html(render_score(score_at_lap(session_predictions, lap)))
    else:
        st.info("For a complete replay score, select the first lap and press Replay.")
    st.html(render_drivers(drivers))
    st.html(f'<p class="pit-source">{escape(source)}</p>')
