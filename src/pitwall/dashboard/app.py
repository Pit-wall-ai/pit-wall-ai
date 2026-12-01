"""Streamlit dashboard for two-lap pit-stop predictions."""

import os
from html import escape
from pathlib import Path

import httpx
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from .model_replay import load_replay_inputs, replay_prediction_frame, request_lap
from .predictions import HORIZON, read_predictions, score_at_lap, simulated_predictions
from .view import render_drivers, render_header, render_score


@st.cache_data(ttl=300)
def _load_replay(season, bucket, gold_csv, silver_csv):
    return load_replay_inputs(season, bucket=bucket, gold_csv=gold_csv, silver_csv=silver_csv)


def main():
    st.set_page_config(page_title="Pit Wall AI · Pit stop predictions", layout="wide")
    st.html(f"<style>{Path(__file__).with_name('dashboard.css').read_text(encoding='utf-8')}</style>")
    header = st.empty()
    api_url = os.environ.get("PITWALL_PREDICTION_URL")

    with st.container(key="pit-settings", horizontal=True, gap="small"):
        with st.popover("Import CSV", key="pit-upload"):
            uploaded = st.file_uploader("Prediction CSV", type=["csv"])

        with st.popover("Replay settings"):
            use_model = bool(api_url) and uploaded is None and st.checkbox("Use model predictions")
            try:
                if use_model:
                    season = int(os.environ.get("PITWALL_REPLAY_SEASON", "2026"))
                    predictions, snapshot = _load_replay(
                        season, os.environ.get("PITWALL_S3_BUCKET"),
                        os.environ.get("PITWALL_GOLD_CSV"), os.environ.get("PITWALL_SILVER_CSV"),
                    )
                elif uploaded is not None:
                    predictions = read_predictions(uploaded.getvalue())
                    source = f"Source · {uploaded.name}"
                else:
                    predictions = simulated_predictions()
                    source = "Simulated data"
            except (BotoCoreError, ClientError, KeyError, OSError, ValueError) as error:
                header.html(render_header("Model replay" if use_model else "Import CSV", None, None))
                st.error(str(error))
                return

            session = st.selectbox("Session", sorted(predictions["session_key"].unique()))
            session_predictions = predictions.loc[predictions["session_key"].eq(session)]
            laps = sorted(session_predictions["lap_number"].unique())
            first_lap = laps.index(21) if uploaded is None and not use_model else 0
            lap = st.selectbox("Lap", laps, index=first_lap, key=f"lap_{session}")

    score_ready = True
    if use_model:
        current = session_predictions.loc[session_predictions["lap_number"].eq(lap)]
        try:
            reply = request_lap(api_url, session, lap, current)
            replay_key = (snapshot, session, reply.model_name, reply.model_version)
            previous_key, probabilities = st.session_state.get("model_replay", (None, {}))
            if previous_key != replay_key:
                probabilities = {}
            probabilities.update({(item.lap_number, item.driver_number): item.probability for item in reply.predictions})
            session_predictions = replay_prediction_frame(session_predictions, probabilities)
            st.session_state["model_replay"] = replay_key, probabilities
        except (httpx.HTTPError, ValueError) as error:
            header.html(render_header(f"Session {session}", lap, None))
            st.error(f"Could not load predictions. {error}")
            return
        source = f"Model · {reply.model_name} · version {reply.model_version}"
        visited = {seen_lap for seen_lap, _ in probabilities}
        score_ready = all(earlier in visited for earlier in laps if earlier <= lap - HORIZON)

    names = session_predictions["race_name"].dropna().unique()
    race = names[0] if len(names) == 1 else f"Session {session}"
    totals = session_predictions["total_laps"].dropna().unique()
    total = int(totals[0]) if len(totals) == 1 and totals[0] >= laps[-1] else None
    header.html(render_header(race, lap, total))

    drivers = session_predictions.loc[session_predictions["lap_number"].eq(lap)]
    drivers = drivers.sort_values(["position", "driver_number"])
    if score_ready:
        st.html(render_score(score_at_lap(session_predictions, lap)))
    else:
        st.info("View the earlier laps to complete the replay score.")
    st.html(render_drivers(drivers))
    st.html(f'<p class="pit-source">{escape(source)}</p>')
