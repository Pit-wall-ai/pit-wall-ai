"""Streamlit dashboard for two-lap pit-stop predictions."""

from html import escape
from pathlib import Path

import streamlit as st

from .predictions import read_predictions, score_at_lap, simulated_predictions
from .view import render_drivers, render_header, render_score


def main():
    st.set_page_config(page_title="Pit Wall AI · Prévisions d’arrêt", layout="wide")
    st.html(f"<style>{Path(__file__).with_name('dashboard.css').read_text(encoding='utf-8')}</style>")
    header = st.empty()

    with st.container(key="pit-settings", horizontal=True, gap="small"):
        with st.popover("Importer un CSV", key="pit-upload"):
            uploaded = st.file_uploader("Fichier CSV de prédictions", type=["csv"])

        if uploaded is None:
            predictions = simulated_predictions()
            source = "Maquette MVP · Données fictives · Pit Wall"
        else:
            try:
                predictions = read_predictions(uploaded.getvalue())
            except ValueError as error:
                source = ""
                predictions = None
                validation_error = str(error)
            else:
                source = f"Source · {uploaded.name}"

        if predictions is not None:
            with st.popover("Réglages du rejeu"):
                session = st.selectbox("Session", sorted(predictions["session_key"].unique()))
                session_predictions = predictions.loc[predictions["session_key"].eq(session)]
                laps = sorted(session_predictions["lap_number"].unique())
                first_lap = laps.index(21) if uploaded is None else 0
                lap = st.selectbox("Tour", laps, index=first_lap, key=f"lap_{session}")

    if predictions is None:
        header.html(render_header("Import CSV", None, None))
        st.error(validation_error)
        st.stop()

    names = session_predictions["race_name"].dropna().unique()
    race = names[0] if len(names) == 1 else f"Session {session}"
    totals = session_predictions["total_laps"].dropna().unique()
    total = int(totals[0]) if len(totals) == 1 and totals[0] >= laps[-1] else None
    header.html(render_header(race, lap, total))

    drivers = session_predictions.loc[session_predictions["lap_number"].eq(lap)]
    drivers = drivers.sort_values(["position", "driver_number"])
    st.html(render_score(score_at_lap(session_predictions, lap)))
    st.html(render_drivers(drivers))
    st.html(f'<p class="pit-source">{escape(source)}</p>')
