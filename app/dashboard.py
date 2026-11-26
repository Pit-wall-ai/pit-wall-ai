"""Pit Wall dashboard, placeholder version.

Proves the platform (issue #26): served over HTTPS behind a password, reads S3 with the
instance's IAM role, no AWS key anywhere. The real dashboard (task D1) replaces it.
"""
import os

import boto3
import streamlit as st

BUCKET = os.environ["PITWALL_S3_BUCKET"] 

st.set_page_config(page_title="Pit Wall AI")
st.title("Pit Wall AI")
st.caption("Placeholder: the deployment works. The race dashboard comes next.")

@st.cache_data(ttl=300)  # asks S3 at most every 5 minutes
def races_in_bronze(season: str) -> list[str]:
    """Names of the race folders stored in bronze for one season."""
    answer = boto3.client("s3").list_objects_v2(
        Bucket=BUCKET, Prefix=f"bronze/openf1/{season}/", Delimiter="/"
    )
    return [p["Prefix"].split("/")[-2] for p in answer.get("CommonPrefixes", [])]

races = races_in_bronze("2026")
st.metric("2026 races in the bronze layer", len(races))
st.write(races)