"""Streamlit dashboard for resume-job matching insights."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.database import SQLStorage  # noqa: E402


st.set_page_config(page_title="Resume Screening Dashboard", layout="wide")
st.title("Intelligent Resume Screening & Job Matching")

storage = SQLStorage()

@st.cache_data(ttl=30)
def get_job_ids() -> list[str]:
    with storage.connect() as conn:
        rows = conn.execute("SELECT job_id FROM job_descriptions ORDER BY created_at DESC").fetchall()
    return [row[0] for row in rows]

job_ids = get_job_ids()
if not job_ids:
    st.warning("No job runs found in the database. Run the pipeline first.")
    st.stop()

selected_job = st.selectbox("Select Job ID", job_ids)

ranking_df = storage.query_candidate_ranking(selected_job)
skill_df = storage.query_skill_match_matrix(selected_job)
category_df = storage.query_match_category_distribution(selected_job)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Candidate Ranking Table")
    st.dataframe(ranking_df, use_container_width=True)

with col2:
    st.subheader("Match Category Distribution")
    if not category_df.empty:
        fig_bar = px.bar(category_df, x="match_category", y="count", color="match_category")
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No category distribution available.")

st.subheader("Skill Match Heatmap")
if not skill_df.empty:
    pivot = skill_df.pivot(index="candidate_id", columns="skill", values="has_skill").fillna(0)
    fig_heatmap = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={"x": "Required Skill", "y": "Candidate", "color": "Has Skill"},
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
else:
    st.info("No skill overlap data available.")

st.caption("Tip: Use this with hiring-specific filters (role, min score) for recruiter workflows.")
