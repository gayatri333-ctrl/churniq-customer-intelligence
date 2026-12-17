import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gold" / "dashboard"
REPORTS = ROOT / "reports"

NAVY, BLUE, TEAL, AMBER, RED, GREY = "#0B3C5D", "#1D70B8", "#2A9D8F", "#E9A23B", "#C8553D", "#6B7C93"
SEGMENT_COLORS = {
    "High value, high risk": RED,
    "Low value, high risk": AMBER,
    "High value, low risk": TEAL,
    "Low value, low risk": GREY,
    "Free-trial (value not modelled)": NAVY,
}

pio.templates["churniq"] = go.layout.Template(layout=dict(
    font=dict(family="Source Sans Pro, Arial, sans-serif", size=14, color="#1B2733"),
    colorway=[BLUE, TEAL, AMBER, RED, NAVY, GREY],
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#E6EBF1", zerolinecolor="#E6EBF1"),
    yaxis=dict(gridcolor="#E6EBF1", zerolinecolor="#E6EBF1"),
    margin=dict(l=10, r=10, t=50, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
))
pio.templates.default = "plotly_white+churniq"

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1300px;}
h1, h2, h3 {color: #0B3C5D;}
.kpi {background:#F3F6FA; border:1px solid #E1E8F0; border-left:5px solid #1D70B8;
      border-radius:8px; padding:14px 16px; margin-bottom:8px;}
.kpi .label {color:#5B6B7C; font-size:0.85rem; margin-bottom:2px;}
.kpi .value {color:#0B3C5D; font-size:1.7rem; font-weight:700; line-height:1.2;}
.kpi .sub {color:#6B7C93; font-size:0.8rem; margin-top:2px;}
.kpi.red {border-left-color:#C8553D;}
.kpi.teal {border-left-color:#2A9D8F;}
.kpi.amber {border-left-color:#E9A23B;}
.kpi.grey {border-left-color:#9AA8B8;}
</style>
"""

BASE_COLS = ["msno", "churn_90d", "p_churn", "value_if_renewed", "value_at_risk",
             "value_risk_segment", "action", "is_trial", "is_auto_renew",
             "payment_plan_days", "plan_list_price", "days_to_expire", "tenure_days",
             "n_tx_last_90d", "bonus_days", "top_reason"]


def setup(title):
    st.set_page_config(page_title=f"ChurnIQ - {title}", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def load_summary():
    return json.loads((DATA / "summary.json").read_text())


@st.cache_resource
def load_customers():
    # shared, read-only: pages must filter or copy, never modify in place
    df = pd.read_parquet(DATA / "customers.parquet", columns=BASE_COLS)
    df["is_trial"] = df["is_trial"].astype(bool)
    for c in ("action", "value_risk_segment"):
        df[c] = df[c].astype("category")
    return df


@st.cache_resource
def load_reasons():
    r = pd.read_parquet(DATA / "customers.parquet", columns=["msno", "reasons"])
    return r.dropna(subset=["reasons"]).set_index("msno")["reasons"]


def _need_data():
    st.error("Dashboard data not found. Run: python -m src.pipeline.build_dashboard_data")
    st.stop()


def get_summary():
    try:
        return load_summary()
    except FileNotFoundError:
        _need_data()


def get_customers():
    try:
        return load_customers()
    except FileNotFoundError:
        _need_data()


def get_reasons():
    try:
        return load_reasons()
    except FileNotFoundError:
        _need_data()


def sidebar_note(S):
    st.sidebar.divider()
    st.sidebar.caption(f"Snapshot: {S['snapshot']}")
    st.sidebar.caption(S["caveat"])


def kpi(col, label, value, sub="", color="blue"):
    col.markdown(
        f'<div class="kpi {color}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def show(fig, **kw):
    st.plotly_chart(fig, theme=None, **kw)


def money(x):
    return f"{x:,.0f}"