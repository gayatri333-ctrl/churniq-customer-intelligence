import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gold" / "dashboard"

COLS = ["msno", "churn_90d", "p_churn", "value_if_renewed", "value_at_risk",
        "value_risk_segment", "action", "is_trial", "payment_plan_days",
        "plan_list_price", "is_auto_renew", "days_to_expire", "tenure_days",
        "n_tx_last_90d", "bonus_days", "top_reason", "top_reason_value", "reasons"]


def setup(title):
    st.set_page_config(page_title=f"ChurnIQ - {title}", layout="wide")


@st.cache_data
def load_summary():
    return json.loads((DATA / "summary.json").read_text())


@st.cache_data
def load_customers():
    df = pd.read_parquet(DATA / "customers.parquet", columns=COLS)
    df["is_trial"] = df["is_trial"].astype(bool)
    return df


def get_summary():
    try:
        return load_summary()
    except FileNotFoundError:
        st.error("Dashboard data not found. Run: python -m src.pipeline.build_dashboard_data")
        st.stop()


def get_customers():
    try:
        return load_customers()
    except FileNotFoundError:
        st.error("Dashboard data not found. Run: python -m src.pipeline.build_dashboard_data")
        st.stop()


def sidebar_note(S):
    st.sidebar.caption(f"Snapshot: {S['snapshot']}")
    st.sidebar.caption(S["caveat"])


def money(x):
    return f"{x:,.0f}"