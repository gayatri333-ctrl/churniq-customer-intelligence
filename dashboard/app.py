import streamlit as st

from common import get_summary, setup, sidebar_note

setup("Home")
S = get_summary()
sidebar_note(S)

st.title("ChurnIQ: customer intelligence for a subscription business")
st.write(
    "Survival analysis, a 90-day churn model, a renewal-value estimate and rule-based "
    "retention actions, built on the public KKBox music-streaming data (2015 to March 2017)."
)
st.subheader("How to read this dashboard")
st.markdown(
    f"""
- The scores are **out-of-time**: the model was trained on earlier months and applied to subscribers
  due to renew after **{S['snapshot']}**. Real outcomes are known, so predictions can be checked.
- It is a **static analysis of one snapshot**, not a live system.
- **Free-trial users** churn at about {S['trial_actual_churn']:.0%} and have no modelled renewal value,
  so they are shown separately.
- Money figures are **estimates of renewal value** in the data's own currency units. They are not forecasts.
- Suggested actions are **rules**. Nothing here shows that an action reduces churn; that needs a randomised test.
- The data has billing and subscription signals only: no support tickets, payment failures or usable usage logs.
"""
)
st.info("Use the pages in the sidebar. Executive Overview and Customer 360 are built; the others are in progress.")