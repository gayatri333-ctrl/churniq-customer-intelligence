import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import ROOT, get_summary, setup, sidebar_note

setup("Survival Analytics")
S = get_summary()
sidebar_note(S)
R = ROOT / "reports"

needed = ["km_curves.csv", "km_summary.csv", "cox_hazard_ratios.csv",
          "cox_hazard_ratios_by_window.csv"]
missing = [n for n in needed if not (R / n).exists()]
if missing:
    st.error(f"Missing files in reports/: {missing}. Run: python -m src.survival.export_km_curves")
    st.stop()

curves = pd.read_csv(R / "km_curves.csv")
summ = pd.read_csv(R / "km_summary.csv")
total = int(summ.loc[summ["kind"] == "All new subscribers", "users"].iloc[0])

st.title("Survival Analytics")
st.caption(f"Kaplan-Meier survival of the first subscription for {total:,} new subscribers "
           "(first subscription on or after 1 Feb 2015). Day 0 is the start of that subscription.")

kind = st.radio("Compare by", curves["kind"].unique().tolist(), horizontal=True)
sub = curves[curves["kind"] == kind]
fig = px.line(sub, x="day", y="survival", color="group",
              labels={"day": "Days since first subscription",
                      "survival": "Share still subscribed", "group": ""})
fig.update_yaxes(range=[0, 1], tickformat=".0%")
st.plotly_chart(fig)

tbl = summ[summ["kind"] == kind].drop(columns="kind").copy()
tbl["median_days"] = tbl["median_days"].replace([np.inf, -np.inf], np.nan)
cfg = {c: st.column_config.NumberColumn(format="%.3f") for c in tbl.columns if c.startswith("S(")}
cfg["users"] = st.column_config.NumberColumn(format="%d")
cfg["median_days"] = st.column_config.NumberColumn("median days", format="%.0f")
st.dataframe(tbl, hide_index=True, column_config=cfg)
st.caption("S(30) is the share still subscribed after 30 days, and so on. A blank median means "
           "fewer than half of the group had left by the end of follow-up.")

st.info(
    "How to read these curves. Duration runs from the start of the first subscription to its final "
    "expiry date, and it counts as ended if the user did not renew within 30 days after that date. "
    "A 7-day plan cannot last longer than 7 days without a renewal, so the plan-length curves are "
    "partly built in and are not a finding about the plans. Subscribers whose first subscription "
    "started before Feb 2015 are excluded because their true start date is unknown."
)

st.subheader("What is associated with leaving sooner")


def label(c):
    if c.startswith("pay_"):
        v = c[4:]
        name = "Other payment methods" if v == "other" else f"Payment method {v}"
        return name + " (vs most common method)"
    return {"is_auto_renew": "Auto-renew on",
            "has_discount": "First payment below list price",
            "zero_paid": "First payment was zero",
            "has_profile": "Has member profile"}.get(c, c)


def pattern(row):
    v = row.to_numpy(dtype=float)
    if (v < 1).all():
        return "below 1 in every window"
    if (v > 1).all():
        return "above 1 in every window"
    return "changes direction"


win = pd.read_csv(R / "cox_hazard_ratios_by_window.csv", index_col=0)
win_cols = list(win.columns)
win["pattern"] = win[win_cols].apply(pattern, axis=1)
win.index = [label(i) for i in win.index]
win.index.name = "factor"
st.dataframe(win.reset_index(), hide_index=True,
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in win_cols})
st.caption(
    "Hazard ratios from Cox models fitted separately for each time window, stratified by plan length. "
    "Below 1 means a lower churn rate at any moment, above 1 a higher one. Each window includes only "
    "users still subscribed at its start. These are associations, not causal effects. Factors whose "
    "direction changes between windows are not reported as findings."
)
st.markdown(
    "**Auto-renew is the one friction candidate where Cox (below 1 in every window), Kaplan-Meier and "
    "SHAP all agree.**"
)

with st.expander("Single Cox model (time-averaged; the proportional-hazards assumption was violated)"):
    one = pd.read_csv(R / "cox_hazard_ratios.csv", index_col=0)
    one.index = [label(i) for i in one.index]
    one.index.name = "factor"
    st.dataframe(one[["hazard_ratio", "ci_low", "ci_high"]].reset_index(), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                for c in ["hazard_ratio", "ci_low", "ci_high"]})
    st.caption("The proportional-hazards test failed for most variables, so each number here is an "
               "average over time. Use the windowed table above.")