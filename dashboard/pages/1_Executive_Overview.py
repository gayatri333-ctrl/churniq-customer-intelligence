import pandas as pd
import plotly.express as px
import streamlit as st

from common import get_summary, money, setup, sidebar_note

setup("Executive Overview")
S = get_summary()
sidebar_note(S)

st.title("Executive Overview")
st.caption(f"Subscribers due to renew within 90 days of {S['snapshot']}. Actual outcomes are known.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Subscribers due to renew", f"{S['users']:,}")
c2.metric("Predicted 90-day churn", f"{S['mean_predicted_churn']:.1%}")
c3.metric("Actual 90-day churn", f"{S['actual_churn']:.1%}")
c4.metric("Renewal value at risk", money(S["total_value_at_risk"]),
          help="Currency units, 12-month horizon, 10% annual discount assumed. "
               "An estimate, not a forecast. Free trials are excluded.")

st.subheader("Value and risk segments")
seg = pd.DataFrame(S["segments"]).T.reset_index().rename(columns={"index": "segment"})
seg["share of value at risk (%)"] = 100 * seg["value_at_risk"] / seg["value_at_risk"].sum()
seg_show = seg.rename(columns={"mean_p": "predicted churn", "actual": "actual churn",
                               "value_at_risk": "value at risk"})
st.dataframe(
    seg_show[["segment", "users", "predicted churn", "actual churn",
              "value at risk", "share of value at risk (%)"]],
    hide_index=True,
    column_config={
        "users": st.column_config.NumberColumn(format="%d"),
        "predicted churn": st.column_config.NumberColumn(format="%.3f"),
        "actual churn": st.column_config.NumberColumn(format="%.3f"),
        "value at risk": st.column_config.NumberColumn(format="%d"),
        "share of value at risk (%)": st.column_config.NumberColumn(format="%.1f"),
    },
)
plot = seg[seg["value_at_risk"] > 0]
st.plotly_chart(px.bar(plot, x="segment", y="value_at_risk", title="Value at risk by segment"))
st.info(
    f"Free-trial users ({S['trial_users']:,}) churn at {S['trial_actual_churn']:.1%} and have no modelled "
    "renewal value, so they are excluded from value at risk. They are about half of this month's "
    "churners, which flatters any overall accuracy figure."
)

st.subheader("Recommended action groups")
act = pd.DataFrame(S["actions"]).T.reset_index().rename(
    columns={"index": "action", "observed_churn": "observed churn", "value_at_risk": "value at risk"})
st.dataframe(
    act[["action", "users", "observed churn", "value at risk"]],
    hide_index=True,
    column_config={
        "users": st.column_config.NumberColumn(format="%d"),
        "observed churn": st.column_config.NumberColumn(format="%.3f"),
        "value at risk": st.column_config.NumberColumn(format="%d"),
    },
)
st.caption("Observed churn shows how risky each group is. It is not evidence that the action works.")