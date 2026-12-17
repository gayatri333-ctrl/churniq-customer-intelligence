import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import ROOT, get_summary, setup, sidebar_note

setup("Cohort Analytics")
S = get_summary()
sidebar_note(S)
R = ROOT / "reports"

for n in ["cohort_retention_pivot.csv", "cohort_composition.csv"]:
    if not (R / n).exists():
        st.error(f"Missing reports/{n}. Run the cohort scripts first.")
        st.stop()

st.title("Cohort Analytics")
st.caption("New subscribers grouped by the month their first subscription started. A cell is shown "
           "only when the data covers at least 30 x k + 30 days after the end of the signup month.")

piv = pd.read_csv(R / "cohort_retention_pivot.csv", index_col=0)
piv.columns = [int(c) for c in piv.columns]
z = piv.to_numpy(dtype=float) * 100
text = [["" if pd.isna(v) else f"{v:.0f}" for v in row] for row in z]
fig = go.Figure(go.Heatmap(
    z=z, x=[str(c) for c in piv.columns], y=piv.index.astype(str).tolist(),
    text=text, texttemplate="%{text}", colorscale="Viridis", zmin=0, zmax=100,
    hoverongaps=False, colorbar=dict(title="% retained"),
))
fig.update_xaxes(type="category", title="Months since first subscription (30-day months)")
fig.update_yaxes(type="category", autorange="reversed", title="Signup month")
fig.update_layout(height=700)
st.plotly_chart(fig)

st.subheader("Why cohorts differ")
comp = pd.read_csv(R / "cohort_composition.csv")
corr = comp["pct_plan_le7"].corr(comp["ret_month1"])
fig2 = px.scatter(
    comp, x="pct_plan_le7", y="ret_month1", size="users", hover_name="cohort",
    hover_data=["pct_zero_paid", "pct_auto", "users"],
    labels={"pct_plan_le7": "Share of signups on a plan of 7 days or less (%)",
            "ret_month1": "Month-1 retention (%)"},
)
st.plotly_chart(fig2)
st.caption(
    f"Across {len(comp)} signup cohorts, month-1 retention and the short-plan share have a correlation "
    f"of {corr:.2f}. This compares cohorts, so it is not a cause. It is also partly built in: a 7-day "
    "plan cannot survive past day 30 without a renewal."
)
st.info("Cohorts with many short-plan or free-trial signups retain much worse. A change in who signs up "
        "can look like a change in customer quality.")
with st.expander("Cohort composition table"):
    st.dataframe(comp, hide_index=True)