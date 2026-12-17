import pandas as pd
import streamlit as st

from common import REPORTS, get_customers, get_summary, kpi, money, setup, sidebar_note

setup("Home")
S = get_summary()
sidebar_note(S)
df = get_customers()

st.title("ChurnIQ: customer intelligence for a subscription business")
st.write(
    "Survival analysis, a 90-day churn model, a renewal-value estimate and rule-based retention "
    "actions, built on the public KKBox music-streaming data (2015 to March 2017)."
)

churners = df["churn_90d"].sum()
trial_share = df.loc[df["is_trial"], "churn_90d"].sum() / churners
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Subscribers due to renew", f"{len(df):,}", f"snapshot {S['snapshot']}")
kpi(c2, "Actual 90-day churn", f"{df['churn_90d'].mean():.1%}", "known outcome", "red")
kpi(c3, "Renewal value at risk", money(df["value_at_risk"].sum()), "estimate, data's currency units", "amber")
kpi(c4, "Free trials, share of churners", f"{trial_share:.0%}", "easy to spot; flatters accuracy", "grey")

st.subheader("What the analysis found")
manual = df.loc[df["is_auto_renew"] == 0, "churn_90d"].mean()
auto = df.loc[df["is_auto_renew"] == 1, "churn_90d"].mean()
st.markdown(
    f"- **Manual renewal is the clearest friction point.** In this snapshot {manual:.1%} of manual-renewal "
    f"subscribers churned against {auto:.1%} of auto-renew subscribers. Cox models (in every time window), "
    "Kaplan-Meier curves and SHAP all agree on the direction. It is an association, not a proven cause."
)
f = REPORTS / "churn_by_month_trial_split.csv"
if f.exists():
    r = pd.read_csv(f)
    m = r[r["population"] == "non_trial"].groupby("scorer")["roc_auc"].mean()
    st.markdown(
        f"- **The churn model ranks risk better than a two-rule baseline, by a modest margin.** Across five "
        f"monthly out-of-time tests on non-trial subscribers, mean ROC-AUC was {m['model']:.2f} against "
        f"{m['rule']:.2f}. Top-decile recall only matched the baseline on average. See Churn Intelligence."
    )
st.markdown(
    "- **Cohorts differ mainly in who signs up.** Cohorts with many short-plan or free-trial signups retain "
    "far worse, which can look like a change in customer quality."
)

st.subheader("What it cannot tell you")
st.markdown(
    "- It is a **static analysis of one snapshot**, not a live system.\n"
    "- Suggested actions are **rules**. Nothing here shows that an action reduces churn; that needs a "
    "randomised test.\n"
    "- Money figures are **renewal-value estimates** and the currency is not stated in the data.\n"
    "- The data has billing and subscription signals only: no support tickets, payment failures or usable "
    "usage logs."
)

st.subheader("Explore")
n1, n2, n3 = st.columns(3)
n1.page_link("pages/1_Executive_Overview.py", label="Executive Overview")
n1.page_link("pages/2_Churn_Intelligence.py", label="Churn Intelligence")
n2.page_link("pages/3_Survival_Analytics.py", label="Survival Analytics")
n2.page_link("pages/5_Cohort_Analytics.py", label="Cohort Analytics")
n3.page_link("pages/6_Customer_360.py", label="Customer 360")