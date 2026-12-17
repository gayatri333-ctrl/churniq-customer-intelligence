import pandas as pd
import streamlit as st

from common import get_customers, get_summary, money, setup, sidebar_note

setup("Customer 360")
S = get_summary()
sidebar_note(S)
df = get_customers()

st.title("Customer 360")
st.caption("Customer IDs are hashed in the source data.")

left, right = st.columns([2, 1])
q = left.text_input("Customer ID (paste the full ID or its first characters)").strip()
n = right.number_input("Or browse top-risk customers", 5, 50, 10)

if q:
    hit = df[df["msno"].str.startswith(q)]
    if hit.empty:
        st.warning("No customer found with that ID.")
        st.stop()
    if len(hit) > 1:
        st.info(f"{len(hit)} customers match. Showing the first.")
    row = hit.iloc[0]
else:
    top = df.sort_values("value_at_risk", ascending=False).head(int(n))
    st.write("Top customers by value at risk:")
    st.dataframe(top[["msno", "p_churn", "value_at_risk", "value_risk_segment", "action"]],
                 hide_index=True)
    pick = st.selectbox("Open a customer", top["msno"].tolist())
    row = top[top["msno"] == pick].iloc[0]

st.subheader(f"Customer {row['msno'][:12]}...")
m1, m2, m3 = st.columns(3)
m1.metric("Predicted 90-day churn", f"{row['p_churn']:.1%}")
m2.metric("Renewal value if renewed", "not modelled" if row["is_trial"] else money(row["value_if_renewed"]))
m3.metric("Value at risk", "not modelled" if row["is_trial"] else money(row["value_at_risk"]))

st.write(f"**Segment:** {row['value_risk_segment']}")
st.write(f"**Suggested action:** {row['action']}")
st.write(f"**Known outcome (out-of-time):** {'churned' if row['churn_90d'] == 1 else 'renewed'}")

st.subheader("Billing facts")
facts = pd.DataFrame({
    "plan length (days)": [row["payment_plan_days"]],
    "plan list price": [row["plan_list_price"]],
    "auto-renew": ["on" if row["is_auto_renew"] == 1 else "off"],
    "days to expiry": [row["days_to_expire"]],
    "tenure (days)": [row["tenure_days"]],
    "transactions, last 90 days": [row["n_tx_last_90d"]],
})
st.dataframe(facts, hide_index=True)

st.subheader("Why the model flags this customer")
if isinstance(row["reasons"], str):
    st.write(row["reasons"])
    st.caption("These are the model's top drivers of higher risk, with the customer's own values. "
               "They describe what the model uses, not what causes churn.")
else:
    st.write("Reason codes are produced only for the top 20% highest-risk customers. "
             "This customer is below that cut-off.")