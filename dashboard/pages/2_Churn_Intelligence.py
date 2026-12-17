import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (AMBER, BLUE, GREY, NAVY, RED, REPORTS, TEAL, get_customers,
                    get_summary, kpi, money, setup, show, sidebar_note)

setup("Churn Intelligence")
S = get_summary()
sidebar_note(S)
df = get_customers()
n_total = len(df)


@st.cache_resource
def churn_ranking():
    d = get_customers()
    order = np.argsort(-d["p_churn"].to_numpy(), kind="stable")
    return np.cumsum(d["churn_90d"].to_numpy()[order].astype(float))


@st.cache_resource
def value_ranking():
    d = get_customers()
    return np.cumsum(np.sort(d["value_at_risk"].to_numpy())[::-1])


st.title("Churn Intelligence")
st.caption("How well the 90-day churn model ranks risk, and what acting on it could look like.")

tab_perf, tab_target, tab_out, tab_list = st.tabs(
    ["Model vs baseline by month", "Targeting", "Outreach what-if", "High-risk list"])

# ------------------------------------------------------------ model vs baseline
with tab_perf:
    f = REPORTS / "churn_by_month_trial_split.csv"
    if not f.exists():
        st.error("Missing reports/churn_by_month_trial_split.csv. Run: python -m src.churn.rerun_nontrial")
    else:
        r = pd.read_csv(f)
        pop = st.radio("Population", ["Non-trial users", "All users"], horizontal=True)
        r = r[r["population"] == ("non_trial" if pop.startswith("Non") else "all")].sort_values("target").copy()
        metric = st.selectbox("Metric", ["ROC-AUC", "Top-10% recall", "PR-AUC"])
        col = {"ROC-AUC": "roc_auc", "Top-10% recall": "top10_recall", "PR-AUC": "pr_auc"}[metric]
        names = {"model": "XGBoost model", "rule": "Two-rule baseline"}
        status = {"2016-08-01": "used to choose strategy", "2016-09-01": "used to choose strategy",
                  "2016-10-01": "used to choose strategy", "2016-11-01": "held out from that choice",
                  "2016-12-01": "examined during diagnosis"}
        r["Scorer"] = r["scorer"].map(names)
        r["Month"] = pd.to_datetime(r["target"]).dt.strftime("%b %Y")
        fig = px.line(r, x="Month", y=col, color="Scorer", markers=True,
                      color_discrete_map={"XGBoost model": BLUE, "Two-rule baseline": GREY},
                      labels={col: metric}, title=f"{metric} by month ({pop.lower()})")
        show(fig)
        pv = r.pivot(index="target", columns="Scorer", values=col)
        pv.insert(0, "status", [status.get(t, "") for t in pv.index])
        prev = r[r["scorer"] == "model"].set_index("target")["prevalence"] * 100
        pv["churn rate (%)"] = prev
        pv.index = pd.to_datetime(pv.index).strftime("%b %Y")
        st.dataframe(pv.round(3))
        mm = r.groupby("scorer")[col].mean()
        st.markdown(f"Mean {metric}: model **{mm['model']:.3f}**, baseline **{mm['rule']:.3f}**.")
        trial_share = df.loc[df["is_trial"], "churn_90d"].sum() / df["churn_90d"].sum()
        st.caption(
            "Each month's model was trained only on snapshots whose labels had matured (120 days earlier). "
            "Aug to Oct were used to choose the training strategy; Nov was held out from that choice; Dec "
            "was examined during diagnosis, so it is not a clean test. Free-trial subscribers were "
            f"{trial_share:.0%} of churners in Nov, which is why 'All users' looks stronger than "
            "'Non-trial users'. The baseline is: cancel flag first, then manual renewal."
        )

# ------------------------------------------------------------ targeting
with tab_target:
    cum = churn_ranking()
    total_ch = cum[-1]
    base = total_ch / n_total
    pct = st.slider("Contact the top share of subscribers, ranked by predicted risk (%)", 1, 50, 10)
    k = max(1, int(n_total * pct / 100))
    caught = cum[k - 1]
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Subscribers contacted", f"{k:,}", f"top {pct}% by predicted risk")
    kpi(c2, "Churners reached", f"{caught / total_ch:.1%}", f"{int(caught):,} of {int(total_ch):,}", "teal")
    kpi(c3, "Precision", f"{caught / k:.1%}", f"base churn rate {base:.1%}", "amber")
    kpi(c4, "Lift", f"{(caught / k) / base:.1f}x", "vs contacting at random", "grey")

    idx = np.unique(np.linspace(0, n_total - 1, 400).astype(int))
    xs = (idx + 1) / n_total * 100
    ys = cum[idx] / total_ch * 100
    keep = [c for c in df["action"].cat.categories if c[0] in "0123"]
    rule_mask = df["action"].isin(keep).to_numpy()
    rule_share = rule_mask.mean()
    rule_reach = df["churn_90d"].to_numpy()[rule_mask].sum() / total_ch
    k_rule = max(1, int(n_total * rule_share))
    model_same = cum[k_rule - 1] / total_ch

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="random contact",
                             line=dict(color=GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="ranked by model", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=[pct], y=[caught / total_ch * 100], mode="markers", name="your selection",
                             marker=dict(color=RED, size=12)))
    fig.add_trace(go.Scatter(x=[rule_share * 100], y=[rule_reach * 100], mode="markers",
                             name="billing-rule groups (actions 0 to 3)",
                             marker=dict(color=AMBER, size=12, symbol="diamond")))
    fig.update_layout(title="Share of churners reached vs share of subscribers contacted",
                      xaxis_title="Subscribers contacted (%)", yaxis_title="Churners reached (%)")
    show(fig)
    st.markdown(
        f"Contacting the same share of subscribers as the billing rules do ({rule_share:.1%}), chosen by "
        f"the model's ranking, reaches **{model_same:.1%}** of churners. The billing-rule groups reach "
        f"**{rule_reach:.1%}**."
    )
    st.caption("This is the 1 Nov 2016 snapshot, held out from model selection. The rules were written "
               "after studying this same month, so they have a hindsight advantage. A real campaign would "
               "also be limited by budget and by how many people can be contacted.")

# ------------------------------------------------------------ outreach what-if
with tab_out:
    st.markdown("A scenario calculator. **The save rate and the cost per contact are your assumptions, "
                "not estimates from the data.**")
    a, b, c = st.columns(3)
    top_pct = a.slider("Contact the top share by value at risk (%)", 1, 30, 10)
    save = b.slider("Assumed save rate (%)", 1, 40, 10)
    cost = c.number_input("Cost per contact (data's currency units)", min_value=0.0, value=10.0, step=1.0)
    cumv = value_ranking()
    total_var = cumv[-1]
    kk = max(1, int(n_total * top_pct / 100))
    group_var = cumv[kk - 1]
    recovered = save / 100 * group_var
    spend = kk * cost
    net = recovered - spend
    d1, d2, d3, d4 = st.columns(4)
    kpi(d1, "Subscribers contacted", f"{kk:,}", f"top {top_pct}% by value at risk")
    kpi(d2, "Value at risk in this group", money(group_var), f"{group_var / total_var:.0%} of the total", "amber")
    kpi(d3, "Assumed value recovered", money(recovered), f"at a {save}% save rate", "teal")
    kpi(d4, "Net after contact cost", money(net), f"cost {money(spend)}", "teal" if net >= 0 else "red")
    st.markdown(f"Break-even cost per contact at a {save}% save rate: **{money(save / 100 * group_var / kk)}**.")
    rows = []
    for s in [5, 10, 20, 30]:
        rec = s / 100 * group_var
        rows.append({"save rate (%)": s, "value recovered": rec, "net after cost": rec - spend})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "value recovered": st.column_config.NumberColumn(format="%d"),
        "net after cost": st.column_config.NumberColumn(format="%d")})
    st.caption("Recovered value assumes a saved subscriber then pays the full modelled 12-month renewal "
               "value, which is generous. Free-trial subscribers have no modelled value and are never "
               "ranked in this group. Nothing here shows that an outreach campaign works.")

# ------------------------------------------------------------ list
with tab_list:
    acts = list(df["action"].cat.categories)
    sel = st.multiselect("Action groups", acts, default=acts)
    n_rows = st.slider("Rows", 100, 5000, 1000, step=100)
    sub = df[df["action"].isin(sel)]
    if sub.empty:
        st.info("No subscribers in the selected groups.")
    else:
        top = sub.nlargest(n_rows, "p_churn")[
            ["msno", "p_churn", "value_at_risk", "value_risk_segment", "action", "top_reason", "churn_90d"]].copy()
        out = pd.DataFrame({
            "customer id": top["msno"],
            "predicted churn (%)": top["p_churn"] * 100,
            "value at risk": top["value_at_risk"],
            "segment": top["value_risk_segment"].astype(str),
            "suggested action": top["action"].astype(str),
            "top risk driver": top["top_reason"],
            "known outcome": np.where(top["churn_90d"] == 1, "churned", "renewed"),
        })
        st.dataframe(out, hide_index=True, column_config={
            "predicted churn (%)": st.column_config.NumberColumn(format="%.1f"),
            "value at risk": st.column_config.NumberColumn(format="%d")})
        st.download_button("Download this list (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "high_risk_customers.csv", "text/csv")
        st.caption("Customer IDs are hashed in the source data.")