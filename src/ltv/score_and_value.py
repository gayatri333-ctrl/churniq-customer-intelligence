import joblib
import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
ANNUAL_DISCOUNT = 0.10      # assumption
HORIZON_MONTHS = 12

art = joblib.load(ROOT / "models" / "xgb_churn90_final.joblib")
model, levels, NUM, CAT = art["model"], art["levels"], art["num"], art["cat"]
train_snaps = art["train_snapshots"]
print("Model trained on:", train_snaps)

SNAP = path("gold").as_posix() + "/snapshots"
con = get_con()


def encode(d):
    parts = {c: d[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = d[c].where(d[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


def segment(d):
    bucket = pd.cut(d["payment_plan_days"].astype(float), bins=[-np.inf, 7, 31, np.inf],
                    labels=["short (<=7d)", "monthly (8-31d)", "long (32d+)"]).astype(str)
    renew = np.where(d["is_auto_renew"].astype(float) == 1, "auto", "manual")
    return bucket + " / " + pd.Series(renew, index=d.index)


cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
df = con.execute(f"""
    SELECT msno, churn_90d, {', '.join(NUM)}, {cat_sql}
    FROM read_parquet('{SNAP}/snap_{SNAPSHOT}.parquet')
""").df()
print(f"Scoring {len(df):,} users ...")
df["p_churn"] = model.predict_proba(encode(df))[:, 1]

# later-renewal retention per segment, from the model's own training months
files = "[" + ", ".join(f"'{SNAP}/snap_{d}.parquet'" for d in train_snaps) + "]"
tr = con.execute(
    f"SELECT payment_plan_days, is_auto_renew, churn_90d FROM read_parquet({files})"
).df()
tr["plan_segment"] = segment(tr)
c_all = tr["churn_90d"].mean()
c_seg = tr.groupby("plan_segment")["churn_90d"].mean()
print("\n--- Per-renewal churn by segment in training months ---")
print(c_seg.round(3).to_string())
del tr

df["plan_segment"] = segment(df)
c = df["plan_segment"].map(c_seg).fillna(c_all)
df["c_renewal"] = c

# free-trial users: list price 0 on a plan of 7 days or less -> renewal value is not modelled
df["is_trial"] = ((df["plan_list_price"].astype(float).fillna(0) == 0)
                  & (df["payment_plan_days"].astype(float) <= 7))
print(f"\nTrial users (list price 0, plan <= 7d): {int(df['is_trial'].sum()):,} "
      f"({df['is_trial'].mean():.1%}) - value not modelled")

pd_eff = df["payment_plan_days"].astype(float).clip(7, 365)
q = (1 - c) ** (30 / pd_eff)                       # monthly retention after the first renewal
d = (1 + ANNUAL_DISCOUNT) ** (-1 / 12)             # monthly discount factor
monthly_rev = df["plan_list_price"].astype(float).fillna(0) * 30 / pd_eff
qd = q * d
W = monthly_rev * d * (1 - qd ** HORIZON_MONTHS) / (1 - qd)

df["value_if_renewed"] = W
df["expected_value_12m"] = (1 - df["p_churn"]) * W
df["value_at_risk"] = df["p_churn"] * W

# value/risk cut-offs are computed on non-trial users only
nt = ~df["is_trial"]
high_value = W > W[nt].median()
high_risk = df["p_churn"] >= df.loc[nt, "p_churn"].quantile(0.80)
df["value_risk_segment"] = np.select(
    [df["is_trial"], high_value & high_risk, high_value & ~high_risk, ~high_value & high_risk],
    ["Free-trial (value not modelled)", "High value, high risk",
     "High value, low risk", "Low value, high risk"],
    default="Low value, low risk",
)

print("\n--- Totals (currency units, 12-month horizon, 10% annual discount) ---")
print(f"users: {len(df):,} | mean predicted churn {df['p_churn'].mean():.4f} "
      f"vs actual {df['churn_90d'].mean():.4f}")
print(f"value if all renew: {W.sum():,.0f} | expected value: {df['expected_value_12m'].sum():,.0f} "
      f"| value at risk: {df['value_at_risk'].sum():,.0f}")

g = df.groupby("value_risk_segment").agg(
    users=("msno", "size"), mean_p_churn=("p_churn", "mean"),
    actual_churn=("churn_90d", "mean"), value_at_risk=("value_at_risk", "sum"))
g["share_of_users"] = g["users"] / g["users"].sum()
g["share_of_value_at_risk"] = g["value_at_risk"] / g["value_at_risk"].sum()
print("\n--- Value/risk segments ---")
print(g.round(3).to_string())
g.round(4).to_csv(ROOT / "reports" / "value_segments.csv")

# sanity check: how much realised lost value does a top-10% contact list capture?
loss = (df["churn_90d"] * W).to_numpy()
k = int(0.10 * len(df))


def captured(score):
    idx = np.argsort(-np.asarray(score), kind="stable")[:k]
    return loss[idx].sum() / loss.sum()


print("\n--- Share of realised lost value captured by contacting the top 10% ---")
print(f"ranked by churn probability: {captured(df['p_churn']):.3f}")
print(f"ranked by value at risk:     {captured(df['value_at_risk']):.3f}")

out_cols = ["msno", "churn_90d", "p_churn", "value_if_renewed", "expected_value_12m",
            "value_at_risk", "value_risk_segment", "plan_segment", "c_renewal", "is_trial",
            "days_to_expire", "payment_plan_days", "plan_list_price", "is_auto_renew",
            "tenure_days", "n_tx_last_90d", "bonus_days"]
out = path("gold") / f"customer_scores_{SNAPSHOT}.parquet"
df[out_cols].to_parquet(out, index=False)
print("\nSaved:", out)