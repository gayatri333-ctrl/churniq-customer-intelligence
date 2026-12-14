import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
END = "2017-03-31"
MAX_RENEWALS = 22          # a 7-day plan can renew at most 22 times in 150 days

G = path("gold").as_posix()
S = path("silver").as_posix()
con = get_con()

df = pd.read_parquet(f"{G}/customer_scores_{SNAPSHOT}.parquet")
if "c_renewal" not in df.columns:
    raise SystemExit("STOP: add the c_renewal lines to score_and_value.py and rerun it first.")
window = (pd.Timestamp(END) - pd.Timestamp(SNAPSHOT)).days
print(f"Window {SNAPSHOT} -> {END} = {window} days, users {len(df):,}")

real = con.execute(f"""
    SELECT msno, SUM(actual_amount_paid) AS realised
    FROM '{S}/transactions_clean.parquet'
    WHERE transaction_date > DATE '{SNAPSHOT}' AND transaction_date <= DATE '{END}'
    GROUP BY msno
""").df()
df = df.merge(real, on="msno", how="left")
df["realised"] = df["realised"].fillna(0.0)

pdays = df["payment_plan_days"].astype(float).clip(7, 365).to_numpy()
price = df["plan_list_price"].astype(float).fillna(0).to_numpy()
d0 = df["days_to_expire"].astype(float).to_numpy()
c = df["c_renewal"].astype(float).to_numpy()
surv = 1 - df["p_churn"].astype(float).to_numpy()

expected = np.zeros(len(df))
no_churn = np.zeros(len(df))
for k in range(1, MAX_RENEWALS + 1):
    due = (d0 + (k - 1) * pdays) <= window        # renewal k happens inside the window
    expected += np.where(due, price * surv, 0.0)
    no_churn += np.where(due, price, 0.0)
    surv = surv * (1 - c)
df["expected"] = expected
df["no_churn"] = no_churn


def table(by):
    t = df.groupby(by).agg(
        users=("msno", "size"), c_renewal=("c_renewal", "mean"),
        expected=("expected", "sum"), realised=("realised", "sum"),
        no_churn=("no_churn", "sum"))
    t["realised/expected"] = t["realised"] / t["expected"]
    t["realised/no_churn"] = t["realised"] / t["no_churn"]
    return t.round(3)


print("\n--- Total ---")
print(table(df.assign(all="all")["all"]).to_string())
print("\n--- By plan segment ---")
seg = table("plan_segment")
print(seg.to_string())
seg.to_csv(ROOT / "reports" / "ltv_validation_by_segment.csv")
print("\n--- By value/risk segment ---")
print(table("value_risk_segment").to_string())

rmse = lambda a: float(np.sqrt(((a - df["realised"]) ** 2).mean()))
seg_mean = df.groupby("plan_segment")["realised"].transform("mean")
print("\n--- Per-user RMSE of revenue over the window (lower is better) ---")
print(f"model expected value:                  {rmse(df['expected']):.1f}")
print(f"no-churn baseline:                     {rmse(df['no_churn']):.1f}")
print(f"segment average (uses test outcomes):  {rmse(seg_mean):.1f}")

df["decile"] = pd.qcut(df["expected"].rank(method="first"), 10, labels=False) + 1
print("\n--- Mean per user by decile of expected revenue ---")
print(df.groupby("decile").agg(expected=("expected", "mean"),
                               realised=("realised", "mean")).round(1).to_string())