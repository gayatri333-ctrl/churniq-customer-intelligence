import numpy as np
import pandas as pd

from src.config import path
from src.db import get_con

SNAPSHOT, END = "2016-11-01", "2017-03-31"
G = path("gold").as_posix()
S = path("silver").as_posix()
con = get_con()

df = pd.read_parquet(f"{G}/customer_scores_{SNAPSHOT}.parquet")
sh = df[df["plan_segment"] == "short (<=7d) / manual"].copy()
print(f"Short-plan manual users: {len(sh):,}")

print("\n--- plan_list_price and plan length in this segment ---")
print(sh["plan_list_price"].describe().round(1).to_string())
print("\nplan_list_price == 0 share:", round(float((sh["plan_list_price"] == 0).mean()), 3))
print("payment_plan_days counts:")
print(sh["payment_plan_days"].value_counts().head(5).to_string())

print("\n--- days_to_expire (renewal due date) ---")
print(sh["days_to_expire"].describe().round(1).to_string())

real = con.execute(f"""
    SELECT msno, COUNT(*) AS n_tx, SUM(actual_amount_paid) AS paid,
           AVG(plan_list_price) AS avg_list, AVG(payment_plan_days) AS avg_days
    FROM '{S}/transactions_clean.parquet'
    WHERE transaction_date > DATE '{SNAPSHOT}' AND transaction_date <= DATE '{END}'
    GROUP BY msno
""").df()
m = sh.merge(real, on="msno", how="left")
print("\n--- What these users actually did after the snapshot ---")
print(f"users with at least one later transaction: {m['n_tx'].notna().mean():.3f}")
print(m[["n_tx", "paid", "avg_list", "avg_days"]].describe().round(1).to_string())
print("\nrealised revenue by whether the snapshot plan list price was 0:")
print(m.groupby(m["plan_list_price"] == 0)["paid"].agg(["count", "sum", "mean"]).round(1).to_string())