import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import path
from src.db import get_con

G = path("gold").as_posix()
SNAP = G + "/snapshots/*.parquet"
con = get_con()

TRIAL = "(COALESCE(plan_list_price, 0) = 0 AND payment_plan_days <= 7)"

print("\n--- 1. Free-trial users by snapshot ---")
print(con.execute(f"""
    SELECT snapshot_date,
           COUNT(*) AS users,
           ROUND(100.0*AVG({TRIAL}::INT), 2) AS pct_trial,
           ROUND(100.0*AVG(CASE WHEN {TRIAL} THEN churn_90d END), 1) AS trial_churn,
           ROUND(100.0*AVG(CASE WHEN NOT {TRIAL} THEN churn_90d END), 2) AS non_trial_churn,
           ROUND(100.0*SUM(CASE WHEN {TRIAL} THEN churn_90d ELSE 0 END)/SUM(churn_90d), 1)
               AS pct_of_churners_that_are_trial
    FROM read_parquet('{SNAP}') GROUP BY 1 ORDER BY 1
""").df().to_string(index=False))

df = con.execute(f"""
    SELECT s.p_churn, s.churn_90d, s.is_trial, f.last_is_cancel, f.is_auto_renew
    FROM read_parquet('{G}/customer_scores_2016-11-01.parquet') s
    JOIN read_parquet('{G}/snapshots/snap_2016-11-01.parquet') f USING (msno)
""").df()
df["is_trial"] = df["is_trial"].astype(bool)
print(f"\nJoined rows: {len(df):,} | trial users: {int(df['is_trial'].sum()):,} (expect 50,687)")


def report(label, d):
    y = d["churn_90d"].to_numpy()
    rule = (2 * d["last_is_cancel"].fillna(0).to_numpy(float)
            + (1 - d["is_auto_renew"].fillna(1).to_numpy(float)))
    k = int(0.10 * len(y))
    rows = []
    for name, s in [("model", d["p_churn"].to_numpy()), ("rule", rule)]:
        top = y[np.argsort(-s, kind="stable")[:k]]
        rows.append({
            "population": label, "scorer": name, "users": len(y),
            "prevalence": round(float(y.mean()), 4),
            "roc_auc": round(roc_auc_score(y, s), 4),
            "pr_auc": round(average_precision_score(y, s), 4),
            "top10_recall": round(float(top.sum() / y.sum()), 4),
        })
    return rows


rows = report("all users", df) + report("non-trial users only", df[~df["is_trial"]])
print("\n--- 2. 1 Nov 2016 (saved final model): all users vs non-trial users ---")
print(pd.DataFrame(rows).to_string(index=False))