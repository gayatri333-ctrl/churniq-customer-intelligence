from src.config import path
from src.db import get_con

SNAP = path("gold").as_posix() + "/snapshots/*.parquet"
con = get_con()

BASE = f"""
    SELECT snapshot_date, churn_90d,
           (days_to_expire + days_since_last_tx - payment_plan_days) AS bonus_days,
           (snapshot_date - CAST(days_since_last_tx AS INTEGER)) AS last_tx_date
    FROM read_parquet('{SNAP}')
    WHERE is_auto_renew = 1 AND last_is_cancel = 0
      AND payment_plan_days BETWEEN 28 AND 31
"""


def show(title, sql):
    print(f"\n--- {title} ---")
    print(con.execute(sql).df().to_string(index=False))


show("1. Churn by snapshot: long-expiry (more than 7 bonus days) vs normal", f"""
    SELECT snapshot_date,
           CASE WHEN bonus_days > 7 THEN 'long expiry' ELSE 'normal' END AS expiry_type,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM ({BASE}) GROUP BY 1, 2 ORDER BY 1, 2
""")

show("2. Among long-expiry users: bought on the last day of a month or not", f"""
    SELECT snapshot_date,
           (last_tx_date = last_day(last_tx_date)) AS bought_on_month_end,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM ({BASE}) WHERE bonus_days > 7
    GROUP BY 1, 2 ORDER BY 1, 2
""")