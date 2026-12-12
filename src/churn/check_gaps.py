from src.config import path
from src.db import get_con

S = path("silver").as_posix()
TX = f"'{S}/transactions_clean.parquet'"
SNAP = path("gold").as_posix() + "/snapshots/*.parquet"
con = get_con()


def show(title, sql):
    print(f"\n--- {title} ---")
    print(con.execute(sql).df().to_string(index=False))


show("1. Transactions per month (by start date)", f"""
    SELECT strftime(transaction_date, '%Y-%m') AS month,
           COUNT(*) AS transactions,
           ROUND(100.0*AVG(is_auto_renew), 1) AS pct_auto_renew,
           ROUND(100.0*AVG(is_cancel), 1) AS pct_cancel
    FROM {TX} GROUP BY 1 ORDER BY 1
""")

show("2. Subscriptions expiring per month (by expiry date, up to 2017-03)", f"""
    SELECT strftime(membership_expire_date, '%Y-%m') AS month, COUNT(*) AS expiries
    FROM {TX} WHERE membership_expire_date <= DATE '2017-03-31'
    GROUP BY 1 ORDER BY 1
""")

show("3. Auto-renew users (no cancel flag): churn by expiry week", f"""
    SELECT snapshot_date,
           date_trunc('week', snapshot_date + CAST(days_to_expire AS INTEGER)) AS expiry_week,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM read_parquet('{SNAP}')
    WHERE is_auto_renew = 1 AND last_is_cancel = 0
      AND snapshot_date IN (DATE '2016-02-01', DATE '2016-03-01')
    GROUP BY 1, 2 ORDER BY 1, 2
""")