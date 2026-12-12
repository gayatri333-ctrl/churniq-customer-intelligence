from src.config import path
from src.db import get_con

G = path("gold").as_posix() + "/snapshots/*.parquet"
con = get_con()


def show(title, sql):
    print(f"\n--- {title} ---")
    print(con.execute(sql).df().to_string(index=False))


show("1. Churn rate by snapshot and renewal type", f"""
    SELECT snapshot_date,
           CASE WHEN last_is_cancel = 1 THEN 'auto + cancel flag'
                WHEN is_auto_renew = 1 THEN 'auto-renew' ELSE 'manual' END AS renewal_type,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM read_parquet('{G}') GROUP BY 1, 2 ORDER BY 1, 2
""")

show("2. Churn rate by snapshot and plan length", f"""
    SELECT snapshot_date,
           CASE WHEN payment_plan_days <= 7 THEN '0-7 days'
                WHEN payment_plan_days <= 31 THEN '8-31 days'
                ELSE '32+ days' END AS plan_group,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM read_parquet('{G}') GROUP BY 1, 2 ORDER BY 1, 2
""")

show("3. Churn rate by snapshot and days until expiry", f"""
    SELECT snapshot_date,
           CASE WHEN days_to_expire <= 30 THEN '1-30'
                WHEN days_to_expire <= 60 THEN '31-60' ELSE '61-90' END AS days_bucket,
           COUNT(*) AS users, ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM read_parquet('{G}') GROUP BY 1, 2 ORDER BY 1, 2
""")

show("4. Share of users whose tenure is truncated (first seen Jan 2015)", f"""
    SELECT snapshot_date, ROUND(100.0*AVG(tenure_truncated::INT), 2) AS pct_truncated
    FROM read_parquet('{G}') GROUP BY 1 ORDER BY 1
""")