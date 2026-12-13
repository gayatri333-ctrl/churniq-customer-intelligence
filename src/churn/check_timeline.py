from src.config import path
from src.db import get_con

SNAP = path("gold").as_posix() + "/snapshots/*.parquet"
con = get_con()

print(con.execute(f"""
    WITH s AS (
      SELECT snapshot_date, churn_90d,
             (payment_plan_days BETWEEN 28 AND 31
              AND bonus_days > 7 AND bought_on_month_end = 1) AS in_cohort
      FROM read_parquet('{SNAP}')
    )
    SELECT snapshot_date,
           COUNT(*) AS users,
           ROUND(100.0*AVG(churn_90d), 2) AS pct_churn_all,
           SUM(in_cohort::INT) AS cohort_users,
           ROUND(100.0*AVG(CASE WHEN in_cohort THEN churn_90d END), 2) AS cohort_churn,
           ROUND(100.0*AVG(CASE WHEN NOT in_cohort THEN churn_90d END), 2) AS rest_churn
    FROM s GROUP BY 1 ORDER BY 1
""").df().to_string(index=False))