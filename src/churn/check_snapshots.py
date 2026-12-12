from src.config import path
from src.db import get_con

G = path("gold").as_posix() + "/snapshots/*.parquet"
con = get_con()

print("\n--- 1. Size and churn rate per snapshot ---")
print(con.execute(f"""
    SELECT snapshot_date, COUNT(*) AS users,
           ROUND(100.0*AVG(churn_90d), 2) AS pct_churn,
           MIN(days_to_expire) AS min_days, MAX(days_to_expire) AS max_days
    FROM read_parquet('{G}') GROUP BY 1 ORDER BY 1
""").df())

print("\n--- 2. Churn rate by auto-renew and last-transaction cancel flag ---")
print(con.execute(f"""
    SELECT is_auto_renew, last_is_cancel, COUNT(*) AS users,
           ROUND(100.0*AVG(churn_90d), 2) AS pct_churn
    FROM read_parquet('{G}') GROUP BY 1, 2 ORDER BY 1, 2
""").df())

print("\n--- 3. Missing values ---")
print(con.execute(f"""
    SELECT COUNT(*) AS rows,
           SUM((age IS NULL)::INT) AS no_age,
           SUM((days_since_registration IS NULL)::INT) AS no_reg,
           SUM((NOT has_member_row)::INT) AS no_member_row,
           SUM((payment_method_id IS NULL)::INT) AS no_pay_method
    FROM read_parquet('{G}')
""").df())