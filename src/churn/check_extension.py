from src.config import path
from src.db import get_con

TX = f"'{path('silver').as_posix()}/transactions_clean.parquet'"
con = get_con()


def show(title, sql):
    print(f"\n--- {title} ---")
    print(con.execute(sql).df().to_string(index=False))


show("1. Share of 28-31 day plans whose expiry is more than 37 days after the start", f"""
    SELECT strftime(transaction_date, '%Y-%m') AS month,
           COUNT(*) AS plans_28_31d,
           SUM((days_to_expire > 37)::INT) AS long_expiry,
           ROUND(100.0*AVG((days_to_expire > 37)::INT), 2) AS pct_long
    FROM {TX}
    WHERE payment_plan_days BETWEEN 28 AND 31
      AND transaction_date >= DATE '2015-06-01'
    GROUP BY 1 ORDER BY 1
""")

show("2. Start dates with the most long-expiry rows", f"""
    SELECT transaction_date, COUNT(*) AS rows,
           ROUND(AVG(days_to_expire), 1) AS avg_days_to_expire,
           ROUND(AVG(actual_amount_paid), 0) AS avg_paid
    FROM {TX}
    WHERE payment_plan_days BETWEEN 28 AND 31 AND days_to_expire > 37
    GROUP BY 1 ORDER BY 2 DESC LIMIT 10
""")

show("3. Long-expiry rows starting 2016-01-31: was the user already active?", f"""
    WITH r AS (
      SELECT msno, transaction_date, days_to_expire FROM {TX}
      WHERE transaction_date = DATE '2016-01-31'
        AND payment_plan_days BETWEEN 28 AND 31 AND days_to_expire > 37
    )
    SELECT COUNT(*) AS rows,
           ROUND(AVG(days_to_expire), 1) AS avg_days_to_expire,
           SUM(CASE WHEN EXISTS (
                 SELECT 1 FROM {TX} p
                 WHERE p.msno = r.msno AND p.transaction_date < r.transaction_date
                   AND p.membership_expire_date > r.transaction_date)
               THEN 1 ELSE 0 END) AS already_active_before
    FROM r
""")