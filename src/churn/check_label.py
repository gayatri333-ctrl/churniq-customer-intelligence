from src.config import path
from src.db import get_con

TX = f"'{path('silver').as_posix()}/transactions_clean.parquet'"
F = f"'{path('gold').as_posix()}/snapshots/train_2016-02-01.parquet'"
con = get_con()

COHORT = """
    is_auto_renew = 1 AND last_is_cancel = 0
    AND days_to_expire >= 36 AND churn_90d = 1
"""

print("\n--- 1. Labelled churners in the cliff group: any later transaction at all? ---")
print(con.execute(f"""
    WITH s AS (
      SELECT msno, snapshot_date, days_to_expire FROM {F} WHERE {COHORT}
    )
    SELECT COUNT(*) AS labelled_churn,
           SUM(CASE WHEN EXISTS (
                 SELECT 1 FROM {TX} t
                 WHERE t.msno = s.msno
                   AND t.transaction_date > s.snapshot_date
                   AND t.transaction_date <= s.snapshot_date
                         + CAST(s.days_to_expire AS INTEGER) + 30)
               THEN 1 ELSE 0 END) AS have_a_later_transaction
    FROM s
""").df().to_string(index=False))

print("\n--- 2. Raw transactions for 5 users from that group ---")
print(con.execute(f"""
    WITH pick AS (
      SELECT msno, snapshot_date FROM {F} WHERE {COHORT}
      ORDER BY hash(msno) LIMIT 5
    )
    SELECT left(t.msno, 8) AS user_id, t.transaction_date, t.membership_expire_date,
           t.payment_plan_days AS plan_days, t.actual_amount_paid AS paid,
           t.is_auto_renew AS auto, t.is_cancel AS cancel
    FROM {TX} t JOIN pick p ON t.msno = p.msno
    WHERE t.transaction_date BETWEEN p.snapshot_date - 60 AND p.snapshot_date + 150
    ORDER BY t.msno, t.transaction_date
""").df().to_string(index=False))