from src.config import path
from src.db import get_con

P = path("parquet").as_posix()
S = f"'{path('silver').as_posix()}/transactions_clean.parquet'"
con = get_con()

print("\n--- 1. Clean table summary ---")
print(con.execute(f"""
    SELECT COUNT(*) AS rows, COUNT(DISTINCT msno) AS users,
           MIN(transaction_date) AS first_date, MAX(transaction_date) AS last_date,
           MAX(membership_expire_date) AS max_expire
    FROM {S}
""").df())

print("\n--- 2. Repeated transactions (same user, start date, expiry) ---")
print(con.execute(f"""
    SELECT COUNT(*) AS repeated_keys, COALESCE(SUM(n - 1), 0) AS extra_rows
    FROM (SELECT COUNT(*) AS n FROM {S}
          GROUP BY msno, transaction_date, membership_expire_date HAVING COUNT(*) > 1)
""").df())

print("\n--- 3. v2 rows before March that match a v1 row on user + start date only ---")
print(con.execute(f"""
    SELECT COUNT(*) AS v2_pre_march,
           SUM(CASE WHEN EXISTS (
               SELECT 1 FROM '{P}/transactions.parquet' a
               WHERE a.msno = b.msno AND a.transaction_date = b.transaction_date)
           THEN 1 ELSE 0 END) AS match_on_user_and_date
    FROM '{P}/transactions_v2.parquet' b
    WHERE transaction_date <= 20170228
""").df())