from src.config import path
from src.db import get_con

S = f"'{path('silver').as_posix()}/transactions_clean.parquet'"
con = get_con()

print("\n--- 1. Row count (expect about 22,791,393 after dedupe) ---")
print(con.execute(f"SELECT COUNT(*) AS rows FROM {S}").df())

print("\n--- 2. Days between start and expiry ---")
print(con.execute(f"""
    SELECT
      CASE WHEN days_to_expire = 0 THEN '0'
           WHEN days_to_expire <= 31 THEN '1-31'
           WHEN days_to_expire <= 100 THEN '32-100'
           WHEN days_to_expire <= 400 THEN '101-400'
           WHEN days_to_expire <= 1000 THEN '401-1000'
           ELSE '1000+' END AS bucket,
      COUNT(*) AS rows
    FROM {S} GROUP BY bucket ORDER BY MIN(days_to_expire)
""").df())

print("\n--- 3. Expiry dates after 2018-12-31 ---")
print(con.execute(f"""
    SELECT COUNT(*) AS rows, COUNT(DISTINCT msno) AS users,
           MIN(membership_expire_date) AS earliest, MAX(membership_expire_date) AS latest
    FROM {S} WHERE membership_expire_date > DATE '2018-12-31'
""").df())