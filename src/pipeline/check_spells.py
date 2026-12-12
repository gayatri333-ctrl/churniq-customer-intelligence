from src.config import path
from src.db import get_con

S = path("silver").as_posix()
SP = f"'{S}/subscription_spells.parquet'"
TX = f"'{S}/transactions_clean.parquet'"
con = get_con()

print("\n--- 1. Spells overview ---")
print(con.execute(f"""
    SELECT COUNT(*) AS spells, COUNT(DISTINCT msno) AS users,
           ROUND(COUNT(*)*1.0/COUNT(DISTINCT msno), 3) AS spells_per_user,
           ROUND(100.0*AVG(is_churned::INT), 2) AS pct_churned,
           SUM((duration_days = 0)::INT) AS zero_duration
    FROM {SP}
""").df())

print("\n--- 2. First spell per user ---")
print(con.execute(f"""
    SELECT COUNT(*) AS users,
           ROUND(100.0*AVG(is_churned::INT), 2) AS pct_churned,
           ROUND(100.0*AVG((spell_start < DATE '2015-02-01')::INT), 2) AS pct_start_jan_2015
    FROM {SP} WHERE spell_id = 1
""").df())

print("\n--- 3. Users excluded for impossible expiry dates ---")
print(con.execute(f"""
    SELECT (SELECT COUNT(DISTINCT msno) FROM {TX}) AS users_clean,
           (SELECT COUNT(DISTINCT msno) FROM {SP}) AS users_in_spells
""").df())

print("\n--- 4. Plan days on the over-1000-day rows ---")
print(con.execute(f"""
    SELECT payment_plan_days, COUNT(*) AS rows
    FROM {TX} WHERE days_to_expire > 1000
    GROUP BY 1 ORDER BY 2 DESC LIMIT 5
""").df())