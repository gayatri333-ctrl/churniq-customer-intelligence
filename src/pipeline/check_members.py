from src.config import path
from src.db import get_con

P = path("parquet").as_posix()
S = path("silver").as_posix()
M = f"'{P}/members_v3.parquet'"
SP = f"'{S}/subscription_spells.parquet'"
con = get_con()

print("\n--- 1. Members columns ---")
print(con.execute(f"DESCRIBE SELECT * FROM {M}").df())

print("\n--- 2. Rows vs unique users ---")
print(con.execute(f"SELECT COUNT(*) AS rows, COUNT(DISTINCT msno) AS users FROM {M}").df())

print("\n--- 3. Registration date range ---")
print(con.execute(f"""
    SELECT MIN(registration_init_time) AS first_reg,
           MAX(registration_init_time) AS last_reg,
           SUM((registration_init_time IS NULL)::INT) AS null_reg
    FROM {M}
""").df())

print("\n--- 4. Age (bd) and gender quality ---")
print(con.execute(f"""
    SELECT SUM((bd <= 0)::INT) AS age_zero_or_negative,
           SUM((bd > 0 AND bd < 10)::INT) AS age_under_10,
           SUM((bd > 90)::INT) AS age_over_90,
           SUM((bd BETWEEN 10 AND 90)::INT) AS age_plausible,
           SUM((gender IS NULL)::INT) AS gender_missing
    FROM {M}
""").df())

print("\n--- 5. Spell users: member row found, registered before 2015 ---")
print(con.execute(f"""
    WITH m AS (SELECT msno, MIN(registration_init_time) AS reg FROM {M} GROUP BY msno),
         f AS (SELECT msno, spell_start FROM {SP} WHERE spell_id = 1)
    SELECT COUNT(*) AS first_spell_users,
           SUM((m.msno IS NOT NULL)::INT) AS with_member_row,
           SUM((m.reg < 20150101)::INT) AS registered_before_2015,
           SUM((m.reg < 20150101 AND f.spell_start < DATE '2015-02-01')::INT) AS truncated_jan_2015
    FROM f LEFT JOIN m USING (msno)
""").df())