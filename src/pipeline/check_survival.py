from src.config import path
from src.db import get_con

G = f"'{path('gold').as_posix()}/survival_table.parquet'"
TR = f"'{path('parquet').as_posix()}/train.parquet'"
con = get_con()

print("\n--- 1. Overview by cohort ---")
print(con.execute(f"""
    SELECT is_new_subscriber, COUNT(*) AS users,
           ROUND(100.0*AVG(event), 2) AS pct_event,
           SUM((duration = 1)::INT) AS duration_1,
           MAX(duration) AS max_duration
    FROM {G} GROUP BY 1 ORDER BY 1
""").df())

print("\n--- 2. Missing values in features (new subscribers) ---")
print(con.execute(f"""
    SELECT COUNT(*) AS users,
           SUM((payment_plan_days IS NULL)::INT) AS no_first_tx,
           SUM((is_auto_renew IS NULL)::INT) AS no_auto_renew,
           SUM((NOT has_member_row)::INT) AS no_member_row,
           SUM((age IS NULL)::INT) AS no_age
    FROM {G} WHERE is_new_subscriber
""").df())

print("\n--- 3. Event rate with and without a member row (new subscribers) ---")
print(con.execute(f"""
    SELECT has_member_row, COUNT(*) AS users, ROUND(100.0*AVG(event), 2) AS pct_event
    FROM {G} WHERE is_new_subscriber GROUP BY 1 ORDER BY 1
""").df())

print("\n--- 4. Event rate by first plan length (new subscribers, top 6 by users) ---")
print(con.execute(f"""
    SELECT payment_plan_days, COUNT(*) AS users, ROUND(100.0*AVG(event), 2) AS pct_event
    FROM {G} WHERE is_new_subscriber GROUP BY 1 ORDER BY 2 DESC LIMIT 6
""").df())

print("\n--- 5. Coverage of the labelled KKBox users ---")
print(con.execute(f"""
    SELECT COUNT(*) AS train_users,
           SUM((g.msno IS NOT NULL)::INT) AS found_in_survival_table
    FROM {TR} t LEFT JOIN {G} g USING (msno)
""").df())