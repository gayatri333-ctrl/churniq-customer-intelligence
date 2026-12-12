from src.config import path
from src.db import get_con

P = path("parquet").as_posix()
con = get_con()

print("\n--- Churn labels (train) ---")
print(con.execute(f"""
    SELECT is_churn, COUNT(*) AS users,
           ROUND(100.0*COUNT(*)/SUM(COUNT(*)) OVER (), 2) AS pct
    FROM '{P}/train.parquet' GROUP BY is_churn ORDER BY is_churn
""").df())

for t in ["transactions", "transactions_v2"]:
    print(f"\n--- {t} ---")
    print(con.execute(f"""
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT msno) AS users,
               MIN(transaction_date) AS first_date,
               MAX(transaction_date) AS last_date
        FROM '{P}/{t}.parquet'
    """).df())

print("\n--- Members ---")
print(con.execute(f"SELECT COUNT(*) AS rows FROM '{P}/members_v3.parquet'").df())

print("\n--- Transaction columns ---")
print(con.execute(f"DESCRIBE SELECT * FROM '{P}/transactions.parquet'").df())