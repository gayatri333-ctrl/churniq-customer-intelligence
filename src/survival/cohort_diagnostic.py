import pandas as pd

from src.config import ROOT, path
from src.db import get_con

G = f"'{path('gold').as_posix()}/survival_table.parquet'"
con = get_con()

df = con.execute(f"""
    SELECT strftime(spell_start, '%Y-%m') AS cohort,
           COUNT(*) AS users,
           ROUND(100*AVG((payment_plan_days <= 7)::INT), 1) AS pct_plan_le7,
           ROUND(100*AVG(flag_zero_paid::INT), 1) AS pct_zero_paid,
           ROUND(100*AVG((discount > 0)::INT), 1) AS pct_discounted,
           ROUND(100*AVG(is_auto_renew::INT), 1) AS pct_auto,
           ROUND(100*AVG(has_member_row::INT), 1) AS pct_profile,
           ROUND(100*AVG((duration > 30)::INT), 1) AS ret_month1
    FROM {G}
    WHERE is_new_subscriber
      AND spell_start < DATE '2017-01-01'
      AND spell_start + 60 <= DATE '2017-03-31'
    GROUP BY 1 ORDER BY 1
""").df()

print(df.to_string(index=False))
print("\nCorrelation of month-1 retention with each composition column:")
print(df.drop(columns=["cohort", "users"]).corr()["ret_month1"].round(2).to_string())

df.to_csv(ROOT / "reports" / "cohort_composition.csv", index=False)
print("\nSaved reports/cohort_composition.csv")