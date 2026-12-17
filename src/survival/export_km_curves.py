import pandas as pd
from lifelines import KaplanMeierFitter

from src.config import ROOT, path
from src.db import get_con

G = f"'{path('gold').as_posix()}/survival_table.parquet'"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
GRID = list(range(0, 401))
KEY_DAYS = [30, 60, 90, 180, 365]

con = get_con()
df = con.execute(f"""
    SELECT duration, event,
           CASE WHEN payment_plan_days <= 0 THEN '0 days'
                WHEN payment_plan_days <= 7 THEN '1-7 days'
                WHEN payment_plan_days <= 31 THEN '8-31 days'
                ELSE '32+ days' END AS plan_group,
           CASE WHEN is_auto_renew = 1 THEN 'auto-renew' ELSE 'manual' END AS renew,
           CASE WHEN has_member_row THEN 'has profile' ELSE 'no profile' END AS profile
    FROM {G} WHERE is_new_subscriber
""").df()
print(f"New subscribers: {len(df):,}")

curve_rows, summary_rows = [], []


def add(kind, name, g):
    kmf = KaplanMeierFitter().fit(g["duration"], g["event"])
    s = kmf.survival_function_at_times(GRID).to_numpy()
    for day, v in zip(GRID, s):
        curve_rows.append({"kind": kind, "group": name, "day": day, "survival": float(v)})
    at = kmf.survival_function_at_times(KEY_DAYS).to_numpy()
    row = {"kind": kind, "group": name, "users": len(g)}
    row.update({f"S({d})": round(float(v), 4) for d, v in zip(KEY_DAYS, at)})
    row["median_days"] = kmf.median_survival_time_
    summary_rows.append(row)
    print(f"  fitted {kind}: {name} ({len(g):,} users)", flush=True)


add("All new subscribers", "All new subscribers", df)
for kind, col in [("Auto-renew setting", "renew"),
                  ("First plan length", "plan_group"),
                  ("Member profile", "profile")]:
    for name, g in df.groupby(col):
        add(kind, name, g)

pd.DataFrame(curve_rows).to_csv(OUT / "km_curves.csv", index=False)
summ = pd.DataFrame(summary_rows)
summ.to_csv(OUT / "km_summary.csv", index=False)
print("\n--- KM summary ---")
print(summ.to_string(index=False))
print("\nSaved reports/km_curves.csv and reports/km_summary.csv")