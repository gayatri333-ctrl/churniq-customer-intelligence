import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from src.config import ROOT, path
from src.db import get_con

G = f"'{path('gold').as_posix()}/survival_table.parquet'"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TIMES = [30, 60, 90, 180, 365]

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


def km_report(col, title, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = []
    for name, g in df.groupby(col):
        kmf = KaplanMeierFitter()
        kmf.fit(g["duration"], g["event"], label=f"{name} (n={len(g):,})")
        kmf.plot_survival_function(ax=ax)
        s = kmf.survival_function_at_times(TIMES).values
        row = {col: name, "users": len(g)}
        row.update({f"S({t})": round(float(v), 3) for t, v in zip(TIMES, s)})
        row["median_days"] = kmf.median_survival_time_
        rows.append(row)
    ax.set_title(title)
    ax.set_xlabel("Days since first subscription")
    ax.set_ylabel("Share still subscribed")
    ax.set_xlim(0, 400)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)

    lr = multivariate_logrank_test(df["duration"], df[col], df["event"])
    print(f"\n--- KM by {col} ---")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"log-rank chi2 = {lr.test_statistic:,.0f}, p = {lr.p_value:.3g}")


# Overall curve
kmf = KaplanMeierFitter().fit(df["duration"], df["event"], label="All new subscribers")
s = kmf.survival_function_at_times(TIMES).values
print("\n--- KM overall ---")
print({f"S({t})": round(float(v), 3) for t, v in zip(TIMES, s)})
print("median days:", kmf.median_survival_time_)
fig, ax = plt.subplots(figsize=(8, 5))
kmf.plot_survival_function(ax=ax)
ax.set_title("Kaplan-Meier: all new subscribers")
ax.set_xlabel("Days since first subscription")
ax.set_ylabel("Share still subscribed")
ax.set_xlim(0, 400)
fig.tight_layout()
fig.savefig(FIG / "km_overall.png", dpi=150)
plt.close(fig)

km_report("renew", "Survival by auto-renew status", "km_by_auto_renew.png")
km_report("plan_group", "Survival by first plan length", "km_by_plan_length.png")
km_report("profile", "Survival by profile availability", "km_by_profile.png")