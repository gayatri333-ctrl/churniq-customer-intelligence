import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

END = pd.Timestamp("2017-03-31")
G = path("gold").as_posix()
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

con = get_con()
raw = con.execute(f"""
    SELECT cohort_month, renewal_type, months_since_start AS k,
           users_observable AS observable, users_retained AS retained
    FROM '{G}/cohort_retention.parquet'
""").df()


def fully_observable(row):
    month_end = pd.Period(row["cohort_month"], "M").end_time.normalize()
    return month_end + pd.Timedelta(days=int(30 * row["k"] + 30)) <= END


raw = raw[raw.apply(fully_observable, axis=1)]

# overall cohort x month table
tot = raw.groupby(["cohort_month", "k"])[["observable", "retained"]].sum().reset_index()
tot["retention"] = tot["retained"] / tot["observable"]
pivot = tot.pivot(index="cohort_month", columns="k", values="retention").sort_index()
sizes = tot[tot["k"] == 1].set_index("cohort_month")["observable"]

print("\n--- Retention % by signup cohort (rows) and month since start (columns) ---")
show = (pivot[[c for c in [1, 2, 3, 6, 9, 12] if c in pivot.columns]] * 100).round(1)
show.insert(0, "users", sizes.reindex(show.index).astype("Int64"))
print(show.to_string())
pivot.round(4).to_csv(ROOT / "reports" / "cohort_retention_pivot.csv")

# consistency check against the Kaplan-Meier survival estimates
agg = raw.groupby("k")[["observable", "retained"]].sum()
agg["retention"] = agg["retained"] / agg["observable"]
print("\n--- All fully observable cohorts pooled (compare with KM: S(30)=0.609, S(90)=0.490, "
      "S(180)=0.439, S(365)=0.370) ---")
print(agg.loc[[k for k in [1, 3, 6, 12] if k in agg.index], "retention"].round(3).to_string())

# auto-renew vs manual
rt = raw.groupby(["renewal_type", "k"])[["observable", "retained"]].sum()
rt["retention"] = rt["retained"] / rt["observable"]
print("\n--- Pooled retention by renewal type ---")
print(rt["retention"].unstack("k")[[k for k in [1, 3, 6, 12] if k in rt.index.get_level_values("k")]]
      .round(3).to_string())

r3 = raw[raw["k"] == 3].groupby(["cohort_month", "renewal_type"])[["observable", "retained"]].sum()
r3["retention"] = r3["retained"] / r3["observable"]
print("\n--- Month-3 retention by cohort and renewal type ---")
print(r3["retention"].unstack("renewal_type").round(3).to_string())

# heatmap
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(pivot.values * 100, aspect="auto", cmap="viridis", vmin=0, vmax=100)
ax.set_xticks(range(pivot.shape[1]))
ax.set_xticklabels(pivot.columns)
ax.set_yticks(range(pivot.shape[0]))
ax.set_yticklabels(pivot.index, fontsize=8)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6,
                    color="black" if v > 0.6 else "white")
ax.set_xlabel("Months since first subscription (30-day months)")
ax.set_ylabel("Signup month")
ax.set_title("Share of new subscribers still subscribed")
fig.colorbar(im, ax=ax, label="% retained")
fig.tight_layout()
fig.savefig(FIG / "cohort_retention_heatmap.png", dpi=150)
print("\nSaved heatmap to reports/figures/cohort_retention_heatmap.png")