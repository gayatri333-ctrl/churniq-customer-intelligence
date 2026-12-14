import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
N_SAMPLE = 30_000

art = joblib.load(ROOT / "models" / "xgb_churn90_final.joblib")
model, levels, NUM, CAT = art["model"], art["levels"], art["num"], art["cat"]
print("Model was trained on snapshots:", art["train_snapshots"])

con = get_con()
cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
f = path("gold").as_posix() + f"/snapshots/snap_{SNAPSHOT}.parquet"
df = con.execute(f"""
    SELECT churn_90d, {', '.join(NUM)}, {cat_sql}
    FROM read_parquet('{f}')
    ORDER BY hash(msno) LIMIT {N_SAMPLE}
""").df()
y = df["churn_90d"].to_numpy()


def encode(d):
    parts = {c: d[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = d[c].where(d[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


X = encode(df)
sv = np.asarray(shap.TreeExplainer(model).shap_values(X))

# one SHAP value per original feature (sum its one-hot columns)
base = np.array([c.split("__")[0] for c in X.columns])
G = pd.DataFrame({b: sv[:, np.where(base == b)[0]].sum(axis=1) for b in pd.unique(base)})
imp = G.abs().mean().sort_values(ascending=False)

print(f"\n--- Top 15 features by mean |SHAP| (log-odds), {SNAPSHOT} sample of {len(df):,} ---")
print(imp.head(15).round(4).to_string())
imp.to_csv(ROOT / "reports" / "shap_importance.csv", header=["mean_abs_shap"])

fig, ax = plt.subplots(figsize=(7, 6))
imp.head(15)[::-1].plot.barh(ax=ax)
ax.set_xlabel("Mean |SHAP| (log-odds of 90-day churn)")
ax.set_title("What the final churn model relies on")
fig.tight_layout()
(ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "reports" / "figures" / "shap_importance.png", dpi=150)

# friction candidates: does the model push risk up when the condition is present?
cands = {
    "manual renewal (is_auto_renew = 0)": ("is_auto_renew", df["is_auto_renew"].astype(float) == 0),
    "latest payment below list price": ("discount", df["discount"].astype(float) > 0),
    "last transaction was a cancel": ("last_is_cancel", df["last_is_cancel"].astype(float) == 1),
    "no member profile": ("has_member_row", df["has_member_row"].astype(float) == 0),
    "plan of 7 days or less": ("payment_plan_days", df["payment_plan_days"].astype(float) <= 7),
}
rows = []
for name, (grp, m) in cands.items():
    m = m.to_numpy()
    rows.append({
        "candidate": name,
        "share_of_users": round(float(m.mean()), 3),
        "churn_if_present": round(float(y[m].mean()), 3) if m.any() else np.nan,
        "churn_if_absent": round(float(y[~m].mean()), 3),
        "shap_if_present": round(float(G[grp][m].mean()), 3) if m.any() else np.nan,
        "shap_if_absent": round(float(G[grp][~m].mean()), 3),
    })
print("\n--- Friction candidates: observed churn vs what the model does ---")
print(pd.DataFrame(rows).to_string(index=False))

pm = df["payment_method_id"].where(df["payment_method_id"].isin(levels["payment_method_id"]), "other")
t = (pd.DataFrame({"method": pm, "churn": y, "shap": G["payment_method_id"]})
     .groupby("method").agg(users=("churn", "size"), churn=("churn", "mean"), mean_shap=("shap", "mean"))
     .round(3).sort_values("users", ascending=False))
print("\n--- Payment method: observed churn and mean SHAP ---")
print(t.to_string())