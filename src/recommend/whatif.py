import joblib
import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
SHARES = [0.10, 0.20, 0.30]        # share of manual users converted to auto-renew (assumption)
REALISATION = [1.00, 0.50, 0.25]   # how much of the model-implied effect really happens (assumption)
SAVE_RATES = [0.05, 0.10, 0.20]    # outreach save rates (assumption)

art = joblib.load(ROOT / "models" / "xgb_churn90_final.joblib")
model, levels, NUM, CAT = art["model"], art["levels"], art["num"], art["cat"]

G = path("gold").as_posix()
con = get_con()
cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
df = con.execute(f"""
    SELECT msno, {', '.join(NUM)}, {cat_sql}
    FROM read_parquet('{G}/snapshots/snap_{SNAPSHOT}.parquet')
""").df()
sc = con.execute(f"""
    SELECT msno, value_if_renewed FROM read_parquet('{G}/customer_scores_{SNAPSHOT}.parquet')
""").df()
df = df.merge(sc, on="msno", how="inner")
W = df["value_if_renewed"].to_numpy(dtype=float)


def encode(d):
    parts = {c: d[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = d[c].where(d[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


p_old = model.predict_proba(encode(df))[:, 1]
total_var = float((p_old * W).sum())
print(f"Users {len(df):,} | mean predicted churn {p_old.mean():.4f} | "
      f"total value at risk {total_var:,.0f} (currency units)")

# ---- Scenario A: manual-renewal users switch to auto-renew ----
manual = (df["is_auto_renew"].astype(float) == 0).to_numpy()
m = df[manual].copy()
m["is_auto_renew"] = 1
p_auto = model.predict_proba(encode(m))[:, 1]
delta = p_old[manual] - p_auto
Wm = W[manual]
print(f"\n--- A. Manual-renewal users ({manual.sum():,}, {manual.mean():.1%} of users) ---")
print(f"mean predicted churn: now {p_old[manual].mean():.3f} -> if auto-renew {p_auto.mean():.3f}")
print(f"users whose predicted risk falls: {(delta > 0).mean():.1%}")

rows = []
for s in SHARES:
    for r in REALISATION:
        rows.append({
            "share_converted": s, "effect_realised": r,
            "churners_avoided": round(s * r * float(delta.sum())),
            "value_saved": round(s * r * float((delta * Wm).sum())),
            "pct_of_value_at_risk": round(100 * s * r * float((delta * Wm).sum()) / total_var, 2),
        })
sa = pd.DataFrame(rows)
print("\n--- Scenario A results (model-implied, NOT causal) ---")
print(sa.to_string(index=False))
sa.to_csv(ROOT / "reports" / "whatif_auto_renew.csv", index=False)

# ---- Scenario B: outreach to the top 10% by value at risk ----
var = p_old * W
k = int(0.10 * len(df))
idx = np.argsort(-var, kind="stable")[:k]
print(f"\n--- B. Outreach to the top 10% by value at risk ({k:,} users) ---")
print(f"share of total value at risk in this group: {var[idx].sum() / total_var:.1%}")
print(f"mean value at risk per contacted user: {var[idx].mean():,.0f}")
rows = []
for sr in SAVE_RATES:
    rows.append({
        "assumed_save_rate": sr,
        "value_recovered": round(sr * float(var[idx].sum())),
        "break_even_cost_per_contact": round(sr * float(var[idx].mean()), 1),
    })
sb = pd.DataFrame(rows)
print(sb.to_string(index=False))
sb.to_csv(ROOT / "reports" / "whatif_outreach.csv", index=False)