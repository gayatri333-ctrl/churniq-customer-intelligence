import joblib
import numpy as np
import pandas as pd
import shap

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
CHUNK = 50_000
HIGH_RISK_PCT = 0.80

LABELS = {
    "n_tx_last_90d": "transactions in last 90 days",
    "n_tx": "total transactions",
    "plan_list_price": "plan price",
    "is_auto_renew": "auto-renew setting",
    "actual_amount_paid": "amount paid",
    "payment_method_id": "payment method",
    "n_cancels": "past cancellations",
    "avg_paid": "average amount paid",
    "days_since_last_tx": "days since last transaction",
    "registered_via": "registration channel",
    "tenure_days": "tenure",
    "days_since_registration": "time since registration",
    "days_to_expire": "days until expiry",
    "bonus_days": "bonus days on plan",
    "payment_plan_days": "plan length",
    "last_is_cancel": "last transaction was a cancel",
    "discount": "discount on last payment",
}

art = joblib.load(ROOT / "models" / "xgb_churn90_final.joblib")
model, levels, NUM, CAT = art["model"], art["levels"], art["num"], art["cat"]

G = path("gold").as_posix()
con = get_con()
cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
feats = con.execute(f"""
    SELECT msno, {', '.join(NUM)}, {cat_sql}
    FROM read_parquet('{G}/snapshots/snap_{SNAPSHOT}.parquet')
""").df()
sc = con.execute(f"""
    SELECT msno, p_churn FROM read_parquet('{G}/customer_scores_{SNAPSHOT}.parquet')
""").df()
df = feats.merge(sc, on="msno", how="inner")
del feats, sc
cut = df["p_churn"].quantile(HIGH_RISK_PCT)
df = df[df["p_churn"] >= cut].reset_index(drop=True)
print(f"Explaining {len(df):,} users with predicted churn >= {cut:.3f}")


def encode(d):
    parts = {c: d[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = d[c].where(d[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


explainer = shap.TreeExplainer(model)
reasons, top1 = [], []
for i in range(0, len(df), CHUNK):
    part = df.iloc[i:i + CHUNK]
    X = encode(part)
    sv = np.asarray(explainer.shap_values(X))
    base = np.array([c.split("__")[0] for c in X.columns])
    names = list(pd.unique(base))
    grp = np.column_stack([sv[:, np.where(base == n)[0]].sum(axis=1) for n in names])
    order = np.argsort(-grp, axis=1)[:, :3]
    for r in range(len(part)):
        items = [(names[j], grp[r, j]) for j in order[r] if grp[r, j] > 0]
        reasons.append("; ".join(f"{LABELS.get(n, n)} (+{v:.2f})" for n, v in items)
                       or "no strong risk drivers")
        top1.append(LABELS.get(items[0][0], items[0][0]) if items else "none")
    print(f"  explained {min(i + CHUNK, len(df)):,} / {len(df):,}", flush=True)

out = df[["msno", "p_churn"]].copy()
out["top_reason"] = top1
out["reasons"] = reasons
out.to_parquet(path("gold") / f"reason_codes_{SNAPSHOT}.parquet", index=False)

act = pd.read_parquet(path("gold") / f"customer_actions_{SNAPSHOT}.parquet",
                      columns=["msno", "action"])
m = out.merge(act, on="msno", how="left")
for a, g in m.groupby("action"):
    print(f"\n--- {a} ({len(g):,} users): most common top reason (% of group) ---")
    print((g["top_reason"].value_counts(normalize=True).head(5) * 100).round(1).to_string())
print("\nSaved reason codes.")