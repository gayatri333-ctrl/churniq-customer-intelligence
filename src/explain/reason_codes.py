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
    "tenure_days": "tenure (days)",
    "days_since_registration": "days since registration",
    "days_to_expire": "days until expiry",
    "bonus_days": "bonus days on plan",
    "payment_plan_days": "plan length (days)",
    "last_is_cancel": "last transaction was a cancel",
    "discount": "discount on last payment",
}
ON_OFF = {"is_auto_renew"}
YES_NO = {"last_is_cancel", "has_member_row", "tenure_truncated", "bought_on_month_end"}


def fmt(name, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, str):
        return v
    v = float(v)
    if name in ON_OFF:
        return "on" if v == 1 else "off"
    if name in YES_NO:
        return "yes" if v == 1 else "no"
    return str(int(v)) if v == int(v) else f"{v:.1f}"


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
reasons, top_label, top_name, top_value = [], [], [], []
for i in range(0, len(df), CHUNK):
    part = df.iloc[i:i + CHUNK]
    X = encode(part)
    sv = np.asarray(explainer.shap_values(X))
    base = np.array([c.split("__")[0] for c in X.columns])
    names = list(pd.unique(base))
    grp = np.column_stack([sv[:, np.where(base == n)[0]].sum(axis=1) for n in names])
    order = np.argsort(-grp, axis=1)[:, :3]
    vals = {n: part[n].to_numpy() for n in names}
    for r in range(len(part)):
        items = [(names[j], grp[r, j]) for j in order[r] if grp[r, j] > 0]
        reasons.append("; ".join(
            f"{LABELS.get(n, n)} = {fmt(n, vals[n][r])} (+{s:.2f})" for n, s in items
        ) or "no strong risk drivers")
        if items:
            n0 = items[0][0]
            top_label.append(LABELS.get(n0, n0))
            top_name.append(n0)
            top_value.append(fmt(n0, vals[n0][r]))
        else:
            top_label.append("none")
            top_name.append("none")
            top_value.append("")
    print(f"  explained {min(i + CHUNK, len(df)):,} / {len(df):,}", flush=True)

out = df[["msno", "p_churn"]].copy()
out["top_reason"] = top_label
out["top_reason_value"] = top_value
out["reasons"] = reasons
out.to_parquet(path("gold") / f"reason_codes_{SNAPSHOT}.parquet", index=False)

act = pd.read_parquet(path("gold") / f"customer_actions_{SNAPSHOT}.parquet",
                      columns=["msno", "action"])
m = out.merge(act, on="msno", how="left")
for a, g in m.groupby("action"):
    print(f"\n--- {a} ({len(g):,} users): most common top reason (% of group) ---")
    print((g["top_reason"].value_counts(normalize=True).head(5) * 100).round(1).to_string())

# direction check: is the user's value for the top feature higher or lower than other explained users?
print("\n--- Direction check: median feature value for users where it is the top reason vs all explained users ---")
tn = pd.Series(top_name)
for name in tn.value_counts().head(5).index:
    if name == "none" or not pd.api.types.is_numeric_dtype(df[name]):
        continue
    sel = (tn == name).to_numpy()
    print(f"{LABELS.get(name, name)}: top-reason users median {df.loc[sel, name].median():.1f} "
          f"(n={sel.sum():,}) vs all explained {df[name].median():.1f}")

print("\n--- Example reason strings ---")
print(out[["p_churn", "reasons"]].sample(8, random_state=1).to_string(index=False))
print("\nSaved reason codes.")