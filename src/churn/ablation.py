from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src.config import ROOT, path
from src.db import get_con

SEED = 42
TARGETS = ["2016-08-01", "2016-09-01", "2016-10-01"]   # backtest months only
GAP_DAYS = 120
TRAIN_ROWS = 800_000
TOP_K_LEVELS = 10

SNAP = path("gold").as_posix() + "/snapshots"
NUM = ["days_to_expire", "payment_plan_days", "plan_list_price", "actual_amount_paid",
       "discount", "is_auto_renew", "last_is_cancel", "tenure_days", "tenure_truncated",
       "n_tx", "n_cancels", "n_discounted", "avg_paid", "n_tx_last_90d",
       "days_since_last_tx", "bonus_days", "bought_on_month_end",
       "age", "days_since_registration", "has_member_row"]
CAT = ["payment_method_id", "city", "gender", "registered_via"]

GROUPS = {
    "full": [],
    "no_profile": ["age", "days_since_registration", "has_member_row",
                   "city", "gender", "registered_via"],
    "no_history_totals": ["n_tx", "n_cancels", "n_discounted", "avg_paid",
                          "tenure_days", "tenure_truncated"],
    "no_bonus": ["bonus_days", "bought_on_month_end"],
    "no_price_payment": ["discount", "actual_amount_paid", "plan_list_price",
                         "avg_paid", "n_discounted", "payment_method_id"],
}

con = get_con()


def snap_file(d):
    return f"{SNAP}/snap_{d}.parquet"


def eligible(target):
    t = date.fromisoformat(target)
    days = [date(2016, m, 1) for m in range(1, 13)]
    return [d.isoformat() for d in days if d + timedelta(days=GAP_DAYS) <= t]


def file_list(dates):
    return "[" + ", ".join(f"'{snap_file(d)}'" for d in dates) + "]"


def load(dates, pct=100):
    cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
    where = f"WHERE hash(msno || CAST(snapshot_date AS VARCHAR)) % 100 < {pct}" if pct < 100 else ""
    return con.execute(f"""
        SELECT churn_90d, {', '.join(NUM)}, {cat_sql}
        FROM read_parquet({file_list(dates)}) {where}
    """).df()


def pick_pct(dates):
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet({file_list(dates)})").fetchone()[0]
    return int(min(100, max(1, np.ceil(100 * TRAIN_ROWS / n))))


def encode(df, levels):
    parts = {c: df[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = df[c].where(df[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


def drop_group(X, group):
    drop = [c for c in X.columns if c in group or c.split("__")[0] in group]
    return X.drop(columns=drop)


rows = []
for target in TARGETS:
    dates = eligible(target)[-3:]                      # the declared recent3 strategy
    print(f"\n=== {target} | training snapshots {dates[0]} .. {dates[-1]} ===", flush=True)
    tr = load(dates, pct=pick_pct(dates))
    te = load([target])
    levels = {c: tr[c].value_counts().head(TOP_K_LEVELS).index.tolist() for c in CAT}
    ytr, yte = tr["churn_90d"].to_numpy(), te["churn_90d"].to_numpy()
    Xtr, Xte = encode(tr, levels), encode(te, levels)
    del tr, te
    k = int(0.10 * len(yte))
    for name, group in GROUPS.items():
        a, b = drop_group(Xtr, group), drop_group(Xte, group)
        model = XGBClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
            n_jobs=2, random_state=SEED,
        )
        model.fit(a, ytr)
        p = model.predict_proba(b)[:, 1]
        top = yte[np.argsort(-p, kind="stable")[:k]]
        rows.append({
            "target": target, "variant": name, "n_features": a.shape[1],
            "roc_auc": round(roc_auc_score(yte, p), 4),
            "pr_auc": round(average_precision_score(yte, p), 4),
            "top10_recall": round(float(top.sum() / yte.sum()), 4),
        })
        print(f"  {name}: done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "churn_ablation.csv", index=False)
order = list(GROUPS)
for metric in ["roc_auc", "pr_auc", "top10_recall"]:
    pv = res.pivot(index="variant", columns="target", values=metric).loc[order]
    pv["mean"] = pv.mean(axis=1).round(4)
    print(f"\n--- {metric} (backtest months only) ---")
    print(pv.to_string())