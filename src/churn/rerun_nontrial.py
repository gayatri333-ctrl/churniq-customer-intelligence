import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src.config import ROOT, path
from src.db import get_con

SEED = 42
TARGETS = ["2016-08-01", "2016-09-01", "2016-10-01", "2016-11-01", "2016-12-01"]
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
TRIAL_SQL = "(COALESCE(plan_list_price, 0) = 0 AND payment_plan_days <= 7)"

con = get_con()


def eligible(target):
    t = date.fromisoformat(target)
    days = [date(2016, m, 1) for m in range(1, 13)]
    return [d.isoformat() for d in days if d + timedelta(days=GAP_DAYS) <= t]


def file_list(dates):
    return "[" + ", ".join(f"'{SNAP}/snap_{d}.parquet'" for d in dates) + "]"


def load(dates, pct=100):
    cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
    where = f"WHERE hash(msno || CAST(snapshot_date AS VARCHAR)) % 100 < {pct}" if pct < 100 else ""
    return con.execute(f"""
        SELECT churn_90d, {TRIAL_SQL} AS is_trial, {', '.join(NUM)}, {cat_sql}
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


def metrics(y, s):
    k = int(0.10 * len(y))
    top = y[np.argsort(-s, kind="stable")[:k]]
    return {
        "users": len(y), "prevalence": round(float(y.mean()), 4),
        "roc_auc": round(roc_auc_score(y, s), 4),
        "pr_auc": round(average_precision_score(y, s), 4),
        "top10_recall": round(float(top.sum() / y.sum()), 4),
    }


rows = []
for target in TARGETS:
    t0 = time.time()
    dates = eligible(target)[-3:]
    tr = load(dates, pct=pick_pct(dates))
    te = load([target])
    levels = {c: tr[c].value_counts().head(TOP_K_LEVELS).index.tolist() for c in CAT}
    ytr, y = tr["churn_90d"].to_numpy(), te["churn_90d"].to_numpy()
    model = XGBClassifier(
        n_estimators=120, learning_rate=0.08, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
        n_jobs=2, random_state=SEED,
    )
    model.fit(encode(tr, levels), ytr)
    p = model.predict_proba(encode(te, levels))[:, 1]
    rule = 2 * te["last_is_cancel"].fillna(0).to_numpy(float) \
        + (1 - te["is_auto_renew"].fillna(1).to_numpy(float))
    nt = ~te["is_trial"].to_numpy(dtype=bool)
    for pop, mask in [("all", np.ones(len(y), bool)), ("non_trial", nt)]:
        for name, s in [("model", p), ("rule", rule)]:
            rows.append({"target": target, "population": pop, "scorer": name,
                         **metrics(y[mask], s[mask])})
    print(f"{target}: trained on {dates[0]}..{dates[-1]} ({(time.time() - t0) / 60:.1f} min)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "churn_by_month_trial_split.csv", index=False)
for metric in ["roc_auc", "pr_auc", "top10_recall"]:
    print(f"\n--- {metric} ---")
    pv = res.pivot_table(index=["population", "scorer"], columns="target", values=metric)
    pv["mean"] = pv.mean(axis=1).round(4)
    print(pv.round(4).to_string())
print("\n--- prevalence ---")
print(res[res["scorer"] == "model"].pivot_table(
    index="population", columns="target", values="prevalence").to_string())