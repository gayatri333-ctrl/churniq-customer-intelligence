import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from src.config import ROOT, path
from src.db import get_con

SEED = 42
TARGETS = ["2016-08-01", "2016-09-01", "2016-10-01"]   # Nov = untouched final test, Dec = inspected
STRATEGIES = ["all_expanding", "recent3", "all_no_cohort"]
GAP_DAYS = 120          # 90-day window + 30-day grace: labels are known only after this
TRAIN_ROWS = 800_000    # user-level sample of the training rows (4 GB RAM)
TOP_K_LEVELS = 10

SNAP = path("gold").as_posix() + "/snapshots"
NUM = ["days_to_expire", "payment_plan_days", "plan_list_price", "actual_amount_paid",
       "discount", "is_auto_renew", "last_is_cancel", "tenure_days", "tenure_truncated",
       "n_tx", "n_cancels", "n_discounted", "avg_paid", "n_tx_last_90d",
       "days_since_last_tx", "bonus_days", "bought_on_month_end",
       "age", "days_since_registration", "has_member_row"]
CAT = ["payment_method_id", "city", "gender", "registered_via"]
COHORT_SQL = ("COALESCE(payment_plan_days BETWEEN 28 AND 31 AND bonus_days > 7 "
              "AND bought_on_month_end = 1, FALSE)")

con = get_con()


def snap_file(d):
    return f"{SNAP}/snap_{d}.parquet"


def eligible(target):
    t = date.fromisoformat(target)
    days = [date(2016, m, 1) for m in range(1, 13)]
    return [d.isoformat() for d in days if d + timedelta(days=GAP_DAYS) <= t]


def file_list(dates):
    return "[" + ", ".join(f"'{snap_file(d)}'" for d in dates) + "]"


def load(dates, pct=100, exclude_cohort=False):
    cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
    conds = []
    if pct < 100:
        conds.append(f"hash(msno || CAST(snapshot_date AS VARCHAR)) % 100 < {pct}")
    if exclude_cohort:
        conds.append(f"NOT {COHORT_SQL}")
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    return con.execute(f"""
        SELECT churn_90d, {COHORT_SQL} AS in_cohort, {', '.join(NUM)}, {cat_sql}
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


def summarize(target, strategy, y, p, coh, is_prob=True):
    nc = ~coh
    k = int(0.10 * len(y))
    top = y[np.argsort(-p, kind="stable")[:k]]
    prev = float(y.mean())
    row = {
        "target": target, "strategy": strategy, "prevalence": round(prev, 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "top10_recall": round(float(top.sum() / y.sum()), 4),
        "roc_auc_non_cohort": round(roc_auc_score(y[nc], p[nc]), 4),
        "pr_auc_non_cohort": round(average_precision_score(y[nc], p[nc]), 4),
        "cohort_users": int(coh.sum()),
        "cohort_prevalence": round(float(y[coh].mean()), 4) if coh.any() else np.nan,
    }
    if is_prob:
        row.update({
            "mean_pred": round(float(p.mean()), 4),
            "brier": round(brier_score_loss(y, np.clip(p, 0, 1)), 4),
            "brier_constant": round(prev * (1 - prev), 4),
            "mean_pred_cohort": round(float(p[coh].mean()), 4) if coh.any() else np.nan,
        })
    return row


rows = []
for target in TARGETS:
    elig = eligible(target)
    print(f"\n=== Target {target} | eligible training snapshots: {elig[0]} .. {elig[-1]} ===", flush=True)
    te = load([target])
    y = te["churn_90d"].to_numpy()
    coh = te["in_cohort"].to_numpy(dtype=bool)

    rule = 2 * te["last_is_cancel"].fillna(0).to_numpy(dtype=float) \
        + (1 - te["is_auto_renew"].fillna(1).to_numpy(dtype=float))
    rows.append(summarize(target, "rule", y, rule, coh, is_prob=False))

    for strat in STRATEGIES:
        t0 = time.time()
        dates = elig[-3:] if strat == "recent3" else elig
        excl = strat == "all_no_cohort"
        tr = load(dates, pct=pick_pct(dates), exclude_cohort=excl)
        levels = {c: tr[c].value_counts().head(TOP_K_LEVELS).index.tolist() for c in CAT}
        ytr = tr["churn_90d"].to_numpy()
        Xtr = encode(tr, levels)
        del tr
        model = XGBClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
            n_jobs=2, random_state=SEED,
        )
        model.fit(Xtr, ytr)
        p = model.predict_proba(encode(te, levels))[:, 1]
        rows.append(summarize(target, strat, y, p, coh))
        print(f"  {strat}: trained on {len(ytr):,} rows ({ytr.mean():.3f} churn), "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        del Xtr, model

res = pd.DataFrame(rows)
res.to_csv(ROOT / "reports" / "churn_backtest.csv", index=False)

print("\n--- Ranking quality ---")
print(res[["target", "strategy", "prevalence", "roc_auc", "pr_auc", "top10_recall",
           "roc_auc_non_cohort", "pr_auc_non_cohort"]].to_string(index=False))
print("\n--- Calibration and the cohort ---")
print(res[["target", "strategy", "mean_pred", "prevalence", "brier", "brier_constant",
           "cohort_users", "cohort_prevalence", "mean_pred_cohort"]].to_string(index=False))