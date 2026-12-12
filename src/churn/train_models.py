import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ROOT, path
from src.db import get_con

SEED = 42
TRAIN_USER_PCT = 40      # user-level sample of training snapshots (memory safety); 100 = all
TOP_K_LEVELS = 10

SNAP = path("gold").as_posix() + "/snapshots"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

NUM = ["days_to_expire", "payment_plan_days", "plan_list_price", "actual_amount_paid",
       "discount", "is_auto_renew", "last_is_cancel", "tenure_days", "tenure_truncated",
       "n_tx", "n_cancels", "n_discounted", "avg_paid", "n_tx_last_90d",
       "days_since_last_tx", "age", "days_since_registration", "has_member_row"]
CAT = ["payment_method_id", "city", "gender", "registered_via"]

con = get_con()


def load(pattern, pct=None):
    cat_sql = ", ".join(f"COALESCE(CAST({c} AS VARCHAR), 'missing') AS {c}" for c in CAT)
    where = f"WHERE hash(msno) % 100 < {pct}" if pct else ""
    df = con.execute(f"""
        SELECT churn_90d, {', '.join(NUM)}, {cat_sql}
        FROM read_parquet('{SNAP}/{pattern}') {where}
    """).df()
    return df


def encode(df, levels):
    parts = {c: df[c].to_numpy(dtype="float32") for c in NUM}
    for c in CAT:
        v = df[c].where(df[c].isin(levels[c]), "other")
        for lvl in levels[c] + ["other"]:
            parts[f"{c}__{lvl}"] = (v == lvl).to_numpy(dtype="float32")
    return pd.DataFrame(parts)


def rule_score(X):
    return (2 * X["last_is_cancel"].fillna(0) + (1 - X["is_auto_renew"].fillna(1))).to_numpy()


def evaluate(name, split, y, p, is_prob=True):
    k = int(0.10 * len(y))
    top = y[np.argsort(-p, kind="stable")[:k]]
    return {
        "model": name, "split": split, "rows": len(y),
        "prevalence": round(float(y.mean()), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "recall_top10pct": round(float(top.sum() / y.sum()), 4),
        "precision_top10pct": round(float(top.mean()), 4),
        "brier": round(brier_score_loss(y, np.clip(p, 0, 1)), 4) if is_prob else np.nan,
        "mean_predicted": round(float(p.mean()), 4) if is_prob else np.nan,
    }


# ---- load and encode one split at a time (4 GB RAM) ----
print("Loading train ...")
tr = load("train_*.parquet", TRAIN_USER_PCT)
levels = {c: tr[c].value_counts().head(TOP_K_LEVELS).index.tolist() for c in CAT}
ytr = tr["churn_90d"].to_numpy()
Xtr = encode(tr, levels)
del tr

print("Loading valid ...")
va = load("valid_*.parquet")
yva = va["churn_90d"].to_numpy()
Xva = encode(va, levels)
del va

print("Loading test ...")
te = load("test_*.parquet")
yte = te["churn_90d"].to_numpy()
Xte = encode(te, levels)
del te

print(f"train {len(ytr):,} (churn {ytr.mean():.3f}) | valid {len(yva):,} ({yva.mean():.3f}) "
      f"| test {len(yte):,} ({yte.mean():.3f}) | features {Xtr.shape[1]}")

results = []
probs = {}

# ---- 1. simple rule baseline ----
for split, X, y in [("valid", Xva, yva), ("test", Xte, yte)]:
    results.append(evaluate("rule: cancel flag + manual renewal", split, y, rule_score(X), is_prob=False))


# ---- 2. logistic regression ----
def add_flags(X):
    X = X.copy()
    for c in ["age", "days_since_registration"]:
        X[c + "_missing"] = X[c].isna().astype("float32")
    return X


print("Training logistic regression ...")
Xtr_l = add_flags(Xtr)
med = Xtr_l.median()
Xtr_l = Xtr_l.fillna(med)
scaler = StandardScaler().fit(Xtr_l)
lr = LogisticRegression(max_iter=300)
lr.fit(scaler.transform(Xtr_l), ytr)
del Xtr_l
for split, X, y in [("valid", Xva, yva), ("test", Xte, yte)]:
    p = lr.predict_proba(scaler.transform(add_flags(X).fillna(med)))[:, 1]
    probs[("logreg", split)] = p
    results.append(evaluate("logistic regression", split, y, p))

# ---- 3. XGBoost (early stopping on VALID only; test is never used for tuning) ----
print("Training XGBoost ...")
xgb = XGBClassifier(
    n_estimators=600, learning_rate=0.08, max_depth=6, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=50, tree_method="hist",
    n_jobs=2, eval_metric="aucpr", early_stopping_rounds=30, random_state=SEED,
)
xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=50)
print("XGBoost best iteration:", xgb.best_iteration)
for split, X, y in [("valid", Xva, yva), ("test", Xte, yte)]:
    p = xgb.predict_proba(X)[:, 1]
    probs[("xgboost", split)] = p
    results.append(evaluate("xgboost", split, y, p))

# ---- report ----
res = pd.DataFrame(results)
print("\n--- Metrics ---")
print(res.to_string(index=False))
res.to_csv(ROOT / "reports" / "churn_metrics.csv", index=False)

imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
print("\n--- XGBoost top 15 features by gain ---")
print(imp.head(15).round(1))
imp.head(20).to_csv(ROOT / "reports" / "xgb_feature_importance.csv", header=["gain"])

fig, ax = plt.subplots(figsize=(6, 6))
for name in ["logreg", "xgboost"]:
    frac, mean_p = calibration_curve(yte, probs[(name, "test")], n_bins=10, strategy="quantile")
    ax.plot(mean_p, frac, marker="o", label=name)
ax.plot([0, 0.6], [0, 0.6], "k--", label="perfect")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed churn rate")
ax.set_title("Calibration on the test snapshot (2016-12-01)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "calibration_test.png", dpi=150)

joblib.dump(xgb, ROOT / "models" / "xgb_churn90.joblib")
print("\nSaved metrics, feature importance, calibration plot and model.")