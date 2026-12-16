import json

import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
G = path("gold").as_posix()
REPORTS = ROOT / "reports"
OUT = path("gold") / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)

need = [f"customer_scores_{SNAPSHOT}.parquet", f"customer_actions_{SNAPSHOT}.parquet",
        f"reason_codes_{SNAPSHOT}.parquet", "survival_table.parquet", "cohort_retention.parquet"]
missing = [n for n in need if not (path("gold") / n).exists()]
if missing:
    raise SystemExit(f"STOP: missing input files in data/gold: {missing}")

scores = pd.read_parquet(f"{G}/customer_scores_{SNAPSHOT}.parquet")
actions = pd.read_parquet(f"{G}/customer_actions_{SNAPSHOT}.parquet", columns=["msno", "action"])
reasons = pd.read_parquet(f"{G}/reason_codes_{SNAPSHOT}.parquet",
                          columns=["msno", "top_reason", "top_reason_value", "reasons"])
assert len(scores) == len(actions), "scores and actions have different row counts"

df = scores.merge(actions, on="msno", how="left").merge(reasons, on="msno", how="left")
assert len(df) == len(scores), "merge changed the row count"
df["has_reason_code"] = df["reasons"].notna()
df["is_trial"] = df["is_trial"].astype(bool)
df.to_parquet(OUT / "customers.parquet", index=False)
print(f"Customer table: {len(df):,} rows, {df['has_reason_code'].sum():,} with reason codes")

# headline numbers computed from the data (never typed in by hand)
seg = df.groupby("value_risk_segment").agg(
    users=("msno", "size"), value_at_risk=("value_at_risk", "sum"),
    mean_p=("p_churn", "mean"), actual=("churn_90d", "mean"))
act = df.groupby("action").agg(
    users=("msno", "size"), observed_churn=("churn_90d", "mean"),
    value_at_risk=("value_at_risk", "sum"))

summary = {
    "snapshot": SNAPSHOT,
    "users": int(len(df)),
    "mean_predicted_churn": round(float(df["p_churn"].mean()), 4),
    "actual_churn": round(float(df["churn_90d"].mean()), 4),
    "total_value_at_risk": round(float(df["value_at_risk"].sum())),
    "trial_users": int(df["is_trial"].sum()),
    "trial_actual_churn": round(float(df.loc[df["is_trial"], "churn_90d"].mean()), 4),
    "segments": json.loads(seg.round(4).to_json(orient="index")),
    "actions": json.loads(act.round(4).to_json(orient="index")),
    "caveat": "Dashboard scores are out-of-time predictions with known outcomes for "
              "1 Nov 2016. Money figures are renewal-value estimates, not forecasts.",
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k not in ("segments", "actions")}, indent=2))
print("\nActions:")
print(act.round(3).to_string())
print(f"\nSaved: {OUT / 'customers.parquet'} and {OUT / 'summary.json'}")

# ---- MLflow tracking (optional: a failure here never affects the dashboard data) ----
try:
    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment("churniq")
    with mlflow.start_run(run_name=f"dashboard-data-{SNAPSHOT}"):
        mlflow.log_params({"snapshot": SNAPSHOT, "strategy": "recent3",
                           "train_snapshots": "2016-05-01,2016-06-01,2016-07-01",
                           "annual_discount": 0.10, "horizon_months": 12})
        mlflow.log_metrics({"users": float(len(df)),
                            "mean_predicted_churn": float(df["p_churn"].mean()),
                            "actual_churn": float(df["churn_90d"].mean()),
                            "total_value_at_risk": float(df["value_at_risk"].sum()),
                            "trial_users": float(df["is_trial"].sum())})
        f = REPORTS / "churn_by_month_trial_split.csv"
        if f.exists():
            r = pd.read_csv(f)
            m = r[(r["scorer"] == "model") & (r["population"] == "non_trial")]
            for _, row in m.iterrows():
                mlflow.log_metric(f"non_trial_roc_auc_{row['target']}", float(row["roc_auc"]))
            mlflow.log_metric("non_trial_roc_auc_mean", float(m["roc_auc"].mean()))
        for fname in ["churn_by_month_trial_split.csv", "churn_final_test.csv",
                      "churn_ablation.csv", "cox_hazard_ratios.csv",
                      "cox_hazard_ratios_by_window.csv", "shap_importance.csv",
                      "value_segments.csv", "action_summary.csv"]:
            if (REPORTS / fname).exists():
                mlflow.log_artifact(str(REPORTS / fname))
        mlflow.log_artifact(str(OUT / "summary.json"))
    print("\nLogged to MLflow experiment 'churniq' (database: mlflow.db).")
except Exception as e:
    print(f"\nMLflow logging skipped ({type(e).__name__}: {e})")
    print("The dashboard data above was saved successfully.")