import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from src.config import ROOT, path
from src.db import get_con

N_SAMPLE = 300_000   # set to None to use all new subscribers
SEED = 42

G = f"'{path('gold').as_posix()}/survival_table.parquet'"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

con = get_con()
df = con.execute(f"""
    SELECT duration, event, payment_method_id, payment_plan_days,
           is_auto_renew,
           (discount > 0)::INT AS has_discount,
           flag_zero_paid::INT AS zero_paid,
           has_member_row::INT AS has_profile
    FROM {G}
    WHERE is_new_subscriber
""").df()
print(f"New subscribers loaded: {len(df):,}")

if N_SAMPLE and len(df) > N_SAMPLE:
    df = df.sample(n=N_SAMPLE, random_state=SEED)
print(f"Rows used for Cox: {len(df):,}")

# Strata: plan-length group (0 = 0 days, 1 = 1-7, 2 = 8-31, 3 = 32+)
df["plan_group"] = pd.cut(
    df["payment_plan_days"], bins=[-np.inf, 0, 7, 31, np.inf], labels=[0, 1, 2, 3]
).astype(int)

# Payment method: top 5 by users, everything else = "other". Most common = reference.
df["payment_method_id"] = df["payment_method_id"].fillna(-1).astype(int).astype(str)
top = df["payment_method_id"].value_counts().head(5).index.tolist()
df["pay"] = np.where(df["payment_method_id"].isin(top), df["payment_method_id"], "other")
dummies = pd.get_dummies(df["pay"], prefix="pay").astype(int)
dummies = dummies.drop(columns=[f"pay_{top[0]}"])
print(f"Payment method reference group: {top[0]}")

model_df = pd.concat(
    [df[["duration", "event", "plan_group", "is_auto_renew",
         "has_discount", "zero_paid", "has_profile"]], dummies],
    axis=1,
)

cph = CoxPHFitter(penalizer=0.001)   # tiny ridge for numerical stability
cph.fit(model_df, duration_col="duration", event_col="event",
        strata=["plan_group"], show_progress=True)

summary = cph.summary[
    ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
].round(3)
summary.columns = ["hazard_ratio", "ci_low", "ci_high", "p"]
print("\n--- Cox hazard ratios (stratified by plan length) ---")
print(summary)
print(f"\nConcordance index (in-sample): {cph.concordance_index_:.4f}")
summary.to_csv(OUT / "cox_hazard_ratios.csv")

print("\n--- Proportional hazards test (50k-row subsample, refit) ---")
try:
    sub = model_df.sample(n=min(50_000, len(model_df)), random_state=SEED)
    cph_sub = CoxPHFitter(penalizer=0.001)
    cph_sub.fit(sub, duration_col="duration", event_col="event", strata=["plan_group"])
    res = proportional_hazard_test(cph_sub, sub, time_transform="rank")
    print(res.summary.round(4))
except Exception as e:
    print("PH test failed:", e)