import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from src.config import ROOT, path
from src.db import get_con

N_SAMPLE = 300_000
SEED = 42
WINDOWS = [(0, 30), (30, 90), (90, 365)]
MIN_EVENTS_PER_STRATUM = 200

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

if N_SAMPLE and len(df) > N_SAMPLE:
    df = df.sample(n=N_SAMPLE, random_state=SEED)
print(f"Rows used: {len(df):,}")

df["plan_group"] = pd.cut(
    df["payment_plan_days"], bins=[-np.inf, 0, 7, 31, np.inf], labels=[0, 1, 2, 3]
).astype(int)

df["payment_method_id"] = df["payment_method_id"].fillna(-1).astype(int).astype(str)
top = df["payment_method_id"].value_counts().head(5).index.tolist()
df["pay"] = np.where(df["payment_method_id"].isin(top), df["payment_method_id"], "other")
dummies = pd.get_dummies(df["pay"], prefix="pay").astype(int)
dummies = dummies.drop(columns=[f"pay_{top[0]}"])
print(f"Payment method reference group: {top[0]}")

feature_cols = ["is_auto_renew", "has_discount", "zero_paid", "has_profile"] + list(dummies.columns)
base = pd.concat(
    [df[["duration", "event", "plan_group", "is_auto_renew",
         "has_discount", "zero_paid", "has_profile"]], dummies],
    axis=1,
)

tables, info = {}, []
for a, b in WINDOWS:
    label = f"day {a}-{b}"
    w = base[base["duration"] > a].copy()
    w["entry"] = a
    w["dur_w"] = np.minimum(w["duration"], b)
    w["event_w"] = ((w["event"] == 1) & (w["duration"] <= b)).astype(int)

    # drop plan-length groups with too few events in this window
    ev = w.groupby("plan_group")["event_w"].sum()
    keep = ev[ev >= MIN_EVENTS_PER_STRATUM].index
    w = w[w["plan_group"].isin(keep)]

    covs = [c for c in feature_cols if w[c].nunique() > 1]
    cols = ["dur_w", "event_w", "plan_group"] + covs + (["entry"] if a > 0 else [])

    cph = CoxPHFitter(penalizer=0.001)
    cph.fit(
        w[cols], duration_col="dur_w", event_col="event_w",
        entry_col="entry" if a > 0 else None, strata=["plan_group"],
    )
    tables[label] = cph.summary["exp(coef)"].round(3)
    info.append({
        "window": label, "users_at_risk": len(w), "events": int(w["event_w"].sum()),
        "plan_groups_used": sorted(int(k) for k in keep),
    })
    print(f"Fitted {label}: {len(w):,} users, {int(w['event_w'].sum()):,} events")

print("\n--- Window overview ---")
print(pd.DataFrame(info).to_string(index=False))

result = pd.concat(tables, axis=1)
print("\n--- Hazard ratios by time window ---")
print(result.to_string())
result.to_csv(OUT / "cox_hazard_ratios_by_window.csv")