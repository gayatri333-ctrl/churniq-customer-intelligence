import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.db import get_con

SNAPSHOT = "2016-11-01"
HIGH_RISK_PCT = 0.80

ACTIONS = {
    0: "0. Free trial: convert to paid plan",
    1: "1. Urgent save offer (already cancelled)",
    2: "2. Pre-expiry reminder + one-click auto-renew",
    3: "3. Prompt to enable auto-renew",
    4: "4. Review: model-flagged high risk, no billing trigger",
    5: "5. No action (monitor)",
}


def assign_action(df):
    high_risk = df["p_churn"] >= df.loc[~df["is_trial"], "p_churn"].quantile(HIGH_RISK_PCT)
    conds = [
        df["is_trial"],
        df["last_is_cancel"] == 1,
        (df["is_auto_renew"] == 0) & (df["days_to_expire"] <= 14),
        df["is_auto_renew"] == 0,
        high_risk,
    ]
    return np.select(conds, [ACTIONS[i] for i in range(0, 5)], default=ACTIONS[5])


def main():
    con = get_con()
    G = path("gold").as_posix()
    feats = con.execute(f"""
        SELECT msno, churn_90d, last_is_cancel, is_auto_renew, days_to_expire, payment_plan_days
        FROM read_parquet('{G}/snapshots/snap_{SNAPSHOT}.parquet')
    """).df()
    scores = con.execute(f"""
        SELECT msno, p_churn, value_at_risk, value_risk_segment, is_trial
        FROM read_parquet('{G}/customer_scores_{SNAPSHOT}.parquet')
    """).df()
    df = feats.merge(scores, on="msno", how="inner")
    assert len(df) == len(feats) == len(scores), "row counts differ after merge"
    df["is_trial"] = df["is_trial"].astype(bool)
    df["action"] = assign_action(df)

    t = df.groupby("action").agg(
        users=("msno", "size"), observed_churn=("churn_90d", "mean"),
        mean_p_churn=("p_churn", "mean"), value_at_risk=("value_at_risk", "sum"))
    t["share_of_users"] = t["users"] / t["users"].sum()
    t["share_of_value_at_risk"] = t["value_at_risk"] / t["value_at_risk"].sum()
    print("\n--- How risky is each action group? (observed outcomes, not action effects) ---")
    print(t.round(3).to_string())
    t.round(4).to_csv(ROOT / "reports" / "action_summary.csv")

    print("\n--- Action x value/risk segment (user counts) ---")
    print(pd.crosstab(df["action"], df["value_risk_segment"]).to_string())

    df["plan_bucket"] = pd.cut(df["payment_plan_days"].astype(float),
                               bins=[-np.inf, 7, 31, np.inf],
                               labels=["7d or less", "8-31d", "32d or more"]).astype(str)
    p = df.groupby(["action", "plan_bucket"]).agg(
        users=("msno", "size"), observed_churn=("churn_90d", "mean")).round(3)
    print("\n--- Action x plan length ---")
    print(p.to_string())

    out = path("gold") / f"customer_actions_{SNAPSHOT}.parquet"
    df[["msno", "action", "value_risk_segment", "p_churn", "value_at_risk"]].to_parquet(out, index=False)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()