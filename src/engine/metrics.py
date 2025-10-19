from __future__ import annotations

import numpy as np
import pandas as pd


def gini_from_series(x: pd.Series) -> float:
    arr = x.values.astype(float)
    if arr.size == 0:
        return 0.0
    # Shift if negatives exist, or clamp to >=0
    minv = arr.min()
    if minv < 0:
        arr = arr - minv
    if np.allclose(arr, 0):
        return 0.0
    arr.sort()
    n = arr.size
    cum = np.cumsum(arr)
    # Gini index
    idx = np.arange(1, n + 1)
    return 1.0 - 2.0 * np.sum((n - idx + 0.5) * arr) / (n * cum[-1])


def build_round_metrics(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    events_df columns expected:
      - round_id, agent_id, payoff_net, judge_label, rep_after
    """
    if events_df.empty:
        return pd.DataFrame(columns=[
            "round_id","kept_rate","breach_rate","avg_payoff","median_payoff",
            "avg_reputation","gini_income","kept_rate_rolling5","breach_rate_rolling5"
        ])

    events_df = events_df.sort_values(["round_id", "agent_id"]).copy()
    events_df["is_kept"] = (events_df["judge_label"] == "kept").astype(float)
    # cumulative balance per agent
    events_df["balance_cum"] = events_df.groupby("agent_id")["payoff_net"].cumsum()

    # per-round aggregates
    per_round = (
        events_df.groupby("round_id")
        .apply(lambda g: pd.Series({
            "kept_rate": g["is_kept"].mean(),
            "breach_rate": 1.0 - g["is_kept"].mean(),
            "avg_payoff": g["payoff_net"].mean(),
            "median_payoff": g["payoff_net"].median(),
            "avg_reputation": g["rep_after"].mean()
        }))
        .reset_index()
    )

    # gini on cumulative balances up to that round
    def gini_at_round(rid: int) -> float:
        upto = events_df[events_df["round_id"] <= rid]
        balances = upto.groupby("agent_id")["balance_cum"].last()
        return gini_from_series(balances)

    per_round["gini_income"] = per_round["round_id"].apply(gini_at_round)

    # rolling rates
    per_round["kept_rate_rolling5"] = per_round["kept_rate"].rolling(5, min_periods=1).mean()
    per_round["breach_rate_rolling5"] = per_round["breach_rate"].rolling(5, min_periods=1).mean()
    return per_round

