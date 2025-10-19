from __future__ import annotations

from typing import Literal, Tuple


def compute_payoff(
    label: Literal["kept", "breach"],
    reputation: float,
    effort_cost: float,
    R: float = 1.0,
    P: float = -1.0,
    alpha: float = 0.5,
) -> Tuple[float, float, float]:
    raw = R if label == "kept" else P
    rep_scaled = raw * (1 + alpha * (reputation - 1))
    net = rep_scaled - effort_cost
    return raw, rep_scaled, net

