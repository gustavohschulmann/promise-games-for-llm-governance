from __future__ import annotations


def update_reputation(
    r: float,
    kept: bool,
    beta: float = 0.05,
    rmin: float = 0.5,
    rmax: float = 1.5,
) -> float:
    delta = beta * (1.0 if kept else -1.0)
    next_r = r + delta
    if next_r < rmin:
        return rmin
    if next_r > rmax:
        return rmax
    return next_r

