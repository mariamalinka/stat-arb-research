"""Questions asked after the holdout run. They explain the result and change no verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.cointegration import cointegration_table
from statarb.selection import same_industry_pairs

YEAR = 252


def persistence(returns: pd.DataFrame, universe: pd.DataFrame, selected: pd.DataFrame) -> pd.Series:
    """Do pairs that look cointegrated in one year still look so in the next?

    For every formation date with a full year of data after it, all same-industry pairs are tested
    again on the following 252 sessions. Pairs with a stock that disappears are left out.
    """
    log_index = pd.DataFrame(np.log1p(returns.fillna(0.0))).cumsum()
    sessions = pd.DatetimeIndex(returns.index)
    rows = []
    for date, chosen in selected.groupby("formation_date"):
        start = int(sessions.searchsorted(pd.Timestamp(str(date))))
        if start + YEAR > len(sessions):
            break
        complete = returns.iloc[start : start + YEAR].notna().all()
        candidates = same_industry_pairs(universe[universe["formation_date"] == date])
        pairs = [(a, b) for a, b in candidates if complete[a] and complete[b]]
        later = cointegration_table(log_index.iloc[start : start + YEAR], pairs)
        keys = [frozenset(p) for p in zip(chosen["a"], chosen["b"], strict=True)]
        is_chosen = np.array([frozenset(p) in set(keys) for p in pairs])
        passed = later["pvalue"].to_numpy() < 0.05
        rows.append(
            {
                "selected_before": float((chosen["pvalue"] < 0.05).mean()),
                "selected_after": float(passed[is_chosen].mean()),
                "all_after": float(passed.mean()),
            }
        )
    return pd.DataFrame(rows).mean()


def speed_bias(speeds: list[float], pairs: int = 4000, seed: int = 5) -> pd.DataFrame:
    """Estimated reversion speed from one year of data, for simulated pairs with a known speed.

    The first stock is a random walk. The second is the first plus a spread with the true speed,
    where a speed of zero means that the two are not cointegrated at all.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for speed in speeds:
        keep = np.exp(-speed / YEAR)
        walk = rng.normal(0, 0.015, (YEAR, pairs)).cumsum(axis=0)
        noise = rng.normal(0, 0.01, (YEAR, pairs))
        spread = np.zeros((YEAR, pairs))
        spread[0] = noise[0] / np.sqrt(1 - keep**2) if speed > 0 else 0.0
        for t in range(1, YEAR):
            spread[t] = keep * spread[t - 1] + noise[t]
        names = [f"{side}{i}" for side in "xy" for i in range(pairs)]
        prices = pd.DataFrame(np.hstack([walk, walk + spread]), columns=names)
        table = cointegration_table(prices, [(f"y{i}", f"x{i}") for i in range(pairs)])
        best = table.nsmallest(pairs // 32, "pvalue")  # as selective as 20 of about 640
        rows.append(
            {
                "true": speed,
                "rejected": float((table["pvalue"] < 0.05).mean()),
                "median": float(table["speed"].median()),
                "passing": float((table["speed"] > 8.4).mean()),
                "passing_when_selected": float((best["speed"] > 8.4).mean()),
                "median_when_selected": float(best["speed"].median()),
            }
        )
    return pd.DataFrame(rows)
