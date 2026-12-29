"""Pair selection. Every function sees the formation window only."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from statarb.cointegration import benjamini_hochberg, cointegration_table
from statarb.models import MAX_HEDGE_RATIO

FALSE_DISCOVERY_RATE = 0.10
MIN_PEERS = 3


def same_industry_pairs(universe: pd.DataFrame) -> list[tuple[str, str]]:
    """All pairs within an industry, for the universe of one formation date."""
    return [
        pair
        for _, group in universe.groupby("industry")
        for pair in combinations(sorted(group["ticker"]), 2)
    ]


def industry_baskets(universe: pd.DataFrame) -> dict[str, list[str]]:
    """The other stocks of the industry, for every stock that has enough of them."""
    return {
        ticker: sorted(set(group["ticker"]) - {ticker})
        for _, group in universe.groupby("industry")
        if len(group) > MIN_PEERS
        for ticker in sorted(group["ticker"])
    }


def normalised_index(returns: pd.DataFrame) -> pd.DataFrame:
    """The value of $1 invested before the first row, with dividends reinvested."""
    return (1 + returns.fillna(0.0)).cumprod()


def distance_pairs(formation: pd.DataFrame, pairs: list[tuple[str, str]], n: int) -> pd.DataFrame:
    """The n pairs whose normalised prices stayed closest together (Gatev et al., 2006).

    Returns one row per pair with the sum of squared differences and the mean and standard
    deviation of the spread, which define the trading signal later.
    """
    index = normalised_index(formation)
    rows = []
    for a, b in pairs:
        spread = index[a].to_numpy() - index[b].to_numpy()
        rows.append((a, b, float(spread @ spread), spread.mean(), spread.std(ddof=1)))
    table = pd.DataFrame(rows, columns=["a", "b", "distance", "mean", "std"])
    return table.sort_values(["distance", "a", "b"]).head(n).reset_index(drop=True)


def cointegrated_pairs(
    formation: pd.DataFrame,
    pairs: list[tuple[str, str]],
    n: int,
    min_reversion: float | None = None,
) -> tuple[pd.DataFrame, int]:
    """The n pairs with the strongest evidence of cointegration.

    Also returns how many of all tested pairs survive Benjamini-Hochberg control at 10%.
    """
    log_index = pd.DataFrame(np.log1p(formation.fillna(0.0))).cumsum()
    table = cointegration_table(log_index, pairs)
    survivors = benjamini_hochberg(table["pvalue"].to_numpy(), FALSE_DISCOVERY_RATE)
    table = table[table["beta"].between(1 / MAX_HEDGE_RATIO, MAX_HEDGE_RATIO)]
    if min_reversion is not None:
        table = table[table["speed"] > min_reversion]
    best = table.sort_values(["pvalue", "a", "b"]).head(n).reset_index(drop=True)
    return best, survivors
