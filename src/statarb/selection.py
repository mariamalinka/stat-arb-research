"""Pair selection. Every function sees the formation window only."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def same_industry_pairs(universe: pd.DataFrame) -> list[tuple[str, str]]:
    """All pairs within an industry, for the universe of one formation date."""
    return [
        pair
        for _, group in universe.groupby("industry")
        for pair in combinations(sorted(group["ticker"]), 2)
    ]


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


def spread_zscore(
    returns_a: np.ndarray, returns_b: np.ndarray, mean: float, std: float
) -> np.ndarray:
    """The standardised spread, for returns that start with the formation window."""
    a = np.cumprod(1 + np.nan_to_num(returns_a))
    b = np.cumprod(1 + np.nan_to_num(returns_b))
    zscore: np.ndarray = (a - b - mean) / std
    return zscore
