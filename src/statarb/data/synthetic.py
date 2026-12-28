"""Artificial prices in the raw schema, so the tests run without any download."""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_walk_prices(
    tickers: list[str],
    sessions: pd.DatetimeIndex,
    seed: int,
    volatility: float = 0.015,
    start_price: float = 50.0,
) -> dict[str, pd.DataFrame]:
    """Independent geometric random walks. A pairs strategy should find nothing in them."""
    rng = np.random.default_rng(seed)
    frames = {}
    for ticker in tickers:
        steps = rng.normal(0.0, volatility, len(sessions))
        close = start_price * np.exp(np.cumsum(steps))
        frames[ticker] = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.005,
                "low": close * 0.995,
                "close": close,
                "adj_close": close,
                "volume": rng.lognormal(rng.uniform(12, 16), 0.3, len(sessions)).round(),
                "dividend": 0.0,
                "split": 0.0,
            },
            index=sessions.rename("date"),
        )
    return frames


def apply_split(frame: pd.DataFrame, date: pd.Timestamp, ratio: float) -> pd.DataFrame:
    """The history Yahoo would show if the stock had split on the given date."""
    result = frame.copy()
    # Earlier prices are restated and later ones trade at the new level, so all rows change alike.
    result[["open", "high", "low", "close", "adj_close"]] /= ratio
    result["volume"] *= ratio
    result.loc[date, "split"] = ratio
    return result
