"""Total returns for the backtest, with the documented corrections applied."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date

import pandas as pd

from statarb.config import ReturnFix
from statarb.data.prices import total_return
from statarb.data.store import RawStore

# The holdout is separate, so that no ordinary command can reach it.
HOLDOUT = (date(2020, 1, 1), date(2025, 12, 31))
FORWARD = (date(2026, 1, 1), date(2026, 12, 28))
LOCKED = {"holdout": HOLDOUT, "seen": HOLDOUT, "forward": FORWARD}
PERIODS = {
    "development": (date(2005, 1, 1), date(2012, 12, 31)),
    "validation": (date(2013, 1, 1), date(2019, 12, 31)),
}


def period_dates(name: str, holdout_unlocked: bool = False) -> tuple[pd.Timestamp, pd.Timestamp]:
    if name in LOCKED:
        if not holdout_unlocked:
            raise PermissionError(f"the {name} period is only used by its own command")
        start, end = LOCKED[name]
    else:
        start, end = PERIODS[name]
    return pd.Timestamp(start), pd.Timestamp(end)


def corrected_returns(
    ticker: str, frame: pd.DataFrame, fixes: Mapping[str, Iterable[ReturnFix]]
) -> pd.Series:
    """Daily total returns, with known source errors replaced."""
    returns = total_return(frame)
    for fix in fixes.get(ticker, ()):
        day = pd.Timestamp(fix.date)
        if day not in returns.index:
            raise KeyError(f"{ticker} has no price on {fix.date}")
        returns = returns.mask(returns.index == day, fix.value)
    return returns


def load_returns(
    store: RawStore,
    tickers: Iterable[str],
    sessions: pd.DatetimeIndex,
    fixes: Mapping[str, Iterable[ReturnFix]],
) -> pd.DataFrame:
    """One column per ticker. Sessions without a price stay empty.

    `sessions` ends where the studied period ends, so later prices never reach the strategy.
    """
    columns = {t: corrected_returns(t, store.load(t), fixes) for t in tickers}
    return pd.DataFrame(columns).reindex(sessions)
