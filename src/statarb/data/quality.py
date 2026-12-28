"""Checks on raw prices.

An "error" removes the ticker from the study. A "review" item is a real possibility, such as a
50% fall on bad news, so it is listed for a person to judge and never changed automatically.
"""

from __future__ import annotations

import pandas as pd

from statarb.config import QualityConfig
from statarb.data.prices import total_return

ISSUE_COLUMNS = ["ticker", "date", "check", "severity", "detail"]


def check_prices(
    ticker: str, frame: pd.DataFrame, sessions: pd.DatetimeIndex, config: QualityConfig
) -> pd.DataFrame:
    """Return one row for each problem found."""
    issues: list[tuple[str, pd.Timestamp, str, str, str]] = []

    def report(dates: pd.Index, check: str, severity: str, detail: str) -> None:
        issues.extend((ticker, pd.Timestamp(d), check, severity, detail) for d in dates)

    index = pd.DatetimeIndex(frame.index)
    report(index[index.duplicated()], "duplicate_date", "error", "date appears twice")
    report(index[~index.isin(sessions)], "off_calendar", "error", "not an NYSE session")

    # The study trades at closing prices, so only a bad close is disqualifying.
    bad_close = ~(frame[["close", "adj_close"]] > 0).all(axis=1)
    report(index[bad_close], "bad_close", "error", "close is missing, zero or negative")
    bad_range = ~(frame[["open", "high", "low"]] > 0).all(axis=1)
    report(index[bad_range], "bad_range", "review", "open, high or low is missing or not positive")
    report(index[~(frame["volume"] >= 0)], "bad_volume", "error", "volume missing or negative")

    expected = sessions[(sessions >= index.min()) & (sessions <= index.max())]
    report(expected.difference(index), "missing_session", "review", "no price for this session")

    # A repeated close with no volume is how a forward-filled price looks.
    stale = (frame["close"].diff() == 0) & (frame["volume"] == 0)
    run_id = (~stale).cumsum()
    run_length = stale.groupby(run_id).cumsum()
    report(
        index[run_length == config.stale_run],
        "stale_price",
        "review",
        f"{config.stale_run} sessions with no volume and the same close",
    )

    returns = total_return(frame)
    split_days = set(index[frame["split"] > 0])
    for day, value in returns[returns.abs() > config.max_abs_move].items():
        note = " on a split date" if day in split_days else ""
        issues.append(
            (ticker, pd.Timestamp(str(day)), "large_move", "review", f"{value:+.1%}{note}")
        )
    return pd.DataFrame(issues, columns=ISSUE_COLUMNS)


def excluded_tickers(issues: pd.DataFrame) -> set[str]:
    """Tickers with at least one error."""
    return set(issues.loc[issues["severity"] == "error", "ticker"])
