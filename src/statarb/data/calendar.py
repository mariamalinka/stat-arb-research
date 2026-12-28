"""The NYSE trading calendar, taken from a source independent of the price data."""

from __future__ import annotations

from datetime import date

import exchange_calendars as xcals
import pandas as pd


def trading_sessions(start: date, end: date) -> pd.DatetimeIndex:
    """All NYSE sessions from start to end, inclusive, without a timezone."""
    calendar = xcals.get_calendar("XNYS", start=pd.Timestamp(start), end=pd.Timestamp(end))
    return pd.DatetimeIndex(calendar.sessions).tz_localize(None).as_unit("ns")


def month_starts(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first session of each calendar month."""
    series = sessions.to_series()
    return pd.DatetimeIndex(series.groupby(sessions.to_period("M")).min())
