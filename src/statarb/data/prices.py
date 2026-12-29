"""Daily prices from Yahoo Finance, and the split arithmetic they need.

Yahoo's `Close` is already adjusted for every later split. It is therefore not the price anyone
saw on the day, and using it for a "price above $5" rule would let future splits leak into past
decisions. `nominal_close` undoes that adjustment.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import date, timedelta

import numpy as np
import pandas as pd

from statarb.config import DownloadConfig
from statarb.data.store import RawStore

log = logging.getLogger(__name__)

COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividend",
    "Stock Splits": "split",
}

Fetcher = Callable[[list[str], date, date], dict[str, pd.DataFrame]]


KNOWN_TICKER = "MSFT"  # listed for the whole sample, so no answer means a blocked source


class SourceUnavailableError(RuntimeError):
    """The source stopped answering, even for a stock that certainly exists."""


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename Yahoo's columns and drop rows without a price. Nothing is filled in."""
    frame = raw.reindex(columns=list(COLUMNS)).rename(columns=COLUMNS)
    frame = frame.dropna(subset=["close"]).astype("float64")
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize().as_unit("ns").rename("date")
    frame[["dividend", "split"]] = frame[["dividend", "split"]].fillna(0.0)
    return frame.sort_index()


def fetch_yahoo(tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    """Download one batch. Tickers without data are left out of the result."""
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),  # Yahoo's end date is exclusive
        auto_adjust=False,
        actions=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        return {}
    available = set(raw.columns.get_level_values(0))
    frames = {t: normalise(raw[t]) for t in tickers if t in available}
    return {t: f for t, f in frames.items() if not f.empty}


def download(
    tickers: Iterable[str],
    store: RawStore,
    start: date,
    end: date,
    config: DownloadConfig,
    fetch: Fetcher = fetch_yahoo,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Fill the store. A second run continues where the first one stopped.

    An unanswered request can mean an unknown ticker or a rate limit. Before recording tickers as
    missing, the source must still answer for a stock that is known to exist.
    """
    pending = [t for t in dict.fromkeys(tickers) if t not in store.entries | store.no_data]
    for begin in range(0, len(pending), config.batch_size):
        missing = pending[begin : begin + config.batch_size]
        for attempt in range(config.max_attempts):
            if attempt:
                sleep(config.pause_seconds * 2**attempt)
            for ticker, frame in fetch(missing, start, end).items():
                store.add(ticker, frame)
            missing = [t for t in missing if t not in store.entries]
            if not missing:
                break
        if missing and not fetch([KNOWN_TICKER], start, end):
            store.save()
            raise SourceUnavailableError("Yahoo stopped answering; wait, then run this again")
        for ticker in missing:
            store.mark_no_data(ticker)
        store.save()
        log.info(
            "%d of %d tickers done", min(begin + config.batch_size, len(pending)), len(pending)
        )
        sleep(config.pause_seconds)


def nominal_close(frame: pd.DataFrame) -> pd.Series:
    """The closing price as traded on the day, before any later split."""
    factor = frame["split"].where(frame["split"] > 0, 1.0)
    # A split applies from its own date, so each day is scaled by the splits strictly after it.
    later = factor[::-1].cumprod()[::-1] / factor
    return (frame["close"] * later).rename("nominal_close")


def dollar_volume(frame: pd.DataFrame) -> pd.Series:
    """Daily traded value. Split adjustments to price and volume cancel out."""
    return (frame["close"] * frame["volume"]).rename("dollar_volume")


def total_return(frame: pd.DataFrame) -> pd.Series:
    """Daily simple returns including dividends."""
    price = frame["adj_close"].where(frame["adj_close"] > 0).to_numpy()
    returns = np.full(len(price), np.nan)
    returns[1:] = price[1:] / price[:-1] - 1
    return pd.Series(returns, index=frame.index, name="total_return")
