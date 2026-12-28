from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statarb.config import DownloadConfig
from statarb.data.prices import (
    KNOWN_TICKER,
    SourceUnavailableError,
    dollar_volume,
    download,
    nominal_close,
    normalise,
    total_return,
)
from statarb.data.store import RawStore
from statarb.data.synthetic import apply_split, random_walk_prices

START, END = date(2004, 1, 1), date(2005, 12, 31)
CONFIG = DownloadConfig(batch_size=2, pause_seconds=0.0, max_attempts=2)


class FakeSource:
    def __init__(self, frames: dict[str, pd.DataFrame], fails_after: int = 10**6) -> None:
        self.frames = frames
        self.fails_after = fails_after
        self.calls: list[list[str]] = []

    def __call__(self, tickers: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        self.calls.append(list(tickers))
        if len(self.calls) > self.fails_after:
            return {}
        return {t: self.frames[t] for t in tickers if t in self.frames}


def run(tickers: list[str], store: RawStore, source: FakeSource) -> None:
    download(tickers, store, START, END, CONFIG, fetch=source, sleep=lambda _: None)


def test_nominal_close_by_hand() -> None:
    # 2-for-1 split on day 3, then 3-for-1 on day 4. Yahoo shows the stock as if always split.
    frame = pd.DataFrame({"close": [10.0, 10.0, 10.0, 10.0], "split": [0.0, 0.0, 2.0, 3.0]})
    assert nominal_close(frame).tolist() == [60.0, 60.0, 30.0, 10.0]


def test_split_changes_neither_returns_nor_dollar_volume(sessions: pd.DatetimeIndex) -> None:
    plain = random_walk_prices(["A"], sessions, seed=3)["A"]
    split = apply_split(plain, sessions[200], 4.0)
    np.testing.assert_allclose(total_return(split)[1:], total_return(plain)[1:])
    np.testing.assert_allclose(dollar_volume(split), dollar_volume(plain))
    before = plain.index < sessions[200]
    np.testing.assert_allclose(nominal_close(split)[before], plain["close"][before])


def test_normalise_drops_gaps_instead_of_filling_them() -> None:
    index = pd.DatetimeIndex(["2005-01-04", "2005-01-03", "2005-01-05"], tz="America/New_York")
    raw = pd.DataFrame(
        {"Close": [2.0, 1.0, np.nan], "Adj Close": [2.0, 1.0, np.nan], "Volume": [5, 5, np.nan]},
        index=index,
    )
    frame = normalise(raw)
    assert frame.index.tolist() == [pd.Timestamp("2005-01-03"), pd.Timestamp("2005-01-04")]
    assert frame["split"].tolist() == [0.0, 0.0]


def test_download_records_missing_tickers_and_resumes(
    tmp_path: Path, sessions: pd.DatetimeIndex
) -> None:
    frames = random_walk_prices(["A", "B", "C", KNOWN_TICKER], sessions, seed=1)
    store = RawStore(tmp_path)
    run(["A", "GONE", "B", "C"], store, FakeSource(frames))
    assert set(store.entries) == {"A", "B", "C"}
    assert set(store.no_data) == {"GONE"}

    second = FakeSource(frames)
    run(["A", "GONE", "B", "C"], RawStore(tmp_path), second)
    assert second.calls == []


def test_blocked_source_does_not_mark_tickers_as_missing(
    tmp_path: Path, sessions: pd.DatetimeIndex
) -> None:
    names = ["A", "B", "C", "D", KNOWN_TICKER]
    frames = random_walk_prices(names, sessions, seed=1)
    with pytest.raises(SourceUnavailableError):
        run(names, RawStore(tmp_path), FakeSource(frames, fails_after=1))
    store = RawStore(tmp_path)
    assert set(store.entries) == {"A", "B"}
    assert store.no_data == {}
    run(names, store, FakeSource(frames))
    assert set(store.entries) == set(names)
