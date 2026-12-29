"""The whole data stage on artificial prices, through the command line entry point."""

from functools import partial
from pathlib import Path

import pandas as pd
import pytest

from statarb import cli
from statarb.data import candidates, coverage, prices, profiles
from statarb.data.calendar import trading_sessions
from statarb.data.profiles import Profile
from statarb.data.synthetic import random_walk_prices

NAMES = [f"T{a}{b}" for a in "ABCDE" for b in "ABCDEF"]
US_SOFTWARE = Profile("Software", "United States")
CONFIG = """\
snapshot: test
start: 2004-01-01
end: 2005-12-31
download: {batch_size: 7, pause_seconds: 0.0, max_attempts: 1}
quality: {max_abs_move: 0.40, stale_run: 5, max_split_day_dividend: 0.05}
manual: {exclude: {TAA: test}, profiles: {}, returns: {}}
universe:
  {size: 10, lookback_months: 12, min_price: 5.0, shortlist_size: 20, first_formation: 2005-01-01}
"""


def test_all_steps_run_and_repeat_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = "Symbol|Security Name|Test Issue|ETF\n" + "".join(
        f"{n}|{n} Inc. - Common Stock|N|N\n" for n in NAMES
    )
    other = "ACT Symbol|Security Name|Exchange|ETF|Test Issue\n"
    index_changes = (
        "<table><tr><th>Date</th><th>Removed Ticker</th><th>Removed Security</th><th>Reason</th>"
        "</tr><tr><td>June 1, 2005</td><td>GONE</td><td>Gone Co</td><td>Failed</td></tr></table>"
    )
    pages = {
        candidates.NASDAQ_URL: listed.encode(),
        candidates.OTHER_URL: other.encode(),
        coverage.SP500_URL: index_changes.encode(),
    }
    config = tmp_path / "data.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    sessions = trading_sessions(pd.Timestamp("2004-01-01"), pd.Timestamp("2005-12-31"))
    frames = random_walk_prices([*NAMES, prices.KNOWN_TICKER], sessions, seed=2)

    monkeypatch.setattr(cli.Pipeline, "_fetch", lambda self, url, name: pages[url])
    monkeypatch.setattr(
        profiles, "load_profiles", lambda tickers, path: dict.fromkeys(tickers, US_SOFTWARE)
    )
    fake = partial(
        prices.download,
        fetch=lambda tickers, start, end: {t: frames[t] for t in tickers if t in frames},
    )
    monkeypatch.setattr(prices, "download", fake)

    results = []
    for run in ("one", "two"):
        for step in ("candidates", "download", "check", "coverage", "universe"):
            cli.main(["data", step, "--config", str(config), "--data-dir", str(tmp_path / run)])
        out = tmp_path / run / "processed" / "test"
        results.append(pd.read_parquet(out / "universe.parquet"))
        status = pd.read_csv(out / "coverage.csv")["status"]
        assert status.tolist() == ["missing"]
    assert len(results[0]) == 12 * 10
    assert "TAA" not in set(results[0]["ticker"])
    pd.testing.assert_frame_equal(results[0], results[1])
