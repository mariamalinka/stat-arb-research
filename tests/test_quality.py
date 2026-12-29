import numpy as np
import pandas as pd
import pytest

from statarb.config import QualityConfig
from statarb.data.quality import check_prices, excluded_tickers, items_to_review
from statarb.data.synthetic import random_walk_prices


@pytest.fixture
def clean(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    return random_walk_prices(["A"], sessions, seed=5)["A"]


def test_clean_prices_pass(
    clean: pd.DataFrame, sessions: pd.DatetimeIndex, quality_config: QualityConfig
) -> None:
    assert check_prices("A", clean, sessions, quality_config).empty


def test_spin_off_counted_twice_is_reported(
    clean: pd.DataFrame, sessions: pd.DatetimeIndex, quality_config: QualityConfig
) -> None:
    spin_off = clean.copy()
    spin_off.loc[sessions[100], ["split", "dividend"]] = [1.319, 20.0]
    spin_off.loc[sessions[200], ["split", "dividend"]] = [2.0, 0.05]  # an ordinary split
    issues = check_prices("A", spin_off, sessions, quality_config)
    assert issues[["date", "check"]].to_numpy().tolist() == [[sessions[100], "split_and_dividend"]]


def test_each_defect_is_reported_once(
    clean: pd.DataFrame, sessions: pd.DatetimeIndex, quality_config: QualityConfig
) -> None:
    bad = clean.copy()
    bad.iloc[10, bad.columns.get_loc("open")] = 0.0
    bad.iloc[20:26, bad.columns.get_loc("close")] = bad["close"].iloc[20]
    bad.iloc[20:26, bad.columns.get_loc("volume")] = 0.0
    bad.iloc[100:, bad.columns.get_loc("adj_close")] *= 0.5
    bad = bad.drop(sessions[50])
    saturday = bad.iloc[[60]].set_axis(pd.DatetimeIndex(["2004-04-03"]))
    bad = pd.concat([bad, bad.iloc[[70]], saturday]).sort_index()

    issues = check_prices("A", bad, sessions, quality_config)
    assert issues["check"].value_counts().to_dict() == {
        "duplicate_date": 1,
        "off_calendar": 1,
        "bad_range": 1,
        "missing_session": 1,
        "stale_price": 1,
        "large_move": 1,
    }
    move = issues[issues["check"] == "large_move"].iloc[0]
    assert move["date"] == sessions[100]


def test_only_errors_exclude_a_ticker(
    clean: pd.DataFrame, sessions: pd.DatetimeIndex, quality_config: QualityConfig
) -> None:
    gap = check_prices("GAP", clean.drop(sessions[50]), sessions, quality_config)
    broken = clean.copy()
    broken.iloc[5, broken.columns.get_loc("close")] = np.nan
    bad = check_prices("BAD", broken, sessions, quality_config)
    assert excluded_tickers(pd.concat([gap, bad])) == {"BAD"}


def test_only_moves_inside_a_used_window_need_review() -> None:
    dates = ["2004-05-03", "2006-01-03", "2008-01-03"]
    issues = pd.DataFrame(
        {"ticker": "A", "date": dates, "check": "large_move", "detail": ["old", "used", "late"]}
    )
    universe = pd.DataFrame({"ticker": ["A"], "formation_date": [pd.Timestamp("2006-06-01")]})
    assert items_to_review(issues, universe)["detail"].tolist() == ["used"]
