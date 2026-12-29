"""The rules that would make a backtest worthless if they were broken."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from statarb.backtest import (
    DELISTING_RETURN,
    SCENARIOS,
    Costs,
    Result,
    run_backtest,
    signal,
    simulate_pair,
)
from statarb.config import StrategyConfig
from statarb.data.calendar import month_starts, trading_sessions
from statarb.metrics import break_even_cost, max_drawdown, monthly, newey_west_t, summarise
from statarb.selection import distance_pairs, same_industry_pairs

CONFIG = StrategyConfig("test", "distance", 2.0, 5, 12, 6, 1)
START, END = pd.Timestamp("2005-01-01"), pd.Timestamp("2006-12-31")
NAMES = [f"S{i:02d}" for i in range(12)]


@pytest.fixture(scope="module")
def market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Independent random walks, and a universe with two industries."""
    sessions = trading_sessions(date(2004, 1, 1), END.date())
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(rng.normal(0, 0.015, (len(sessions), 12)), sessions, NAMES)
    dates = [d for d in month_starts(sessions) if d >= START]
    universe = pd.DataFrame(
        [(d, t, "X" if i < 6 else "Y") for d in dates for i, t in enumerate(NAMES)],
        columns=["formation_date", "ticker", "industry"],
    )
    return returns, universe


def run(returns: pd.DataFrame, universe: pd.DataFrame, config: StrategyConfig = CONFIG) -> Result:
    return run_backtest(returns, universe, config, START, END)


def test_signal_opens_beyond_the_threshold_and_closes_at_the_mean() -> None:
    zscore = np.array([0.0, 2.1, 1.0, 0.1, -0.1, -1.9, -2.5, -0.1, 0.0, 2.5, -2.5])
    expected = [0, -1, -1, -1, 0, 0, 1, 1, 0, -1, 1]
    assert signal(zscore, 2.0).tolist() == expected


def test_hand_checked_trade() -> None:
    """Signal on day 0, trade at the close of day 1, exit signal on day 2, exit at close of day 3.

    Long A: $1 grows 10% then falls 5%: 1.00 -> 1.10 -> 1.045, a gain of 0.045.
    Short B: $1 grows 2% then falls 10%: 1.00 -> 1.02 -> 0.918, a gain of 0.082.
    The 50% move of A on the entry day itself must not be earned.
    """
    a = np.array([0.0, 0.50, 0.10, -0.05, 0.30])
    b = np.array([0.0, 0.00, 0.02, -0.10, 0.30])
    result = simulate_pair(a, b, np.array([1, 1, 0, 0, 0]), delay=1)
    assert result["gross"].tolist() == pytest.approx([0, 0, 0.08, 0.047, 0])
    assert result["traded"].tolist() == pytest.approx([0, 2, 0, 1.045 + 0.918, 0])
    assert result["short"].tolist() == pytest.approx([0, 0, 1.0, 1.02, 0])

    # Base costs: 5 bps of 3.963 dollars traded, and 0.5% a year on 2.02 dollars borrowed.
    daily = result.set_index(
        pd.MultiIndex.from_product([[START], pd.bdate_range("2005-01-03", periods=5)])
    ).rename_axis(["formation_date", "date"])
    net = Result(daily, pd.DataFrame(), pd.DataFrame()).returns(SCENARIOS["base"]).sum()
    assert net == pytest.approx(0.127 - 0.0005 * 3.963 - 0.005 / 252 * 2.02)


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), delay=st.integers(1, 3))
def test_cash_plus_positions_reconciles_every_day(seed: int, delay: int) -> None:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 0.05, (2, 80))
    wanted = signal(np.cumsum(rng.normal(0, 1, 80)), 2.0)
    result = simulate_pair(a, b, wanted, delay)
    equity = result["cash"] + result["value_a"] + result["value_b"]
    np.testing.assert_allclose(equity, result["gross"].cumsum(), atol=1e-12)
    assert result[["value_a", "value_b"]].iloc[-1].tolist() == [0.0, 0.0]


@settings(max_examples=10, deadline=None)
@given(month=st.integers(0, 23), offset=st.integers(0, 15), seed=st.integers(0, 2**32 - 1))
def test_no_leakage(
    market: tuple[pd.DataFrame, pd.DataFrame], month: int, offset: int, seed: int
) -> None:
    """Changing all returns from a day onwards changes nothing that was decided before it.

    With offset 0 that day is a formation date, whose pairs may only use earlier sessions.
    """
    returns, universe = market
    dates = universe["formation_date"].unique()
    first = int(returns.index.get_loc(dates[month])) + offset
    changed = returns.copy()
    noise = np.random.default_rng(seed).normal(0, 0.05, changed.iloc[first:].shape)
    changed.iloc[first:] = noise
    cut = returns.index[first]

    before, after = run(returns, universe), run(changed, universe)
    known = before.daily.index.get_level_values("date") < cut
    pd.testing.assert_frame_equal(before.daily[known], after.daily[known])
    formed = before.pairs["formation_date"] <= cut
    pd.testing.assert_frame_equal(before.pairs[formed], after.pairs[formed])


@pytest.mark.parametrize("month", [0, 11, 23])
def test_pairs_ignore_the_formation_date_itself(
    market: tuple[pd.DataFrame, pd.DataFrame], month: int
) -> None:
    returns, universe = market
    date = universe["formation_date"].unique()[month]
    changed = returns.copy()
    changed.loc[date] = np.linspace(-0.5, 0.5, 12)
    before, after = run(returns, universe).pairs, run(changed, universe).pairs
    pd.testing.assert_frame_equal(
        before[before["formation_date"] == date], after[after["formation_date"] == date]
    )


def test_trade_waits_for_the_next_close(market: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Changing the returns of day t+1 may change what is wanted then, not what is traded."""
    a, b = np.zeros(10), np.zeros(10)
    a[3] = 0.5
    wanted = signal(np.where(np.arange(10) >= 3, 3.0, 0.0), 2.0)
    result = simulate_pair(a, b, wanted, delay=1)
    assert np.flatnonzero(result["traded"].to_numpy()).tolist() == [4, 9]


def test_delisting_is_pessimistic() -> None:
    a = np.array([0.0, 0.0, 0.1, np.nan, np.nan])
    b = np.zeros(5)
    long = simulate_pair(a, b, np.ones(5, dtype=int), 1, last_prices=(2, 4))
    assert long["gross"].tolist() == pytest.approx([0, 0, 0.1, 1.1 * DELISTING_RETURN, 0])
    short = simulate_pair(a, b, -np.ones(5, dtype=int), 1, last_prices=(2, 4))
    assert short["gross"].tolist() == pytest.approx([0, 0, -0.1, 0, 0])
    assert (long["value_a"].iloc[3:] == 0).all()


def test_missing_price_is_not_a_delisting() -> None:
    a = np.array([0.0, 0.0, np.nan, 0.1, 0.0])
    result = simulate_pair(a, np.zeros(5), np.ones(5, dtype=int), 1, last_prices=(4, 4))
    assert result["gross"].sum() == pytest.approx(0.1)


def test_random_walks_earn_nothing_and_lose_the_costs() -> None:
    sessions = trading_sessions(date(2004, 1, 1), END.date())
    profits, costs = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        returns = pd.DataFrame(rng.normal(0, 0.015, (len(sessions), 12)), sessions, NAMES)
        dates = [d for d in month_starts(sessions) if d >= START]
        universe = pd.DataFrame(
            [(d, t, "X") for d in dates for t in NAMES],
            columns=["formation_date", "ticker", "industry"],
        )
        result = run(returns, universe)
        profits.append(result.returns(SCENARIOS["gross"]).mean() * 252)
        costs.append(profits[-1] - result.returns(SCENARIOS["severe"]).mean() * 252)
    error = np.std(profits, ddof=1) / np.sqrt(len(profits))
    assert abs(np.mean(profits)) < 3 * error
    assert min(costs) > 0


def test_mean_reverting_spreads_are_profitable() -> None:
    sessions = trading_sessions(date(2004, 1, 1), END.date())
    rng = np.random.default_rng(3)
    common = rng.normal(0, 0.01, (len(sessions), 1))
    level = np.zeros((len(sessions), 12))
    for t in range(1, len(sessions)):
        level[t] = 0.9 * level[t - 1] + rng.normal(0, 0.01, 12)
    returns = pd.DataFrame(common + np.diff(level, axis=0, prepend=0), sessions, NAMES)
    dates = [d for d in month_starts(sessions) if d >= START]
    universe = pd.DataFrame(
        [(d, t, "X") for d in dates for t in NAMES],
        columns=["formation_date", "ticker", "industry"],
    )
    result = run(returns, universe)
    metrics = summarise(result, pd.Series(common[:, 0], sessions))
    assert metrics["sharpe"]["base"] > 3  # type: ignore[index]
    assert metrics["converged"] > 0.9  # type: ignore[operator]


def test_distance_selection_finds_the_closest_pair(
    market: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    returns, universe = market
    formation = returns.iloc[:250].copy()
    formation["S01"] = formation["S00"] + 1e-5
    first = universe[universe["formation_date"] == universe["formation_date"].iloc[0]]
    pairs = same_industry_pairs(first)
    assert len(pairs) == 2 * 15
    best = distance_pairs(formation, pairs, 3)
    assert (best["a"][0], best["b"][0]) == ("S00", "S01")
    assert best["distance"].is_monotonic_increasing


def test_overlapping_portfolios(market: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    result = run(*market)
    active = result.daily.groupby(level="date").size()
    assert active.iloc[0] == 1
    assert (active.loc["2005-07":] >= 6).all()
    assert active.max() <= 7  # a window can end a day or two into a month


def test_same_inputs_give_identical_output(market: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    pd.testing.assert_frame_equal(run(*market).daily, run(*market).daily)


def test_returns_beyond_the_period_are_refused(
    market: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    with pytest.raises(ValueError, match="beyond the period"):
        run_backtest(*market, CONFIG, START, pd.Timestamp("2006-06-30"))


def test_break_even_cost_brings_the_return_to_zero(
    market: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    result = run(*market)
    cost = break_even_cost(result, borrow=0.005)
    assert result.returns(Costs(cost, 0.005)).mean() == pytest.approx(0, abs=1e-15)


def test_metrics_by_hand() -> None:
    returns = pd.Series(
        [0.1, -0.2, 0.05], pd.to_datetime(["2005-01-31", "2005-02-01", "2005-02-02"])
    )
    assert monthly(returns).tolist() == pytest.approx([0.1, -0.15])
    assert max_drawdown(returns) == pytest.approx(-0.2)
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert newey_west_t(x, 0) == pytest.approx(2.5 / np.sqrt(1.25 / 4))
