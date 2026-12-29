"""The backtester.

Conventions, shared by all models:

- A signal uses prices up to the close of day t. It is traded at the close of day t + delay, and
  earns its first return on the day after that.
- A pair has $1 of committed capital. A trade opens with $2 in its two legs together. Models with a
  drifting hedge ratio rebalance every day, the others keep the shares until the exit. Gains are
  not reinvested.
- Every position is closed at the last close of its trading window.

The simulation records what was traded and what was borrowed. Costs are proportional to these, so
they are applied afterwards and one simulation covers every cost scenario.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from statarb.config import StrategyConfig
from statarb.models import PairSignal, distance, fixed_ols, frozen, kalman, rolling_ols
from statarb.selection import (
    cointegrated_pairs,
    distance_pairs,
    industry_baskets,
    same_industry_pairs,
)

SESSIONS_PER_YEAR = 252
DELISTING_RETURN = -0.30  # assumed loss on a long leg whose prices stop


@dataclass(frozen=True)
class Costs:
    """Cost of a one-way trade in one leg, and the annual fee for borrowed shares."""

    trade: float
    borrow: float


SCENARIOS = {
    "gross": Costs(0.0, 0.0),
    "low": Costs(0.0002, 0.0025),
    "base": Costs(0.0005, 0.0050),
    "double": Costs(0.0010, 0.0100),
    "severe": Costs(0.0020, 0.0300),
}


def signal(zscore: np.ndarray, threshold: float) -> np.ndarray:
    """The wanted position after each close: 1 is long a and short b, -1 the reverse, 0 none.

    Open beyond the threshold, close when the spread reaches its mean.
    """
    wanted = np.zeros(len(zscore), dtype=np.int64)
    state = 0
    for t, z in enumerate(zscore):
        if state * z >= 0:  # no position, or the spread has crossed its mean
            state = 0
            if abs(z) > threshold:
                state = -int(np.sign(z))
        wanted[t] = state
    return wanted


def simulate_pair(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    wanted: np.ndarray,
    delay: int,
    closes: bool = True,
    last_prices: tuple[int, int] | None = None,
    weights: tuple[np.ndarray, np.ndarray] | None = None,
    rebalance: bool = False,
) -> pd.DataFrame:
    """Trade one pair through its window.

    `closes` says whether the last row is the end of the trading window. It is False when the
    data ends first, and an open position is then only marked to market. `last_prices` gives the
    row of each stock's final price, for stocks that disappear during the window. `weights` are the
    dollars wanted in each leg, $1 each by default.

    Returns one row per day: the value of both legs after trading, cash before costs, the gross
    profit, the dollars traded and the dollars held short overnight.
    """
    size = len(wanted)
    ends = last_prices or (size, size)
    dollars = weights or (np.ones(size), np.ones(size))
    legs = [(np.nan_to_num(returns_a), ends[0] + 1), (np.nan_to_num(returns_b), ends[1] + 1)]
    last = size - 1
    value = [0.0, 0.0]
    cash = 0.0
    state = 0
    rows = np.zeros((size, 6))
    for t in range(size):
        short = -sum(min(v, 0.0) for v in value)
        profit = 0.0
        delisted = False
        for i, (returns, end) in enumerate(legs):
            change = returns[t]
            if t == end:
                delisted = True
                change = DELISTING_RETURN if value[i] > 0 else 0.0
            delisted = delisted or t > end
            profit += value[i] * change
            value[i] *= 1 + change
        target = int(wanted[t - delay]) if t >= delay else 0
        if delisted or (closes and t == last):
            target = 0
        traded = 0.0
        if target != state or (rebalance and target != 0):
            new = [0.0, 0.0]
            if target != 0:
                new = [target * dollars[0][t - delay], -target * dollars[1][t - delay]]
            traded = sum(abs(n - v) for n, v in zip(new, value, strict=True))
            cash -= sum(n - v for n, v in zip(new, value, strict=True))
            value, state = new, target
        rows[t] = (value[0], value[1], cash, profit, traded, short)
    return pd.DataFrame(rows, columns=["value_a", "value_b", "cash", "gross", "traded", "short"])


@dataclass(frozen=True)
class Result:
    """Daily totals per portfolio, and every trade."""

    daily: pd.DataFrame  # indexed by (formation_date, date): gross, traded, short, open
    trades: pd.DataFrame
    pairs: pd.DataFrame

    def returns(self, costs: Costs) -> pd.Series:
        """Daily strategy return on committed capital, averaged over the overlapping portfolios."""
        frame = self.daily
        borrow = costs.borrow / SESSIONS_PER_YEAR * frame["short"]
        net = frame["gross"] - costs.trade * frame["traded"] - borrow
        return net.groupby(level="date").mean().rename("return")


def _choose_pairs(
    formation: pd.DataFrame,
    candidates: list[tuple[str, str]],
    config: StrategyConfig,
    placebo: np.random.Generator | None,
) -> tuple[pd.DataFrame, int]:
    """The pairs to trade, and how many of the candidates pass the multiple-testing control."""
    n = config.pairs
    if n is None:
        return pd.DataFrame(candidates, columns=["a", "b"]), 0
    if placebo is not None:
        picked = sorted(placebo.choice(len(candidates), min(n, len(candidates)), replace=False))
        candidates = [candidates[i] for i in picked]
    if config.model == "distance":
        return distance_pairs(formation, candidates, n), 0
    return cointegrated_pairs(formation, candidates, n, config.min_reversion)


def _signals(
    config: StrategyConfig, a: np.ndarray, b: np.ndarray, days: int, pair: dict[Hashable, Any]
) -> PairSignal:
    model = config.model
    if model == "distance":
        return distance(a, b, days, pair["mean"], pair["std"])
    log_a, log_b = (np.log1p(np.nan_to_num(r)).cumsum() for r in (a, b))
    if model == "ols":
        return fixed_ols(log_a, log_b, days, pair["alpha"], pair["beta"], pair["std"])
    if model == "rolling_ols":
        return rolling_ols(log_a, log_b, days)
    if model in ("frozen", "basket"):
        return frozen(log_a, log_b, days, config.entry_threshold)
    return kalman(log_a, log_b, days)


def run_backtest(
    returns: pd.DataFrame,
    universe: pd.DataFrame,
    config: StrategyConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    placebo_seed: int | None = None,
    ignored_pairs: frozenset[frozenset[str]] = frozenset(),
) -> Result:
    """Form a portfolio at every formation date and trade it for the trading window.

    Portfolios formed shortly before `start` are included, because their windows reach into the
    period. Only days within the period are kept.

    With a placebo seed, the pairs are drawn at random from the same candidates instead of ranked.
    Ignored pairs are selected as usual but stay idle.
    """
    if returns.index[-1] > end:
        raise ValueError("returns reach beyond the period; cut them first")
    sessions = pd.DatetimeIndex(returns.index)
    first = start - pd.DateOffset(months=config.trading_months)
    placebo = None if placebo_seed is None else np.random.default_rng(placebo_seed)
    last_price = {t: int(np.flatnonzero(returns[t].notna())[-1]) for t in returns}
    formation_dates = universe["formation_date"].drop_duplicates()
    formation_dates = formation_dates[(formation_dates > first) & (formation_dates <= end)]

    daily, trades, chosen = [], [], []
    for date in formation_dates:
        in_formation = (sessions >= date - pd.DateOffset(months=config.formation_months)) & (
            sessions < date
        )
        window_end = date + pd.DateOffset(months=config.trading_months)
        in_trading = (sessions >= date) & (sessions < window_end)
        closes = bool((sessions >= window_end).any())

        members = universe[universe["formation_date"] == date]
        candidates = same_industry_pairs(members)
        names = sorted({t for pair in candidates for t in pair})
        formation = returns.loc[in_formation, names]
        pairs, survivors = _choose_pairs(formation, candidates, config, placebo)
        pairs["tested"], pairs["survivors"] = len(candidates), survivors
        pairs.insert(0, "formation_date", date)

        days = sessions[in_trading]
        history = returns.loc[in_formation | in_trading]
        drift: dict[str, np.ndarray] = {}
        if config.model == "basket":
            pairs, history, drift = _baskets(date, members, history)
            drift = {name: turnover[-len(days) :] for name, turnover in drift.items()}
        chosen.append(pairs)
        total = np.zeros((len(days), 4))
        offset = int(np.flatnonzero(in_trading)[0])
        for pair in pairs.to_dict("records"):
            name_a, name_b = pair["a"], pair["b"]
            if frozenset((name_a, name_b)) in ignored_pairs:
                continue
            a, b = history[name_a].to_numpy(), history[name_b].to_numpy()
            signals = _signals(config, a, b, len(days), pair)
            wanted = signal(signals.zscore, config.entry_threshold)
            result = simulate_pair(
                a[-len(days) :],
                b[-len(days) :],
                wanted,
                config.delay,
                closes,
                (last_price[name_a] - offset, last_price.get(name_b, len(sessions)) - offset),
                (signals.weight_a, signals.weight_b),
                signals.rebalance,
            )
            if name_b in drift:
                result["traded"] += drift[name_b] * result["value_b"].abs().shift(fill_value=0.0)
            is_open = result["value_a"].to_numpy() != 0
            total += np.column_stack([result[["gross", "traded", "short"]].to_numpy(), is_open])
            trades.extend(_trades(result, days, date, name_a, name_b, wanted, config.delay))
        frame = pd.DataFrame(
            total / (config.pairs or max(len(pairs), 1)),
            columns=["gross", "traded", "short", "open"],
        )
        frame.index = pd.MultiIndex.from_product([[date], days], names=["formation_date", "date"])
        daily.append(frame)

    table = pd.concat(daily)
    table = table[table.index.get_level_values("date") >= start]
    return Result(table, pd.DataFrame(trades), pd.concat(chosen, ignore_index=True))


def _baskets(
    date: pd.Timestamp, members: pd.DataFrame, history: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Every stock paired with the equally weighted rest of its industry.

    Also returns the share of a basket that is traded each day to restore equal weights.
    """
    baskets = industry_baskets(members)
    returns, drift = {}, {}
    for ticker, peers in baskets.items():
        table = history[peers]
        mean = table.mean(axis=1)
        name = f"peers of {ticker}"
        returns[name] = mean
        drift[name] = table.sub(mean, axis=0).abs().mean(axis=1).fillna(0.0).to_numpy()
    pairs = pd.DataFrame({"a": list(baskets), "b": [f"peers of {t}" for t in baskets]})
    pairs.insert(0, "formation_date", date)
    pairs["tested"], pairs["survivors"] = len(pairs), 0
    stocks = history[list(baskets)]
    return pairs, pd.concat([stocks, pd.DataFrame(returns)], axis=1), drift


def _trades(
    result: pd.DataFrame,
    days: pd.DatetimeIndex,
    formation_date: pd.Timestamp,
    a: str,
    b: str,
    wanted: np.ndarray,
    delay: int,
) -> list[dict[str, object]]:
    """Summarise each completed or still open trade of one pair."""
    side = np.sign(result["value_a"].to_numpy()).astype(int)
    profit = result["gross"].to_numpy()
    trades: list[dict[str, object]] = []
    entry: int | None = None
    for t in range(len(side)):
        before = side[t - 1] if t else 0
        if side[t] == before:
            continue
        if entry is not None:
            by_signal = t >= delay and wanted[t - delay] != before
            trades.append(
                {
                    "formation_date": formation_date,
                    "a": a,
                    "b": b,
                    "side": before,
                    "entry": days[entry],
                    "exit": days[t],
                    "sessions": t - entry,
                    "gross": profit[entry + 1 : t + 1].sum(),
                    "converged": by_signal,
                }
            )
        entry = t if side[t] != 0 else None
    return trades
