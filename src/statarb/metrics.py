"""Performance measures for daily returns on committed capital."""

from __future__ import annotations

import numpy as np
import pandas as pd

from statarb.backtest import SCENARIOS, SESSIONS_PER_YEAR, Costs, Result


def monthly(returns: pd.Series) -> pd.Series:
    """Monthly returns. Gains are not reinvested, so days add up."""
    return returns.groupby(pd.DatetimeIndex(returns.index).to_period("M")).sum()


def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio. The positions finance themselves, so no rate is subtracted."""
    return float(returns.mean() / returns.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR))


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall of the cumulative profit, as a share of committed capital."""
    wealth = returns.cumsum()
    return float((wealth - wealth.cummax().clip(lower=0)).min())


def newey_west_t(values: pd.Series, lags: int) -> float:
    """t-statistic of the mean, robust to autocorrelation from overlapping portfolios."""
    x = values.to_numpy() - values.mean()
    n = len(x)
    variance = x @ x / n
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (x[lag:] @ x[:-lag]) / n
    return float(values.mean() / np.sqrt(variance / n))


def break_even_cost(result: Result, borrow: float) -> float:
    """The one-way cost per leg at which the mean net return is zero."""
    before = result.returns(Costs(0.0, borrow)).mean()
    traded = result.daily["traded"].groupby(level="date").mean().mean()
    return float(before / traded)


def summarise(result: Result, market: pd.Series) -> dict[str, float | dict[str, float]]:
    """The figures reported for every configuration."""
    base = result.returns(SCENARIOS["base"])
    by_month = monthly(base)
    traded = result.daily["traded"].groupby(level="date").mean()
    aligned = pd.concat([base, market], axis=1, join="inner").to_numpy()
    covariance = np.cov(aligned.T)
    return {
        "monthly_mean": {
            name: float(monthly(result.returns(costs)).mean()) for name, costs in SCENARIOS.items()
        },
        "sharpe": {name: sharpe(result.returns(costs)) for name, costs in SCENARIOS.items()},
        "monthly_t": newey_west_t(by_month, lags=6),
        "annual_volatility": float(base.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)),
        "max_drawdown": max_drawdown(base),
        "worst_month": float(by_month.min()),
        "break_even_cost": break_even_cost(result, SCENARIOS["base"].borrow),
        "annual_turnover": float(traded.mean() * SESSIONS_PER_YEAR),
        "market_beta": float(covariance[0, 1] / covariance[1, 1]),
        "share_of_pairs_open": float(result.daily["open"].mean()),
        "trades": len(result.trades),
        "converged": float(result.trades["converged"].mean()),
        "mean_holding_sessions": float(result.trades["sessions"].mean()),
    }
