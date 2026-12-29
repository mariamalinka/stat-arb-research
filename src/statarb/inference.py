"""Statistical tests: deflated Sharpe ratio, bootstrap intervals and factor regressions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.bootstrap import StationaryBootstrap, optimal_block_length
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329
RESAMPLES = 10_000
SEED = 20261229


def expected_best_sharpe(trial_sharpes: np.ndarray) -> float:
    """The best Sharpe ratio to expect from this many trials if none had any skill."""
    n = len(trial_sharpes)
    spread = np.std(trial_sharpes, ddof=1)
    first, second = norm.ppf(1 - 1 / n), norm.ppf(1 - 1 / (n * np.e))
    return float(spread * ((1 - EULER_MASCHERONI) * first + EULER_MASCHERONI * second))


def deflated_sharpe(returns: pd.Series, trial_sharpes: np.ndarray) -> float:
    """Probability that the true Sharpe ratio exceeds the best one expected from luck.

    Bailey and Lopez de Prado (2014). All Sharpe ratios are per day, not annualised.
    """
    x = returns.to_numpy()
    observed = x.mean() / x.std(ddof=1)
    benchmark = expected_best_sharpe(trial_sharpes)
    raw_kurtosis = kurtosis(x, fisher=False)
    scale = np.sqrt(1 - skew(x) * observed + (raw_kurtosis - 1) / 4 * observed**2)
    return float(norm.cdf((observed - benchmark) * np.sqrt(len(x) - 1) / scale))


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    block_length: float


def bootstrap_mean(values: pd.Series) -> Interval:
    """95% percentile interval of the mean, from the stationary bootstrap."""
    block = max(1.0, float(optimal_block_length(values.to_numpy())["stationary"].iloc[0]))
    bootstrap = StationaryBootstrap(block, values.to_numpy(), seed=SEED)  # type: ignore[arg-type]
    low, high = bootstrap.conf_int(np.mean, RESAMPLES, method="percentile", size=0.95).ravel()
    return Interval(float(values.mean()), float(low), float(high), block)


def bootstrap_sharpe(returns: pd.Series) -> Interval:
    """95% percentile interval of the annualised Sharpe ratio of daily returns."""

    def ratio(x: np.ndarray) -> float:
        return float(x.mean() / x.std(ddof=1) * np.sqrt(252))

    values = returns.to_numpy()
    block = max(1.0, float(optimal_block_length(values)["stationary"].iloc[0]))
    bootstrap = StationaryBootstrap(block, values, seed=SEED)  # type: ignore[arg-type]
    interval = bootstrap.conf_int(ratio, RESAMPLES, method="percentile", size=0.95)  # type: ignore[arg-type]
    low, high = interval.ravel()
    return Interval(ratio(values), float(low), float(high), block)


def factor_regression(
    returns: pd.Series, factors: pd.DataFrame, lags: int = 21
) -> dict[str, float]:
    """Alpha and betas from daily returns, with Newey-West standard errors.

    Alpha is per year. The strategy finances itself, so the risk-free rate is not subtracted.
    """
    names = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    data = pd.concat([returns.rename("strategy"), factors[names]], axis=1, join="inner").dropna()
    fit = sm.OLS(data["strategy"], sm.add_constant(data[names])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    result = {"alpha": float(fit.params["const"] * 252), "alpha_t": float(fit.tvalues["const"])}
    result |= {f"{name}_beta": float(fit.params[name]) for name in names}
    result |= {f"{name}_t": float(fit.tvalues[name]) for name in names}
    return result | {"r_squared": float(fit.rsquared), "days": len(data)}
