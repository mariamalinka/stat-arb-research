"""Engle-Granger cointegration tests for many pairs at once, and mean-reversion speed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp

SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class Regression:
    """y = alpha + beta * x + residual, one regression for each column."""

    alpha: np.ndarray
    beta: np.ndarray
    residuals: np.ndarray


def regress(y: np.ndarray, x: np.ndarray) -> Regression:
    """Ordinary least squares for every column of y on the same column of x."""
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    beta = ((x - mean_x) * (y - mean_y)).sum(axis=0) / ((x - mean_x) ** 2).sum(axis=0)
    alpha = mean_y - beta * mean_x
    return Regression(alpha, beta, y - alpha - beta * x)


def residual_adf(residuals: np.ndarray) -> np.ndarray:
    """Dickey-Fuller t-statistics with one lagged difference and no constant.

    Regresses d(t) on u(t-1) and d(t-1) for every column, by the formula for two regressors.
    """
    change = np.diff(residuals, axis=0)
    level, lagged, target = residuals[1:-1], change[:-1], change[1:]
    s11, s22 = (level**2).sum(axis=0), (lagged**2).sum(axis=0)
    s12 = (level * lagged).sum(axis=0)
    t1, t2 = (level * target).sum(axis=0), (lagged * target).sum(axis=0)
    determinant = s11 * s22 - s12**2
    rho = (s22 * t1 - s12 * t2) / determinant
    phi = (s11 * t2 - s12 * t1) / determinant
    error = target - rho * level - phi * lagged
    variance = (error**2).sum(axis=0) / (len(target) - 2)
    statistic: np.ndarray = rho / np.sqrt(variance * s22 / determinant)
    return statistic


def engle_granger(y: np.ndarray, x: np.ndarray) -> tuple[Regression, np.ndarray]:
    """The first-stage regression and the p-value of "no cointegration" for every column."""
    regression = regress(y, x)
    statistics = residual_adf(regression.residuals)
    return regression, np.array([mackinnonp(s, regression="c", N=2) for s in statistics])


def reversion_speed(residuals: np.ndarray) -> np.ndarray:
    """Speed of mean reversion per year, from an AR(1) fit to every column.

    An AR(1) coefficient b gives -252 ln(b). It is infinite when b is not positive.
    """
    now, before = residuals[1:], residuals[:-1]
    now, before = now - now.mean(axis=0), before - before.mean(axis=0)
    slope = (now * before).sum(axis=0) / (before**2).sum(axis=0)
    speed: np.ndarray = np.where(
        slope > 0, -SESSIONS_PER_YEAR * np.log(np.clip(slope, 1e-300, None)), np.inf
    )
    return speed


def benjamini_hochberg(pvalues: np.ndarray, rate: float) -> int:
    """How many tests survive at the given false discovery rate."""
    ordered = np.sort(pvalues)
    passed = np.flatnonzero(ordered <= rate * np.arange(1, len(ordered) + 1) / len(ordered))
    return int(passed[-1]) + 1 if len(passed) else 0


def cointegration_table(log_index: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Test every pair in both orders.

    The larger p-value ranks the pair, since the result depends on the order. The order with the
    smaller p-value decides which stock is the dependent variable `a`.
    """
    first = log_index[[a for a, _ in pairs]].to_numpy()
    second = log_index[[b for _, b in pairs]].to_numpy()
    forward, p_forward = engle_granger(first, second)
    backward, p_backward = engle_granger(second, first)
    keep = p_forward <= p_backward
    residuals = np.where(keep, forward.residuals, backward.residuals)
    return pd.DataFrame(
        {
            "a": [p[0] if k else p[1] for p, k in zip(pairs, keep, strict=True)],
            "b": [p[1] if k else p[0] for p, k in zip(pairs, keep, strict=True)],
            "pvalue": np.maximum(p_forward, p_backward),
            "alpha": np.where(keep, forward.alpha, backward.alpha),
            "beta": np.where(keep, forward.beta, backward.beta),
            "std": residuals.std(axis=0, ddof=2),
            "speed": reversion_speed(residuals),
        }
    )
