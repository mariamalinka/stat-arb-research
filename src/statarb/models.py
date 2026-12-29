"""Turns a selected pair into daily signals and hedge ratios, one function for each model.

Each function receives the pair's history from the start of the formation window. The value for a
day uses data up to that day's close. Only the trading days are returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from statarb.kalman import estimate_variances, kalman_filter

ROLLING_WINDOW = 60
MAX_HEDGE_RATIO = 3.0
GROSS_EXPOSURE = 2.0  # dollars in both legs together, for $1 of committed capital


@dataclass(frozen=True)
class PairSignal:
    zscore: np.ndarray
    weight_a: np.ndarray  # dollars in each leg, both positive; the signal decides the side
    weight_b: np.ndarray
    rebalance: bool  # adjust an open position every day, or keep its shares until the exit


def _weights(beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dollars in proportion 1 : beta, adding up to the gross exposure."""
    safe = np.where(beta > 0, beta, 1.0)
    return GROSS_EXPOSURE / (1 + safe), GROSS_EXPOSURE * safe / (1 + safe)


def distance(
    returns_a: np.ndarray, returns_b: np.ndarray, days: int, mean: float, std: float
) -> PairSignal:
    """M0: the gap between two normalised price indices, with equal dollars in both legs."""
    a = np.cumprod(1 + np.nan_to_num(returns_a))
    b = np.cumprod(1 + np.nan_to_num(returns_b))
    zscore = ((a - b - mean) / std)[-days:]
    return PairSignal(zscore, *_weights(np.ones(days)), rebalance=False)


def fixed_ols(
    a: np.ndarray, b: np.ndarray, days: int, alpha: float, beta: float, std: float
) -> PairSignal:
    """M1: the formation regression stays in force for the whole trading window."""
    zscore = (a[-days:] - alpha - beta * b[-days:]) / std
    return PairSignal(zscore, *_weights(np.full(days, beta)), rebalance=False)


def _rolling_regression(
    a: np.ndarray, b: np.ndarray, days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Today's residual, its standard deviation and the slope, from the latest 60 sessions."""
    windows_a = np.lib.stride_tricks.sliding_window_view(a, ROLLING_WINDOW)[-days:]
    windows_b = np.lib.stride_tricks.sliding_window_view(b, ROLLING_WINDOW)[-days:]
    mean_a, mean_b = windows_a.mean(axis=1), windows_b.mean(axis=1)
    centred_a, centred_b = windows_a - mean_a[:, None], windows_b - mean_b[:, None]
    beta = (centred_a * centred_b).sum(axis=1) / (centred_b**2).sum(axis=1)
    residuals = centred_a - beta[:, None] * centred_b
    std = np.sqrt((residuals**2).sum(axis=1) / (ROLLING_WINDOW - 2))
    return residuals[:, -1], std, beta


def rolling_ols(a: np.ndarray, b: np.ndarray, days: int) -> PairSignal:
    """M2: the regression is repeated every day on the latest 60 sessions."""
    residual, std, beta = _rolling_regression(a, b, days)
    return _drifting(residual / std, beta)


def frozen(a: np.ndarray, b: np.ndarray, days: int, threshold: float) -> PairSignal:
    """R1 to R3: M2's entry, but the regression of the entry day stays in force until the exit.

    Between trades the z-score is M2's, or zero when the hedge ratio is outside its limits. The day
    a trade closes also shows zero, so a new trade can start on the next day at the earliest.
    """
    residual, std, beta = _rolling_regression(a, b, days)
    usable = (beta >= 1 / MAX_HEDGE_RATIO) & (beta <= MAX_HEDGE_RATIO)
    rolling = np.where(usable, residual / std, 0.0)
    now_a, now_b = a[-days:], b[-days:]
    zscore, hedge = np.zeros(days), beta.copy()
    entry: int | None = None
    for t in range(days):
        if entry is None:
            zscore[t] = rolling[t]
            entry = t if abs(rolling[t]) > threshold else None
            continue
        moved = now_a[t] - now_a[entry] - beta[entry] * (now_b[t] - now_b[entry])
        gap = (residual[entry] + moved) / std[entry]
        hedge[t] = beta[entry]
        if gap * residual[entry] > 0:
            zscore[t] = gap
        else:
            entry = None
    return PairSignal(zscore, *_weights(hedge), rebalance=False)


def kalman(a: np.ndarray, b: np.ndarray, days: int) -> PairSignal:
    """M3 and M4: hedge ratio and mean drift as estimated by the Kalman filter."""
    formation = slice(0, len(a) - days)
    centre = b[formation].mean()  # separates the level from the slope
    variances = estimate_variances(a[formation], b[formation] - centre)
    filtered = kalman_filter(a, b - centre, variances)
    zscore = filtered.error / np.sqrt(filtered.variance)
    return _drifting(zscore[-days:], filtered.beta[-days:])


def _drifting(zscore: np.ndarray, beta: np.ndarray) -> PairSignal:
    # Without a positive hedge ratio there is no hedge. A z-score of exactly zero closes the trade.
    return PairSignal(np.where(beta > 0, zscore, 0.0), *_weights(beta), rebalance=True)
