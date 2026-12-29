"""A Kalman filter for a hedge ratio that drifts over time.

    y(t) = alpha(t) + beta(t) * x(t) + noise,       noise ~ N(0, r)
    alpha and beta each follow a random walk with variances q_alpha and q_beta

The three variances are estimated on the formation window only. Trading uses the one-step-ahead
forecast error, which compares today's price with a forecast made yesterday. Smoothed states would
use future prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

BURN_IN = 10  # first forecasts reflect the vague starting state, not the data
START_VARIANCE = 1.0
_BOUNDS = (np.log(1e-14), np.log(1.0))


@njit(cache=True)
def _filter(
    y: np.ndarray, x: np.ndarray, r: float, q_alpha: float, q_beta: float, start: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = len(y)
    error, variance = np.empty(size), np.empty(size)
    alphas, betas = np.empty(size), np.empty(size)
    alpha, beta = 0.0, 1.0
    p11, p12, p22 = start, 0.0, start  # covariance of the state
    for t in range(size):
        p11 += q_alpha
        p22 += q_beta
        c1 = p11 + p12 * x[t]
        c2 = p12 + p22 * x[t]
        error[t] = y[t] - alpha - beta * x[t]
        variance[t] = c1 + c2 * x[t] + r
        g1, g2 = c1 / variance[t], c2 / variance[t]
        alpha += g1 * error[t]
        beta += g2 * error[t]
        p11 -= g1 * c1
        p12 -= g1 * c2
        p22 -= g2 * c2
        alphas[t], betas[t] = alpha, beta
    return error, variance, alphas, betas


@njit(cache=True)
def _negative_log_likelihood(
    y: np.ndarray, x: np.ndarray, r: float, q_alpha: float, q_beta: float, start: float, burn: int
) -> float:
    error, variance, _, _ = _filter(y, x, r, q_alpha, q_beta, start)
    total = 0.0
    for t in range(burn, len(y)):
        total += np.log(2 * np.pi * variance[t]) + error[t] ** 2 / variance[t]
    return 0.5 * total


@dataclass(frozen=True)
class Variances:
    r: float
    q_alpha: float
    q_beta: float


@dataclass(frozen=True)
class Filtered:
    error: np.ndarray  # today's price minus yesterday's forecast
    variance: np.ndarray  # predicted variance of that error
    alpha: np.ndarray  # state after today's price
    beta: np.ndarray


def kalman_filter(y: np.ndarray, x: np.ndarray, variances: Variances) -> Filtered:
    """Run the filter forwards. Each value uses data up to its own day only."""
    return Filtered(
        *_filter(y, x, variances.r, variances.q_alpha, variances.q_beta, START_VARIANCE)
    )


def negative_log_likelihood(y: np.ndarray, x: np.ndarray, variances: Variances) -> float:
    return float(
        _negative_log_likelihood(
            y, x, variances.r, variances.q_alpha, variances.q_beta, START_VARIANCE, BURN_IN
        )
    )


def estimate_variances(y: np.ndarray, x: np.ndarray) -> Variances:
    """Maximum likelihood, started from a slowly and a quickly drifting state."""
    design = np.column_stack([np.ones_like(x), x])
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    noise = max(float(residual.var()), 1e-10)

    def objective(logs: np.ndarray) -> float:
        return negative_log_likelihood(y, x, Variances(*np.exp(logs)))

    best = None
    for share in (1e-3, 1e-1):
        start = np.clip(np.log([noise, noise * share, noise * share]), *_BOUNDS)
        found = minimize(objective, start, method="L-BFGS-B", bounds=[_BOUNDS] * 3)
        if best is None or found.fun < best.fun:
            best = found
    assert best is not None
    return Variances(*(float(v) for v in np.exp(best.x)))
