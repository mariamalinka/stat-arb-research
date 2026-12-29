"""Every model must recover known parameters from simulated data."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.stattools import coint

from statarb.backtest import SCENARIOS, _baskets, run_backtest
from statarb.cointegration import (
    benjamini_hochberg,
    cointegration_table,
    engle_granger,
    regress,
    reversion_speed,
)
from statarb.config import StrategyConfig
from statarb.data.calendar import month_starts, trading_sessions
from statarb.kalman import (
    Variances,
    estimate_variances,
    kalman_filter,
    negative_log_likelihood,
)
from statarb.metrics import sharpe
from statarb.models import MAX_HEDGE_RATIO, ROLLING_WINDOW, fixed_ols, frozen, kalman, rolling_ols


def ornstein_uhlenbeck(
    rng: np.random.Generator, shape: tuple[int, int], speed: float, sigma: float
) -> np.ndarray:
    """Columns of daily values that revert to zero with the given speed per year."""
    slope = np.exp(-speed / 252)
    values = np.zeros(shape)
    values[0] = rng.normal(0, sigma / np.sqrt(1 - slope**2), shape[1])
    for t in range(1, shape[0]):
        values[t] = slope * values[t - 1] + rng.normal(0, sigma, shape[1])
    return values


def walks(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return np.cumsum(rng.normal(0, 0.015, shape), axis=0)


def test_engle_granger_matches_statsmodels() -> None:
    rng = np.random.default_rng(1)
    x = walks(rng, (252, 6))
    y = 0.8 * x + ornstein_uhlenbeck(rng, (252, 6), 20.0, 0.01)
    y[:, 3:] = walks(rng, (252, 3))
    _, pvalues = engle_granger(y, x)
    expected = [coint(y[:, i], x[:, i], maxlag=1, autolag=None)[1] for i in range(6)]
    np.testing.assert_allclose(pvalues, expected, rtol=1e-6)


def test_cointegration_recovers_the_hedge_ratio_and_speed() -> None:
    rng = np.random.default_rng(2)
    x = walks(rng, (252 * 20, 50))
    y = 0.1 + 1.4 * x + ornstein_uhlenbeck(rng, x.shape, 20.0, 0.01)
    fit, pvalues = engle_granger(y, x)
    assert fit.beta.mean() == pytest.approx(1.4, abs=0.01)
    assert pvalues.max() < 0.01
    assert np.median(reversion_speed(fit.residuals)) == pytest.approx(20.0, rel=0.1)


def test_short_samples_overstate_the_speed() -> None:
    """The bias that the speed filter inherits: one year of data makes reversion look faster."""
    rng = np.random.default_rng(3)
    x = walks(rng, (252, 2000))
    y = x + ornstein_uhlenbeck(rng, x.shape, 8.4, 0.01)
    estimated = reversion_speed(regress(y, x).residuals)
    assert np.median(estimated) > 1.4 * 8.4


def test_unrelated_stocks_are_rarely_called_cointegrated() -> None:
    rng = np.random.default_rng(4)
    _, pvalues = engle_granger(walks(rng, (252, 3000)), walks(rng, (252, 3000)))
    assert (pvalues < 0.05).mean() == pytest.approx(0.05, abs=0.02)
    assert benjamini_hochberg(pvalues, 0.10) <= 5


def test_benjamini_hochberg_by_hand() -> None:
    # Limits at 10% for five tests: 0.02, 0.04, 0.06, 0.08, 0.10
    assert benjamini_hochberg(np.array([0.30, 0.055, 0.001, 0.045, 0.50]), 0.10) == 3
    assert benjamini_hochberg(np.array([0.5, 0.9]), 0.10) == 0


def test_table_uses_the_larger_pvalue() -> None:
    rng = np.random.default_rng(5)
    x = walks(rng, (252, 1))[:, 0]
    y = 2.0 * x + ornstein_uhlenbeck(rng, (252, 1), 60.0, 0.01)[:, 0]
    frame = pd.DataFrame({"X": x, "Y": y})
    row = cointegration_table(frame, [("X", "Y")]).iloc[0]
    both = [engle_granger(*(frame[[k]].to_numpy() for k in o))[1][0] for o in ("XY", "YX")]
    assert row["pvalue"] == max(both)
    slopes = {"X": 0.5, "Y": 2.0}
    assert row["beta"] == pytest.approx(slopes[row["a"]], rel=0.1)


class _Reference(MLEModel):
    """The same model written for statsmodels, as an independent check of the filter."""

    def __init__(self, y: np.ndarray, x: np.ndarray, v: Variances) -> None:
        super().__init__(y, k_states=2, k_posdef=2)
        self["design"] = np.vstack([np.ones_like(x), x])[None]
        self["transition"] = self["selection"] = np.eye(2)
        self["obs_cov"] = np.array([[v.r]])
        self["state_cov"] = np.diag([v.q_alpha, v.q_beta])
        start = np.eye(2) + np.diag([v.q_alpha, v.q_beta])
        self.ssm.initialize_known(np.array([0.0, 1.0]), start)


def test_kalman_filter_matches_statsmodels() -> None:
    rng = np.random.default_rng(6)
    x = walks(rng, (300, 1))[:, 0]
    y = 0.3 + 1.2 * x + rng.normal(0, 0.01, 300)
    v = Variances(1e-4, 1e-6, 1e-5)
    ours, reference = kalman_filter(y, x, v), _Reference(y, x, v).ssm.filter()
    np.testing.assert_allclose(ours.error, reference.forecasts_error[0], atol=1e-8)
    np.testing.assert_allclose(ours.variance, reference.forecasts_error_cov[0, 0], rtol=1e-6)
    np.testing.assert_allclose(ours.beta, reference.filtered_state[1], atol=1e-7)


def test_kalman_recovers_variances_and_tracks_the_hedge_ratio() -> None:
    rng = np.random.default_rng(7)
    size = 4000
    x = rng.normal(0, 0.3, size)
    true = Variances(1e-4, 1e-6, 4e-6)
    alpha = np.cumsum(rng.normal(0, true.q_alpha**0.5, size))
    beta = 1.0 + np.cumsum(rng.normal(0, true.q_beta**0.5, size))
    y = alpha + beta * x + rng.normal(0, true.r**0.5, size)
    found = estimate_variances(y, x)
    assert found.r == pytest.approx(true.r, rel=0.1)
    assert found.q_alpha == pytest.approx(true.q_alpha, rel=0.5)
    assert found.q_beta == pytest.approx(true.q_beta, rel=0.5)
    assert negative_log_likelihood(y, x, found) <= negative_log_likelihood(y, x, true)
    error = kalman_filter(y, x, found).beta[100:] - beta[100:]
    assert np.sqrt((error**2).mean()) < 0.03


def test_large_state_noise_absorbs_the_divergence() -> None:
    """Why the filter can hurt: a flexible hedge ratio explains the spread away."""
    rng = np.random.default_rng(8)
    x = walks(rng, (252, 1))[:, 0]
    y = x + ornstein_uhlenbeck(rng, (252, 1), 15.0, 0.01)[:, 0]
    stiff = kalman_filter(y, x, Variances(1e-4, 1e-10, 1e-10)).error[50:]
    loose = kalman_filter(y, x, Variances(1e-6, 1e-4, 1e-4)).error[50:]

    def persistence(e: np.ndarray) -> float:
        return float(np.corrcoef(e[1:], e[:-1])[0, 1])

    assert persistence(stiff) > 0.8
    assert persistence(loose) < 0.3


@pytest.mark.parametrize("model", ["ols", "rolling_ols", "kalman", "frozen"])
def test_signals_do_not_look_ahead(model: str) -> None:
    rng = np.random.default_rng(9)
    a, b = walks(rng, (380, 2)).T
    changed_a, changed_b = a.copy(), b.copy()
    changed_a[300:] += rng.normal(0, 0.1, 80)
    changed_b[300:] += rng.normal(0, 0.1, 80)

    def run(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if model == "ols":
            signal = fixed_ols(y, x, 126, 0.0, 1.0, 0.1)
        elif model == "frozen":
            signal = frozen(y, x, 126, 1.0)
        else:
            signal = (rolling_ols if model == "rolling_ols" else kalman)(y, x, 126)
        return np.column_stack([signal.zscore, signal.weight_a, signal.weight_b])

    known = 300 - (380 - 126)
    np.testing.assert_array_equal(run(a, b)[:known], run(changed_a, changed_b)[:known])


def test_rolling_window_matches_a_plain_regression() -> None:
    rng = np.random.default_rng(10)
    b = walks(rng, (200, 1))[:, 0]
    a = 1.5 * b + rng.normal(0, 0.01, 200)
    signal = rolling_ols(a, b, 50)
    fit = regress(a[-ROLLING_WINDOW:, None], b[-ROLLING_WINDOW:, None])
    std = fit.residuals[:, 0].std(ddof=2)
    assert signal.zscore[-1] == pytest.approx(fit.residuals[-1, 0] / std * 1.0, rel=0.02)
    assert signal.weight_b[-1] / signal.weight_a[-1] == pytest.approx(fit.beta[0])
    np.testing.assert_allclose(signal.weight_a + signal.weight_b, 2.0)


@pytest.mark.parametrize("model", ["ols", "rolling_ols", "frozen", "basket"])
def test_backtest_finds_simulated_cointegration(model: str) -> None:
    sessions = trading_sessions(date(2004, 1, 1), date(2005, 12, 31))
    rng = np.random.default_rng(11)
    names = [f"S{i:02d}" for i in range(12)]
    common = walks(rng, (len(sessions), 1))
    prices = common + ornstein_uhlenbeck(rng, (len(sessions), 12), 25.0, 0.012)
    returns = pd.DataFrame(np.expm1(np.diff(prices, axis=0, prepend=0)), sessions, names)
    dates = [d for d in month_starts(sessions) if d.year == 2005]
    universe = pd.DataFrame(
        [(d, t, "X") for d in dates for t in names],
        columns=["formation_date", "ticker", "industry"],
    )
    pairs = None if model == "basket" else 5
    config = StrategyConfig("test", model, 2.0, pairs, 12, 6, 1)
    result = run_backtest(returns, universe, config, pd.Timestamp("2005-01-01"), sessions[-1])
    assert sharpe(result.returns(SCENARIOS["base"])) > 2
    if model != "basket":
        assert (result.pairs["survivors"] > 0).all()


def test_frozen_hedge_follows_one_regression_per_trade() -> None:
    rng = np.random.default_rng(12)
    a, b = walks(rng, (400, 2)).T
    threshold = 1.5
    held = frozen(a, b, 200, threshold)
    rolling = rolling_ols(a, b, 200)
    now_a, now_b = a[-200:], b[-200:]
    trades = 0
    entry: int | None = None
    for t in range(200):
        if entry is None:
            assert held.zscore[t] in (0.0, rolling.zscore[t])
            if abs(held.zscore[t]) > threshold:
                entry, trades = t, trades + 1
                ratio = held.weight_b[t] / held.weight_a[t]
                assert 1 / MAX_HEDGE_RATIO <= ratio <= MAX_HEDGE_RATIO
                window_a, window_b = a[200 + t - 59 : 200 + t + 1], b[200 + t - 59 : 200 + t + 1]
                fit = regress(window_a[:, None], window_b[:, None])
                std = fit.residuals[:, 0].std(ddof=0) * np.sqrt(60 / 58)
            continue
        gap = (now_a[t] - fit.alpha[0] - fit.beta[0] * now_b[t]) / std
        if gap * held.zscore[entry] > 0:
            assert held.zscore[t] == pytest.approx(gap)
            assert held.weight_a[t] == held.weight_a[entry]
        else:
            assert held.zscore[t] == 0
            entry = None
    assert trades >= 2


def test_basket_is_the_average_of_the_other_stocks() -> None:
    sessions = trading_sessions(date(2004, 1, 1), date(2005, 6, 30))
    rng = np.random.default_rng(13)
    names = ["A", "B", "C", "D", "E", "F"]
    returns = pd.DataFrame(rng.normal(0, 0.01, (len(sessions), 6)), sessions, names)
    formed = next(d for d in month_starts(sessions) if d.year == 2005)
    members = pd.DataFrame(
        {"formation_date": formed, "ticker": names, "industry": ["X"] * 4 + ["Y"] * 2}
    )
    pairs, history, drift = _baskets(formed, members, returns)
    assert list(pairs["a"]) == ["A", "B", "C", "D"]  # two stocks are too few for a basket
    others = returns[["B", "C", "D"]]
    pd.testing.assert_series_equal(history["peers of A"], others.mean(axis=1), check_names=False)
    day = others.iloc[7]
    assert drift["peers of A"][7] == pytest.approx((day - day.mean()).abs().sum() / 3)
