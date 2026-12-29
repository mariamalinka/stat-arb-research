import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from statarb.inference import (
    bootstrap_mean,
    deflated_sharpe,
    expected_best_sharpe,
    factor_regression,
)


def test_expected_best_sharpe_matches_simulation() -> None:
    rng = np.random.default_rng(1)
    best = rng.normal(0, 0.03, (20_000, 15)).max(axis=1).mean()
    trials = norm.ppf((np.arange(15) + 0.5) / 15)
    trials = trials / trials.std(ddof=1) * 0.03
    assert expected_best_sharpe(trials) == pytest.approx(best, rel=0.05)


def test_deflated_sharpe_separates_skill_from_luck() -> None:
    rng = np.random.default_rng(2)
    noise = rng.standard_normal((1750, 15)) * 0.01
    noise -= noise.mean(axis=0) - rng.normal(0, 0.01 / np.sqrt(1750), 15)
    trials = noise.mean(axis=0) / noise.std(axis=0, ddof=1)
    lucky = pd.Series(noise[:, trials.argmax()])
    assert deflated_sharpe(lucky, trials) < 0.95
    assert deflated_sharpe(lucky + 0.0015, trials) > 0.99


def test_bootstrap_interval_covers_and_repeats() -> None:
    values = pd.Series(np.random.default_rng(3).normal(1.0, 1.0, 400))
    interval = bootstrap_mean(values)
    assert interval.low < values.mean() < interval.high
    assert interval.high - interval.low == pytest.approx(2 * 1.96 / 20, rel=0.25)
    assert bootstrap_mean(values) == interval


def test_factor_regression_recovers_betas() -> None:
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2010-01-01", periods=2500)
    names = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    factors = pd.DataFrame(rng.normal(0, 0.01, (2500, 6)), days, names)
    noise = rng.normal(0, 0.001, 2500)
    strategy = 0.0002 + 0.3 * factors["mkt_rf"] - 0.2 * factors["mom"] + noise
    result = factor_regression(strategy, factors)
    assert result["alpha"] == pytest.approx(0.0504, rel=0.15)
    assert result["mkt_rf_beta"] == pytest.approx(0.3, abs=0.01)
    assert result["mom_beta"] == pytest.approx(-0.2, abs=0.01)
    assert abs(result["smb_t"]) < 3
