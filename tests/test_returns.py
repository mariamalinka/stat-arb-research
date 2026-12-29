from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from statarb.config import ReturnFix, load_data_config, load_strategy_config
from statarb.data.synthetic import random_walk_prices
from statarb.returns import corrected_returns, period_dates

CONFIGS = Path(__file__).parents[1] / "configs"


def test_correction_changes_one_day_only(sessions: pd.DatetimeIndex) -> None:
    frame = random_walk_prices(["A"], sessions, seed=1)["A"]
    plain = corrected_returns("A", frame, {})
    fix = ReturnFix(sessions[50].date(), 0.02, "test")
    fixed = corrected_returns("A", frame, {"A": [fix]})
    assert fixed[sessions[50]] == 0.02
    pd.testing.assert_series_equal(fixed.drop(sessions[50]), plain.drop(sessions[50]))
    with pytest.raises(KeyError):
        corrected_returns("A", frame, {"A": [ReturnFix(date(2004, 1, 3), 0.0, "a Saturday")]})


def test_holdout_is_locked() -> None:
    with pytest.raises(PermissionError):
        period_dates("holdout")


def test_shipped_configurations_load() -> None:
    config = load_data_config(CONFIGS / "data.yaml")
    assert all(fix.reason for fixes in config.manual.returns.values() for fix in fixes)
    strategies = [load_strategy_config(p) for p in sorted((CONFIGS / "strategies").glob("*.yaml"))]
    assert len(strategies) <= 15
    assert len(strategies) == 15
    assert {s.entry_threshold for s in strategies} == {1.5, 2.0, 2.5}
