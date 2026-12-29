from datetime import date

import pandas as pd
import pytest

from statarb.config import QualityConfig, UniverseConfig
from statarb.data.calendar import trading_sessions


@pytest.fixture(scope="session")
def sessions() -> pd.DatetimeIndex:
    return trading_sessions(date(2004, 1, 1), date(2005, 12, 31))


@pytest.fixture
def quality_config() -> QualityConfig:
    return QualityConfig(max_abs_move=0.40, stale_run=5, max_split_day_dividend=0.05)


@pytest.fixture
def universe_config() -> UniverseConfig:
    return UniverseConfig(
        size=5,
        lookback_months=12,
        min_price=5.0,
        shortlist_size=12,
        first_formation=date(2005, 1, 1),
    )
