from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from statarb.config import load_data_config
from statarb.data.calendar import month_starts, trading_sessions

CONFIG = Path(__file__).parents[1] / "configs" / "data.yaml"


def test_shipped_config_matches_the_preregistered_design() -> None:
    config = load_data_config(CONFIG)
    assert (config.start, config.end) == (date(2004, 1, 1), date(2025, 12, 31))
    assert (config.universe.size, config.universe.min_price) == (300, 5.0)
    assert config.universe.lookback_months == 12


def test_misspelled_key_is_rejected(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8").replace("min_price", "min_prise")
    (tmp_path / "bad.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(TypeError):
        load_data_config(tmp_path / "bad.yaml")


def test_calendar_knows_unscheduled_closures() -> None:
    sessions = trading_sessions(date(2004, 1, 1), date(2025, 12, 31))
    closed = ["2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"]
    assert not sessions.isin(pd.to_datetime(closed)).any()
    assert sessions[0] == pd.Timestamp("2004-01-02")
    assert (sessions.year == 2023).sum() == 250


def test_month_starts_skip_holidays(sessions: pd.DatetimeIndex) -> None:
    starts = month_starts(sessions)
    assert len(starts) == 24
    assert pd.Timestamp("2005-01-03") in starts
