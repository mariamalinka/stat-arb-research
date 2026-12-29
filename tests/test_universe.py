from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from statarb.config import UniverseConfig
from statarb.data.profiles import Profile
from statarb.data.synthetic import apply_split, random_walk_prices
from statarb.data.universe import (
    Panel,
    build_universe,
    formation_dates,
    rank_by_liquidity,
    shared_histories,
)

NAMES = [f"S{i:02d}" for i in range(12)]
COMPANY = {n: n for n in NAMES}
SOFTWARE = Profile("Software", "United States")
PROFILES = dict.fromkeys(NAMES, SOFTWARE)

Frames = dict[str, pd.DataFrame]


@pytest.fixture(scope="module")
def frames(sessions: pd.DatetimeIndex) -> Frames:
    return random_walk_prices(NAMES, sessions, seed=11)


def select(
    frames: Frames,
    sessions: pd.DatetimeIndex,
    config: UniverseConfig,
    company: dict[str, str] = COMPANY,
    profiles: dict[str, Profile] = PROFILES,
) -> pd.DataFrame:
    dates = formation_dates(sessions, config)
    return build_universe(Panel.build(frames, sessions), dates, company, profiles, config)


def test_size_and_order(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    table = select(frames, sessions, universe_config)
    assert table["formation_date"].nunique() == 12
    assert (table.groupby("formation_date").size() == 5).all()
    first = table[table["formation_date"] == sessions[sessions >= "2005-01-01"][0]]
    window = sessions[sessions < "2005-01-01"]
    volume = pd.Series(
        {t: (f["close"] * f["volume"]).loc[window].median() for t, f in frames.items()}
    )
    assert first["ticker"].tolist() == volume.nlargest(5).index.tolist()


@settings(max_examples=20, deadline=None)
@given(month=st.integers(0, 11), seed=st.integers(0, 2**32 - 1))
def test_no_leakage_from_future_prices(
    frames: Frames, sessions: pd.DatetimeIndex, month: int, seed: int
) -> None:
    """Scrambling all prices from a formation date onwards must not change its universe."""
    config = UniverseConfig(5, 12, 5.0, 12, pd.Timestamp("2005-01-01").date())
    dates = formation_dates(sessions, config)[: month + 1]
    cut = int(sessions.get_loc(dates[-1]))
    rng = np.random.default_rng(seed)
    changed = {}
    for ticker, frame in frames.items():
        copy = frame.copy()
        columns = ["close", "adj_close", "volume"]
        noise = rng.lognormal(0, 2, (len(sessions) - cut, 3))
        copy.loc[sessions[cut:], columns] *= noise
        changed[ticker] = copy
    before, after = (
        build_universe(Panel.build(f, sessions), dates, COMPANY, PROFILES, config)
        for f in (frames, changed)
    )
    assert not before.empty
    pd.testing.assert_frame_equal(before, after)


def test_future_split_does_not_trigger_the_price_filter(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    """A later 20-for-1 split puts Yahoo's old prices below $5, but the stock was never cheap."""
    config = replace(universe_config, size=5)
    leader = select(frames, sessions, config)["ticker"].iloc[0]
    split = {**frames, leader: apply_split(frames[leader], sessions[-5], 20.0)}
    pd.testing.assert_frame_equal(select(split, sessions, config), select(frames, sessions, config))


def test_incomplete_and_cheap_stocks_are_not_eligible(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    date = formation_dates(sessions, universe_config)[0]
    gap = frames["S00"].drop(sessions[100])
    cheap = frames["S01"].copy()
    cheap["close"] = 4.99
    panel = Panel.build({**frames, "S00": gap, "S01": cheap}, sessions)
    ranked = set(rank_by_liquidity(panel, date, universe_config)["ticker"])
    assert ranked == set(NAMES) - {"S00", "S01"}


def test_one_share_class_and_us_operating_companies_only(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    order = select(frames, sessions, universe_config)["ticker"].tolist()[:4]
    company = {**COMPANY, order[1]: order[0]}
    profiles = {
        **PROFILES,
        order[2]: Profile("REIT - Office", "United States"),
        order[3]: Profile("Software", "Canada"),
    }
    table = select(frames, sessions, universe_config, company, profiles)
    assert not set(order[2:]) & set(table["ticker"])
    assert not table.duplicated(["formation_date", "company"]).any()


def test_shared_price_history_is_found(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    leader = select(frames, sessions, universe_config)["ticker"].iloc[0]
    copied = {**frames, "COPY": frames[leader]}
    company = {**COMPANY, "COPY": "COPY"}
    profiles = {**PROFILES, "COPY": SOFTWARE}
    table = select(copied, sessions, universe_config, company, profiles)
    panel = Panel.build(copied, sessions)
    assert shared_histories(panel, table) == [("COPY", leader)]
    assert shared_histories(panel, select(frames, sessions, universe_config)) == []


def test_too_few_stocks_is_an_error(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    profiles = {n: SOFTWARE if n in NAMES[:3] else Profile("", "") for n in NAMES}
    with pytest.raises(ValueError, match="raise shortlist_size"):
        select(frames, sessions, universe_config, profiles=profiles)
