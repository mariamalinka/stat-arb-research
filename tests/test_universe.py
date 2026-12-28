from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from statarb.config import UniverseConfig
from statarb.data.synthetic import apply_split, random_walk_prices
from statarb.data.universe import Panel, build_universe, formation_dates, rank_by_liquidity

NAMES = [f"S{i:02d}" for i in range(12)]
COMPANY = {n: n for n in NAMES}
INDUSTRY = dict.fromkeys(NAMES, "Software")

Frames = dict[str, pd.DataFrame]


@pytest.fixture(scope="module")
def frames(sessions: pd.DatetimeIndex) -> Frames:
    return random_walk_prices(NAMES, sessions, seed=11)


def select(
    frames: Frames,
    sessions: pd.DatetimeIndex,
    config: UniverseConfig,
    company: dict[str, str] = COMPANY,
    industry: dict[str, str] = INDUSTRY,
) -> pd.DataFrame:
    dates = formation_dates(sessions, config)
    return build_universe(Panel.build(frames, sessions), dates, company, industry, config)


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
@given(cut=st.integers(min_value=255, max_value=500), seed=st.integers(0, 2**32 - 1))
def test_no_leakage_from_future_prices(
    frames: Frames, sessions: pd.DatetimeIndex, cut: int, seed: int
) -> None:
    """Scrambling every price from day `cut` onwards must not change earlier decisions."""
    config = UniverseConfig(5, 12, 5.0, 12, pd.Timestamp("2005-01-01").date())
    rng = np.random.default_rng(seed)
    changed = {}
    for ticker, frame in frames.items():
        copy = frame.copy()
        columns = ["close", "adj_close", "volume"]
        noise = rng.lognormal(0, 2, (len(sessions) - cut, 3))
        copy.loc[sessions[cut:], columns] *= noise
        changed[ticker] = copy
    before = select(frames, sessions, config).query("formation_date <= @sessions[@cut]")
    after = select(changed, sessions, config).query("formation_date <= @sessions[@cut]")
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


def test_one_share_class_and_no_reits(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    order = select(frames, sessions, universe_config)["ticker"].tolist()[:3]
    company = {**COMPANY, order[1]: order[0]}
    industry = {**INDUSTRY, order[2]: "REIT - Office"}
    table = select(frames, sessions, universe_config, company, industry)
    assert order[2] not in set(table["ticker"])
    assert not table.duplicated(["formation_date", "company"]).any()


def test_too_few_stocks_is_an_error(
    frames: Frames, sessions: pd.DatetimeIndex, universe_config: UniverseConfig
) -> None:
    with pytest.raises(ValueError, match="raise shortlist_size"):
        select(frames, sessions, universe_config, industry=dict.fromkeys(NAMES[:3], "Software"))
