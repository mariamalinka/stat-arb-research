"""The point-in-time universe: the most liquid stocks at each formation date.

A decision for date t uses only sessions strictly before t.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from statarb.config import UniverseConfig
from statarb.data.calendar import month_starts
from statarb.data.prices import dollar_volume, nominal_close
from statarb.data.profiles import Profile


@dataclass(frozen=True)
class Panel:
    """Wide tables with one row per session and one column per ticker."""

    nominal_close: pd.DataFrame
    dollar_volume: pd.DataFrame

    @classmethod
    def build(cls, frames: Mapping[str, pd.DataFrame], sessions: pd.DatetimeIndex) -> Panel:
        def table(values: dict[str, pd.Series]) -> pd.DataFrame:
            return pd.DataFrame(values, index=sessions).sort_index(axis=1)

        return cls(
            nominal_close=table({t: nominal_close(f) for t, f in frames.items()}),
            dollar_volume=table({t: dollar_volume(f) for t, f in frames.items()}),
        )


def formation_dates(sessions: pd.DatetimeIndex, config: UniverseConfig) -> pd.DatetimeIndex:
    """The first session of each month from the configured start."""
    starts = month_starts(sessions)
    return starts[starts >= pd.Timestamp(config.first_formation)]


def rank_by_liquidity(panel: Panel, date: pd.Timestamp, config: UniverseConfig) -> pd.DataFrame:
    """Every eligible stock on one date, most liquid first."""
    sessions = panel.nominal_close.index
    window = (sessions >= date - pd.DateOffset(months=config.lookback_months)) & (sessions < date)
    if not window.any():
        raise ValueError(f"no sessions before {date.date()}")
    prices = panel.nominal_close.loc[window]
    volume = panel.dollar_volume.loc[window]

    complete = prices.notna().all() & volume.notna().all()
    eligible = complete & (prices.iloc[-1] > config.min_price)
    ranked = pd.DataFrame(
        {
            "median_dollar_volume": volume.loc[:, eligible].median(),
            "price": prices.iloc[-1][eligible],
        }
    ).rename_axis("ticker")
    ranked = ranked.reset_index().sort_values(
        ["median_dollar_volume", "ticker"], ascending=[False, True], ignore_index=True
    )
    ranked.insert(0, "formation_date", date)
    return ranked


def shortlist(panel: Panel, dates: pd.DatetimeIndex, config: UniverseConfig) -> list[str]:
    """Every ticker that could enter the universe, so its profile must be known."""
    names: set[str] = set()
    for date in dates:
        names |= set(rank_by_liquidity(panel, date, config)["ticker"].head(config.shortlist_size))
    return sorted(names)


def build_universe(
    panel: Panel,
    dates: pd.DatetimeIndex,
    company: Mapping[str, str],
    profiles: Mapping[str, Profile],
    config: UniverseConfig,
) -> pd.DataFrame:
    """The selected stocks for every formation date, in long format.

    Only the most liquid share class of a company is kept. Otherwise pairs such as GOOG and GOOGL
    would look like perfect mean reversion between two companies.
    """
    selected = []
    for date in dates:
        ranked = rank_by_liquidity(panel, date, config).head(config.shortlist_size)
        ranked["company"] = ranked["ticker"].map(company)
        ranked["industry"] = ranked["ticker"].map(lambda t: profiles[t].industry)
        kept = ranked[ranked["ticker"].map(lambda t: profiles[t].is_us_operating_company)]
        kept = kept.drop_duplicates("company").head(config.size).reset_index(drop=True)
        if len(kept) < config.size:
            raise ValueError(
                f"only {len(kept)} of {config.size} stocks on {date.date()}; "
                "raise shortlist_size or check the data"
            )
        kept["rank"] = kept.index + 1
        selected.append(kept)
    return pd.concat(selected, ignore_index=True)


def shared_histories(panel: Panel, universe: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of selected tickers that are really one price history.

    After a corporate split-up, Yahoo can show the old company's prices under two tickers. Such a
    pair would look like perfect mean reversion.
    """
    changes = panel.nominal_close.pct_change(fill_method=None)
    found: set[tuple[str, str]] = set()
    for date, group in universe.groupby("formation_date"):
        names = sorted(group["ticker"])
        window = changes.loc[changes.index < date, names].tail(240)
        correlation = np.triu(np.corrcoef(window.fillna(0.0).to_numpy().T), 1)
        rows, columns = np.nonzero(correlation > 0.999)
        found |= {(names[i], names[j]) for i, j in zip(rows, columns, strict=True)}
    return sorted(found)
