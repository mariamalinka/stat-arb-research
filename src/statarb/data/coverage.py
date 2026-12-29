"""How many companies are missing?

Free data omits many companies that failed or were taken over, which makes backtests look better
than they were. This module counts the gap for one group with a public history: stocks removed
from the S&P 500. It gives a lower bound, because the public list of changes is itself incomplete.
"""

from __future__ import annotations

import io
from collections.abc import Mapping

import pandas as pd

from statarb.data.store import Entry

SP500_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

# These tickers had prices before the removal date, but the prices belong to a later user of the
# ticker. For example, GENZ is now a fund, not Genzyme. Found by comparing company names by hand
# in December 2026.
REUSED = {"CPWR", "EP", "GENZ", "KG", "SII", "SUN", "T"}

# Removal dates and last trading dates differ by a few days.
TOLERANCE = pd.Timedelta(days=30)


def parse_sp500_removals(html: str) -> pd.DataFrame:
    """Read the table of index changes. Returns columns date, ticker, name and reason."""
    for table in pd.read_html(io.StringIO(html)):
        labels = [
            " ".join(dict.fromkeys(map(str, c))) if isinstance(c, tuple) else str(c)
            for c in table.columns
        ]
        if "Removed Ticker" in labels:
            break
    else:
        raise ValueError("no table of index changes found; the page layout may have changed")
    table.columns = pd.Index(labels)
    date_column = next(c for c in labels if "Date" in c)
    result = pd.DataFrame(
        {
            "date": pd.to_datetime(table[date_column], errors="coerce"),
            "ticker": table["Removed Ticker"].str.strip().str.replace(".", "-", regex=False),
            "name": table["Removed Security"],
            "reason": table["Reason"],
        }
    )
    return result.dropna(subset=["date", "ticker"]).sort_values("date", ignore_index=True)


def classify_removals(
    removals: pd.DataFrame, entries: Mapping[str, Entry], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Label each removed stock as covered, partial, reused or missing.

    - covered: prices run from before the removal up to it
    - partial: prices stop well before the removal
    - reused: the prices belong to another company that took over the ticker
    - missing: the source has no prices
    """

    def status(row: pd.Series) -> str:
        entry = entries.get(row["ticker"])
        if entry is None:
            return "missing"
        if row["ticker"] in REUSED or pd.Timestamp(entry.first) > row["date"]:
            return "reused"
        if pd.Timestamp(entry.last) < row["date"] - TOLERANCE:
            return "partial"
        return "covered"

    in_sample = removals[removals["date"].between(start, end)].copy()
    in_sample["status"] = in_sample.apply(status, axis=1)
    return in_sample


def summarise(classified: pd.DataFrame) -> pd.DataFrame:
    """Counts by year and status, with the share not fully covered."""
    order = ["covered", "partial", "reused", "missing"]
    table = pd.crosstab(classified["date"].dt.year, classified["status"])
    table = table.reindex(columns=order, fill_value=0)
    table.loc["total"] = table.sum()
    table["not_covered"] = 1 - table["covered"] / table[order].sum(axis=1)
    return table.rename_axis("year")
