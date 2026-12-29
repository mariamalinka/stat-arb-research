"""The list of stocks to download: US common stocks listed on NYSE, NASDAQ and NYSE American.

Exchange directories only contain securities listed today. `coverage.py` measures what that
leaves out.
"""

from __future__ import annotations

import io
import re

import pandas as pd

NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

# Exchange codes in otherlisted.txt: N is NYSE, A is NYSE American.
# NYSE Arca (P) and Cboe BZX (Z) list almost only funds.
EXCHANGES = {"N", "A"}

_NOT_COMMON = re.compile(
    r"""\b(?:
        warrants? | rights? | units? | preferred | preference | depositary | depository
        | adr | ads | notes? | debentures? | bonds? | etn | etf | fund | trust\ units?
        | ordinary\ shares? | registry\ shares | beneficial\ interest
        | limited\ partner\w* | partnership
        | acquisition\ (?:corp|corporation|company|co|inc|ltd|limited)\.?
        | contingent\ value | subordinated | perpetual | convertible
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)
# Names marked "when-issued" are kept: the directory leaves that label on real listings, such as
# Constellation Energy, long after regular trading has started.
_SHARE_CLASS = re.compile(
    r"""\s*(-\s+.*$ | \(.*$
        | \b(class|series)\s+[a-z]\b.*$
        | \b(new\s+)?
          (common|capital|voting|non-voting|subordinate)\s+(stock|shares?|voting)\b.*$)""",
    re.IGNORECASE | re.VERBOSE,
)


def company_key(name: str) -> str:
    """A company name without its share class, so GOOG and GOOGL get the same key."""
    key = _SHARE_CLASS.sub("", name)
    return re.sub(r"[^a-z0-9]+", " ", key.lower()).strip()


def _read(text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text), sep="|", dtype=str, keep_default_na=False)
    return frame[~frame.iloc[:, 0].str.startswith("File Creation Time")]


def parse_directories(nasdaq_text: str, other_text: str) -> pd.DataFrame:
    """Combine both directories and keep only common stocks.

    Returns one row per security with columns ticker, name and company.
    """
    nasdaq = _read(nasdaq_text).rename(columns={"Symbol": "ticker", "Security Name": "name"})
    other = _read(other_text).rename(columns={"ACT Symbol": "ticker", "Security Name": "name"})
    other = other[other["Exchange"].isin(EXCHANGES)]
    columns = ["ticker", "name", "ETF", "Test Issue"]
    both = pd.concat([nasdaq[columns], other[columns]], ignore_index=True)

    is_common = (
        (both["ETF"] != "Y")
        & (both["Test Issue"] != "Y")
        & ~both["name"].str.contains(_NOT_COMMON)
        & both["ticker"].str.fullmatch(r"[A-Z]+(\.[A-Z])?")
    )
    result = both.loc[is_common, ["ticker", "name"]].copy()
    result["ticker"] = result["ticker"].str.replace(".", "-", regex=False)  # Yahoo's spelling
    result["company"] = result["name"].map(company_key)
    return result.drop_duplicates("ticker").sort_values("ticker").reset_index(drop=True)
