"""Company profiles from Yahoo: today's industry and country of each stock."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from statarb.data.prices import KNOWN_TICKER, SourceUnavailableError

log = logging.getLogger(__name__)

RETRY_SECONDS = (5.0, 30.0, 60.0, 120.0)


@dataclass(frozen=True)
class Profile:
    """What Yahoo says about a company. Empty strings mean unknown."""

    industry: str
    country: str

    @property
    def is_us_operating_company(self) -> bool:
        """False for foreign companies, REITs, shell companies and unknown ones."""
        return (
            self.country == "United States"
            and self.industry not in ("", "Shell Companies")
            and not self.industry.startswith("REIT")
        )


def fetch_profile(ticker: str) -> Profile:
    import yfinance as yf

    info = yf.Ticker(ticker).info or {}
    return Profile(str(info.get("industry") or ""), str(info.get("country") or ""))


def load_profiles(
    tickers: list[str],
    path: Path,
    fetch: Callable[[str], Profile] = fetch_profile,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Profile]:
    """Look up profiles, saving them so a second run resumes.

    Yahoo sometimes refuses a request and yfinance then returns an empty profile. That would
    silently drop a company, so an empty answer is only accepted when a second try is also empty
    and a well-known stock still gets a full answer.
    """
    known: dict[str, Profile] = {}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        known = {t: Profile(**p) for t, p in saved.items()}

    def save() -> None:
        content = {t: asdict(p) for t, p in sorted(known.items())}
        path.write_text(json.dumps(content, indent=1), encoding="utf-8")

    pending = [t for t in tickers if t not in known]
    for count, ticker in enumerate(pending, start=1):
        profile = fetch(ticker)
        for wait in RETRY_SECONDS:
            if profile.industry and profile.country:
                break
            sleep(wait)
            if fetch(KNOWN_TICKER).country:  # Yahoo is answering, so accept whatever comes next
                profile = fetch(ticker)
                break
        else:
            save()
            raise SourceUnavailableError("Yahoo stopped answering; wait, then run this again")
        known[ticker] = profile
        if count % 25 == 0 or count == len(pending):
            save()
            log.info("profile for %d of %d tickers", count, len(pending))
        sleep(0.2)
    return {t: known[t] for t in tickers}
