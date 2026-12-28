"""Command line entry point: `statarb data <step>`."""

from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.request
from pathlib import Path

import pandas as pd

from statarb.config import DataConfig, load_data_config
from statarb.data import candidates, coverage, factors, prices, quality, universe
from statarb.data.calendar import trading_sessions
from statarb.data.store import RawStore

log = logging.getLogger("statarb")

STEPS = ["candidates", "download", "factors", "check", "coverage", "universe"]


class Pipeline:
    """The data stage. Each step reads files written by earlier steps."""

    def __init__(self, config: DataConfig, data_dir: Path) -> None:
        self.config = config
        self.raw = data_dir / "raw" / config.snapshot
        self.out = data_dir / "processed" / config.snapshot
        self.raw.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)

    def _fetch(self, url: str, name: str) -> bytes:
        """Download a file once, and reuse the saved copy afterwards."""
        path = self.raw / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 statarb"})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
        return path.read_bytes()

    def _removals(self) -> pd.DataFrame:
        html = self._fetch(coverage.SP500_URL, "sp500.html").decode("utf-8")
        return coverage.parse_sp500_removals(html)

    def candidates(self) -> None:
        listed = candidates.parse_directories(
            self._fetch(candidates.NASDAQ_URL, "nasdaqlisted.txt").decode("utf-8"),
            self._fetch(candidates.OTHER_URL, "otherlisted.txt").decode("utf-8"),
        )
        removed = self._removals().drop_duplicates("ticker", keep="last")
        removed = removed[~removed["ticker"].isin(listed["ticker"])][["ticker", "name"]]
        removed["company"] = removed["name"].map(candidates.company_key)
        table = pd.concat([listed, removed], ignore_index=True)
        table.to_csv(self.out / "candidates.csv", index=False)
        log.info("%d listed stocks and %d former index members", len(listed), len(removed))

    def download(self) -> None:
        tickers = self._candidates()["ticker"]
        store = RawStore(self.raw)
        config = self.config
        prices.download(tickers, store, config.start, config.end, config.download)
        log.info("%d tickers stored, %d without data", len(store.entries), len(store.no_data))
        log.info("snapshot checksum %s", store.checksum())

    def factors(self) -> None:
        parts = [
            factors.parse_factor_file(self._fetch(factors.BASE_URL + file, file))
            for file in factors.FILES.values()
        ]
        table = pd.concat(parts, axis=1, join="inner")
        table = table.loc[str(self.config.start) : str(self.config.end)]
        table.to_parquet(self.out / "factors.parquet")
        log.info("factors: %d days, columns %s", len(table), ", ".join(table.columns))

    def check(self) -> None:
        store = RawStore(self.raw)
        sessions = trading_sessions(self.config.start, self.config.end)
        found = [
            quality.check_prices(t, store.load(t), sessions, self.config.quality)
            for t in store.entries
        ]
        issues = pd.concat(found, ignore_index=True)
        issues.to_csv(self.out / "quality_issues.csv", index=False)
        log.info("issues by check:\n%s", issues.groupby(["severity", "check"]).size().to_string())
        log.info("%d tickers excluded", len(quality.excluded_tickers(issues)))

    def coverage(self) -> None:
        classified = coverage.classify_removals(
            self._removals(),
            RawStore(self.raw).entries,
            pd.Timestamp(self.config.start),
            pd.Timestamp(self.config.end),
        )
        classified.to_csv(self.out / "coverage.csv", index=False)
        log.info("former S&P 500 members:\n%s", coverage.summarise(classified).to_string())

    def universe(self) -> None:
        store = RawStore(self.raw)
        issues = pd.read_csv(self.out / "quality_issues.csv")
        excluded = quality.excluded_tickers(issues)
        sessions = trading_sessions(self.config.start, self.config.end)
        frames = {t: store.load(t) for t in store.entries if t not in excluded}
        panel = universe.Panel.build(frames, sessions)
        dates = universe.formation_dates(sessions, self.config.universe)
        names = universe.shortlist(panel, dates, self.config.universe)
        listed = self._candidates()
        table = universe.build_universe(
            panel,
            dates,
            dict(zip(listed["ticker"], listed["company"], strict=True)),
            self._industries(names),
            self.config.universe,
        )
        table.to_parquet(self.out / "universe.parquet")
        log.info("universe: %d dates, %d different stocks", len(dates), table["ticker"].nunique())

    def _candidates(self) -> pd.DataFrame:
        # keep_default_na: "NA" and "NAN" are valid tickers.
        return pd.read_csv(self.out / "candidates.csv", dtype=str, keep_default_na=False)

    def _industries(self, tickers: list[str]) -> dict[str, str]:
        """Yahoo's current industry for each ticker, saved so a second run resumes."""
        import yfinance as yf

        path = self.raw / "industries.json"
        known: dict[str, str] = json.loads(path.read_text("utf-8")) if path.exists() else {}
        pending = [t for t in tickers if t not in known]
        for count, ticker in enumerate(pending, start=1):
            info = yf.Ticker(ticker).info
            known[ticker] = str(info.get("industry") or "")
            if count % 25 == 0 or count == len(pending):
                path.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
                log.info("industry for %d of %d tickers", count, len(pending))
            time.sleep(0.2)
        return known


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="statarb", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="download, check and prepare the data")
    data.add_argument("step", choices=[*STEPS, "all"])
    data.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    data.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    pipeline = Pipeline(load_data_config(args.config), args.data_dir)
    for step in STEPS if args.step == "all" else [args.step]:
        log.info("step: %s", step)
        getattr(pipeline, step)()
