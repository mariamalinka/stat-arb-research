"""Command line entry point: `statarb data <step>` and `statarb backtest <config>`."""

from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from pathlib import Path

import pandas as pd

from statarb.backtest import run_backtest
from statarb.config import DataConfig, load_data_config, load_strategy_config
from statarb.data import candidates, coverage, factors, prices, profiles, quality, universe
from statarb.data.calendar import trading_sessions
from statarb.data.store import RawStore
from statarb.metrics import summarise
from statarb.returns import PERIODS, load_returns, period_dates
from statarb.trials import log_trial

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
        html = self._fetch(coverage.SP500_URL, "sp500_changes.html").decode("utf-8")
        return coverage.parse_sp500_removals(html)

    def candidates(self) -> None:
        listed = candidates.parse_directories(
            self._fetch(candidates.NASDAQ_URL, "nasdaqlisted.txt").decode("utf-8"),
            self._fetch(candidates.OTHER_URL, "otherlisted.txt").decode("utf-8"),
        )
        removed = self._removals().drop_duplicates("ticker", keep="last")
        removed = removed[~removed["ticker"].isin(listed["ticker"])][["ticker", "name"]]
        removed["company"] = removed["name"].map(candidates.company_key)
        # Former members are downloaded only to count the gap. Where Yahoo still answers for a
        # ticker that is no longer listed, the prices belong to another security.
        listed["listed"], removed["listed"] = "yes", "no"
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
        issues = pd.read_csv(self.out / "quality_issues.csv", keep_default_na=False)
        excluded = quality.excluded_tickers(issues) | set(self.config.manual.exclude)
        listed = self._candidates().query("listed == 'yes'")
        sessions = trading_sessions(self.config.start, self.config.end)
        names = [t for t in listed["ticker"] if t in store.entries and t not in excluded]
        frames = {t: store.load(t) for t in names}
        panel = universe.Panel.build(frames, sessions)
        dates = universe.formation_dates(sessions, self.config.universe)
        shortlist = universe.shortlist(panel, dates, self.config.universe)
        company_profiles = profiles.load_profiles(shortlist, self.raw / "profiles.json")
        company_profiles |= {
            t: profiles.Profile(**p) for t, p in self.config.manual.profiles.items()
        }
        table = universe.build_universe(
            panel,
            dates,
            dict(zip(listed["ticker"], listed["company"], strict=True)),
            company_profiles,
            self.config.universe,
        )
        shared = universe.shared_histories(panel, table)
        if shared:
            raise ValueError(f"tickers with the same price history, exclude one of each: {shared}")
        table.to_parquet(self.out / "universe.parquet")
        review = quality.items_to_review(issues, table)
        review.to_csv(self.out / "items_to_review.csv", index=False)
        log.info("%d suspicious days to review by hand", len(review))
        log.info("universe: %d dates, %d different stocks", len(dates), table["ticker"].nunique())

    def _candidates(self) -> pd.DataFrame:
        # keep_default_na: "NA" and "NAN" are valid tickers.
        return pd.read_csv(self.out / "candidates.csv", dtype=str, keep_default_na=False)


def backtest(
    config: DataConfig, data_dir: Path, strategy: Path, period: str, log_path: Path
) -> None:
    """Run one configuration on one period and add it to the trial log."""
    start, end = period_dates(period)
    pipeline = Pipeline(config, data_dir)
    members = pd.read_parquet(pipeline.out / "universe.parquet")
    members = members[members["formation_date"] <= end]
    store = RawStore(pipeline.raw)
    sessions = trading_sessions(config.start, end.date())
    returns = load_returns(store, members["ticker"].unique(), sessions, config.manual.returns)

    settings = load_strategy_config(strategy)
    result = run_backtest(returns, members, settings, start, end)
    market = pd.read_parquet(pipeline.out / "factors.parquet")["mkt_rf"]
    metrics = summarise(result, market)
    log_trial(log_path, settings, period, store.checksum(), metrics)

    folder = pipeline.out / "backtests" / f"{settings.name}-{period}"
    folder.mkdir(parents=True, exist_ok=True)
    result.daily.to_parquet(folder / "daily.parquet")
    result.trades.to_parquet(folder / "trades.parquet")
    result.pairs.to_parquet(folder / "pairs.parquet")
    log.info("%s on %s:\n%s", settings.name, period, json.dumps(metrics, indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="statarb", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data", help="download, check and prepare the data")
    data.add_argument("step", choices=[*STEPS, "all"])
    test = commands.add_parser("backtest", help="run one strategy configuration")
    test.add_argument("strategy", type=Path, help="a file in configs/strategies")
    test.add_argument("--period", choices=[*PERIODS, "holdout"], default="development")
    test.add_argument("--log", type=Path, default=Path("experiments/trials.jsonl"))
    for command in (data, test):
        command.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
        command.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = load_data_config(args.config)
    if args.command == "backtest":
        backtest(config, args.data_dir, args.strategy, args.period, args.log)
        return
    pipeline = Pipeline(config, args.data_dir)
    for step in STEPS if args.step == "all" else [args.step]:
        log.info("step: %s", step)
        getattr(pipeline, step)()
