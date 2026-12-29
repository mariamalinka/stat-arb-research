"""The steps of the study: backtests, selection, the single holdout run and robustness tests."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statarb.backtest import SCENARIOS, Result, run_backtest
from statarb.config import DataConfig, StrategyConfig, load_strategy_config
from statarb.data.calendar import trading_sessions
from statarb.data.store import RawStore
from statarb.inference import (
    bootstrap_mean,
    bootstrap_sharpe,
    deflated_sharpe,
    expected_best_sharpe,
    factor_regression,
)
from statarb.metrics import monthly, newey_west_t, sharpe, summarise
from statarb.returns import load_returns, period_dates
from statarb.trials import log_trial

FREEZE_TAG = "holdout-freeze"
FORWARD_TAG = "forward-freeze"
FORWARD_DATA = "configs/data-2026.yaml"
STRATEGIES = Path("configs/strategies")
SECOND_STUDY = Path("configs/second-study")
MAX_CONFIGURATIONS = 15
PLACEBO_RUNS = 20
WORKERS = 4
TARGET_DEFLATED_SHARPE = 0.95


class Study:
    """Runs strategies on stored data and writes every outcome to the experiments folder."""

    def __init__(self, config: DataConfig, data_dir: Path, experiments: Path) -> None:
        self.config = config
        self.experiments = experiments
        self.processed = data_dir / "processed" / config.snapshot
        self.store = RawStore(data_dir / "raw" / config.snapshot)
        self.factors = pd.read_parquet(self.processed / "factors.parquet")
        self._inputs: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def run(
        self, settings: StrategyConfig, period: str, unlocked: bool = False, **options: Any
    ) -> Result:
        """Backtest one configuration. Data after the period is never loaded into the strategy."""
        start, end = period_dates(period, unlocked)
        if period not in self._inputs:
            universe = pd.read_parquet(self.processed / "universe.parquet")
            universe = universe[universe["formation_date"] <= end]
            sessions = trading_sessions(self.config.start, end.date())
            fixes = self.config.manual.returns
            returns = load_returns(self.store, universe["ticker"].unique(), sessions, fixes)
            self._inputs[period] = (returns, universe)
        returns, universe = self._inputs[period]
        return run_backtest(returns, universe, settings, start, end, **options)

    def backtest(
        self, settings: StrategyConfig, period: str, unlocked: bool = False
    ) -> dict[str, Any]:
        """Run one configuration, add it to the trial log and save its details."""
        result = self.run(settings, period, unlocked)
        metrics = summarise(result, self.factors["mkt_rf"])
        log_trial(
            self.experiments / "trials.jsonl", settings, period, self.store.checksum(), metrics
        )
        folder = self._folder(settings.name, period)
        folder.mkdir(parents=True, exist_ok=True)
        result.daily.to_parquet(folder / "daily.parquet")
        result.trades.to_parquet(folder / "trades.parquet")
        result.pairs.to_parquet(folder / "pairs.parquet")
        return metrics

    def select(self) -> dict[str, Any]:
        """Pick the configuration with the best net Sharpe ratio on the validation period."""
        names = self._first_study()
        return self._select(names, names, "selection.json")

    def select_second(self) -> dict[str, Any]:
        """The same rule for the second study. The deflation counts the trials of both studies."""
        names = ["m2_t20", *sorted(p.stem for p in SECOND_STUDY.glob("*.yaml"))]
        return self._select(names, sorted({*self._first_study(), *names}), "selection-2.json")

    def _first_study(self) -> list[str]:
        names = sorted(p.stem for p in STRATEGIES.glob("*.yaml"))
        if len(names) != MAX_CONFIGURATIONS:
            raise ValueError(f"expected {MAX_CONFIGURATIONS} configurations, found {len(names)}")
        return names

    def _select(self, eligible: list[str], trials: list[str], output: str) -> dict[str, Any]:
        returns = {n: self.load(n, "validation").returns(SCENARIOS["base"]) for n in trials}
        ratios = {name: sharpe(returns[name]) for name in eligible}
        best = max(ratios, key=lambda name: ratios[name])
        daily = np.array([r.mean() / r.std(ddof=1) for r in returns.values()])
        deflated = deflated_sharpe(returns[best], daily)
        outcome = {
            "selected": best,
            "net_sharpe": dict(sorted(ratios.items(), key=lambda item: -item[1])),
            "deflated_sharpe": deflated,
            "expected_best_by_luck": expected_best_sharpe(daily) * np.sqrt(252),
            "strong": deflated >= TARGET_DEFLATED_SHARPE,
        }
        self._write(output, outcome)
        return outcome

    def holdout(self) -> dict[str, Any]:
        """Test the hypotheses on 2020-2025. Works once, and only from the frozen commit."""
        if (self.experiments / "holdout.json").exists():
            raise PermissionError("the holdout has already been used")
        commit = _require_frozen_code()
        chosen = str(self._read("selection.json")["selected"])
        names = list(dict.fromkeys([chosen, "m2_t20", "m3_t20"]))
        metrics = {
            name: self.backtest(load_strategy_config(STRATEGIES / f"{name}.yaml"), "holdout", True)
            for name in names
        }
        base = {name: self.load(name, "holdout").returns(SCENARIOS["base"]) for name in names}
        double = monthly(self.load(chosen, "holdout").returns(SCENARIOS["double"])).mean()

        h1 = bootstrap_mean(monthly(base[chosen]))
        h2 = bootstrap_mean(monthly(base["m3_t20"] - base["m2_t20"]))
        h3 = factor_regression(base[chosen], self.factors)
        outcome = {
            "commit": commit,
            "selected": chosen,
            "h1": {
                **asdict(h1),
                "mean_at_double_costs": float(double),
                "supported": bool(h1.low > 0 and double > 0),
            },
            "h2": {**asdict(h2), "supported": bool(h2.low > 0)},
            "h3": {**h3, "supported": bool(h3["alpha"] > 0 and h3["alpha_t"] > 2)},
            "metrics": metrics,
        }
        self._write("holdout.json", outcome)
        return outcome

    def seen(self) -> dict[str, Any]:
        """The second study's strategies on 2020-2025, the period that inspired them. Not a test."""
        if not (self.experiments / "selection-2.json").exists():
            raise PermissionError("select first, so that these results cannot influence the choice")
        return {
            path.stem: self.backtest(load_strategy_config(path), "seen", True)["monthly_mean"]
            for path in sorted(SECOND_STUDY.glob("*.yaml"))
        }

    def forward(self) -> dict[str, Any]:
        """Test the second selection on 2026. Works once, and only with the tagged code."""
        if (self.experiments / "forward-2026.json").exists():
            raise PermissionError("the 2026 test has already been run")
        commit = _require_unchanged_since(FORWARD_TAG)
        chosen = str(self._read("selection-2.json")["selected"])
        folder = STRATEGIES if (STRATEGIES / f"{chosen}.yaml").exists() else SECOND_STUDY
        metrics = self.backtest(load_strategy_config(folder / f"{chosen}.yaml"), "forward", True)
        result = self.load(chosen, "forward")
        daily = bootstrap_mean(result.returns(SCENARIOS["base"]))
        double = float(result.returns(SCENARIOS["double"]).mean())
        outcome = {
            "commit": commit,
            "selected": chosen,
            "f1": {
                **asdict(daily),
                "mean_at_double_costs": double,
                "supported": bool(daily.low > 0 and double > 0),
            },
            "sharpe": asdict(bootstrap_sharpe(result.returns(SCENARIOS["base"]))),
            "metrics": metrics,
        }
        self._write("forward-2026.json", outcome)
        return outcome

    def robustness(self) -> dict[str, Any]:
        """Tests designed to break the result. They are reported and change no verdict."""
        if not (self.experiments / "holdout.json").exists():
            raise PermissionError("run the holdout first; these tests must not influence it")
        settings = load_strategy_config(
            STRATEGIES / f"{self._read('selection.json')['selected']}.yaml"
        )
        outcome: dict[str, Any] = {"selected": settings.name}
        for period in ("development", "validation", "holdout"):
            outcome[period] = self._break(settings, period)
        crisis = self.run(settings, "development").returns(SCENARIOS["base"]).loc["2007-08"]
        outcome["august_2007"] = {
            "month": float(crisis.sum()),
            "worst_day": float(crisis.min()),
            "worst_date": str(crisis.idxmin())[:10],
            "6_to_9_august": float(crisis.loc["2007-08-06":"2007-08-09"].sum()),
        }
        self._write("robustness.json", outcome)
        return outcome

    def _break(self, settings: StrategyConfig, period: str) -> dict[str, Any]:
        base = SCENARIOS["base"]
        result = self.run(settings, period, True)
        months = monthly(result.returns(base))
        late = self.run(replace(settings, delay=2), period, True)
        keys = [frozenset(p) for p in zip(result.trades["a"], result.trades["b"], strict=True)]
        profit = result.trades["gross"].groupby(pd.Series(keys, result.trades.index)).sum()
        best = profit.sort_values(ascending=False).index[:5]
        without = self.run(settings, period, True, ignored_pairs=frozenset(best))
        run = partial(self._placebo, settings, period)
        if WORKERS > 1:
            with ProcessPoolExecutor(WORKERS) as pool:
                placebo = np.array(list(pool.map(run, range(PLACEBO_RUNS))))
        else:
            placebo = np.array([run(seed) for seed in range(PLACEBO_RUNS)])
        net, gross = placebo.T
        years = months.groupby(pd.PeriodIndex(months.index).year)
        return {
            "monthly_mean": float(months.mean()),
            "monthly_t": newey_west_t(months, 6),
            "one_day_later": float(monthly(late.returns(base)).mean()),
            "without_best_five_pairs": float(monthly(without.returns(base)).mean()),
            "best_five_pairs": ["/".join(sorted(p)) for p in best],
            "without_best_month": float(months.drop(months.idxmax()).mean()),
            "best_month": str(months.idxmax()),
            "placebo_net": float(net.mean()),
            "placebo_net_range": [float(net.min()), float(net.max())],
            "placebo_gross": float(gross.mean()),
            "years": {str(year): float(value) for year, value in years.mean().items()},
        }

    def _placebo(self, settings: StrategyConfig, period: str, seed: int) -> tuple[float, float]:
        """Mean monthly return, net and gross, of pairs drawn at random from the candidates."""
        result = self.run(settings, period, True, placebo_seed=seed)
        net, gross = (monthly(result.returns(SCENARIOS[c])).mean() for c in ("base", "gross"))
        return float(net), float(gross)

    def load(self, name: str, period: str) -> Result:
        """Read a saved backtest."""
        folder = self._folder(name, period)
        return Result(
            *(pd.read_parquet(folder / f"{part}.parquet") for part in ("daily", "trades", "pairs"))
        )

    def _folder(self, name: str, period: str) -> Path:
        return self.processed / "backtests" / f"{name}-{period}"

    def _read(self, name: str) -> dict[str, Any]:
        content: dict[str, Any] = json.loads((self.experiments / name).read_text(encoding="utf-8"))
        return content

    def _write(self, name: str, content: dict[str, Any]) -> None:
        text = json.dumps(content, indent=1) + "\n"
        (self.experiments / name).write_text(text, encoding="utf-8", newline="\n")


def _require_unchanged_since(tag: str) -> str:
    """The tagged commit, if code and settings still match it.

    Only the hand-made data corrections for 2026 may differ, because they need the data first.
    """
    frozen = subprocess.run(
        ["git", "rev-parse", f"{tag}^{{commit}}"], capture_output=True, text=True, check=False
    )
    if frozen.returncode:
        raise PermissionError(f"the tag {tag} does not exist")
    paths = ["src", "configs", f":!{FORWARD_DATA}"]
    changed = subprocess.run(["git", "diff", "--quiet", tag, "--", *paths], check=False)
    if changed.returncode:
        raise PermissionError(f"the code has changed since {tag}")
    return frozen.stdout.strip()


def _require_frozen_code() -> str:
    """The commit of the freeze tag, if it is checked out without changes."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    head, frozen = git("rev-parse", "HEAD"), git("rev-parse", f"{FREEZE_TAG}^{{commit}}")
    if not head or head != frozen:
        raise PermissionError(f"check out the tag {FREEZE_TAG} first")
    if git("status", "--porcelain", "--", "src", "configs"):
        raise PermissionError("the frozen code has uncommitted changes")
    return head
