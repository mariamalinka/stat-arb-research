"""Collects the numbers for the report, draws its figures and typesets the PDF."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typst

from statarb import exploratory, figures
from statarb.backtest import SCENARIOS, Costs
from statarb.data.calendar import trading_sessions
from statarb.inference import bootstrap_sharpe
from statarb.metrics import break_even_cost, sharpe
from statarb.models import rolling_ols
from statarb.returns import load_returns, period_dates
from statarb.study import Study

log = logging.getLogger(__name__)

PERIODS = {
    "development": "Development, 2005–2012",
    "validation": "Validation, 2013–2019",
    "holdout": "Holdout, 2020–2025",
}
SPEEDS = [0.0, 2.0, 4.2, 8.4, 20.0]


class Report:
    def __init__(self, study: Study, folder: Path) -> None:
        self.study = study
        self.folder = folder
        self.selected = str(self._result("selection")["selected"])
        universe = pd.read_parquet(study.processed / "universe.parquet")
        self.universe = universe
        end = period_dates("holdout", True)[1]
        sessions = trading_sessions(study.config.start, end.date())
        self.returns = load_returns(
            study.store, universe["ticker"].unique(), sessions, study.config.manual.returns
        )

    def build(self) -> None:
        """Everything the text needs, then the text itself."""
        (self.folder / "figures").mkdir(parents=True, exist_ok=True)
        persistence = pd.DataFrame(
            {
                period: exploratory.persistence(self.returns, self.universe, self._pairs(period))
                for period in PERIODS
            }
        ).T
        numbers = {
            "periods": {period: self._period(period) for period in PERIODS},
            "trials": self._trials(),
            "persistence": persistence.to_dict("index"),
            "speed_bias": exploratory.speed_bias(SPEEDS).to_dict("records"),
            "examples": self._draw(persistence),
            "outcomes": {period: self._outcomes(period) for period in PERIODS},
            "holdout_sharpe": asdict(
                bootstrap_sharpe(
                    self.study.load(self.selected, "holdout").returns(SCENARIOS["base"])
                )
            ),
        }
        text = json.dumps(numbers, indent=1, default=str) + "\n"
        (self.folder / "numbers.json").write_text(text, encoding="utf-8", newline="\n")
        typst.compile(
            self.folder / "report.typ", output=self.folder / "report.pdf", root=self.folder.parent
        )
        log.info("wrote %s", self.folder / "report.pdf")

    def _result(self, name: str) -> dict[str, Any]:
        content: dict[str, Any] = json.loads(
            (self.study.experiments / f"{name}.json").read_text(encoding="utf-8")
        )
        return content

    def _pairs(self, period: str) -> pd.DataFrame:
        """The selected pairs of the portfolios formed within a period."""
        pairs = self.study.load(self.selected, period).pairs
        return pairs[pairs["formation_date"] >= period_dates(period, True)[0]]

    def _period(self, period: str) -> dict[str, float]:
        """Facts about pair selection that the backtest metrics do not contain."""
        pairs = self._pairs(period)
        months = pairs.drop_duplicates("formation_date")
        industries = self.universe.set_index(["formation_date", "ticker"])["industry"]
        keys = pd.MultiIndex.from_frame(pairs[["formation_date", "a"]])
        industry = industries.loc[keys].to_numpy()
        share = pd.crosstab(pairs["formation_date"], industry, normalize="index").max(axis=1)
        return {
            "tested": float(months["tested"].mean()),
            "survivors": float(months["survivors"].mean()),
            "months_without_survivors": float((months["survivors"] == 0).mean()),
            "largest_industry": float(share.mean()),
            "median_speed": float(pairs["speed"].median()),
        }

    def _outcomes(self, period: str) -> dict[str, float]:
        """How trades end, and how much the worst ten cost."""
        trades = self.study.load(self.selected, period).trades
        converged = trades["converged"].astype(bool)
        worst = trades.nsmallest(10, "gross")
        return {
            "converged": float(converged.mean()),
            "gain_converged": float(trades.loc[converged, "gross"].mean()),
            "gain_other": float(trades.loc[~converged, "gross"].mean()),
            "winners": float((trades["gross"] > 0).mean()),
            "worst_ten": float(worst["gross"].sum()),
            "worst_ten_converged": float(worst["converged"].mean()),
            "total": float(trades["gross"].sum()),
        }

    def _trials(self) -> dict[str, dict[str, Any]]:
        """The logged metrics of every configuration, by name and period."""
        trials: dict[str, dict[str, Any]] = {}
        for line in (self.study.experiments / "trials.jsonl").read_text("utf-8").splitlines():
            record = json.loads(line)
            trials.setdefault(record["config"]["name"], {})[record["period"]] = record["metrics"]
        return trials

    def _draw(self, persistence: pd.DataFrame) -> dict[str, dict[str, Any]]:
        target = self.folder / "figures"
        runs = [self.study.load(self.selected, period) for period in PERIODS]
        before, after = (
            pd.concat([run.returns(SCENARIOS[name]) for run in runs]) for name in ("gross", "base")
        )
        figures.save(figures.cumulative(before, after), target / "cumulative.svg")

        trials = self._trials()
        rows = [
            {
                "period": PERIODS[period],
                "model": f"M{i}",
                "gross": trials[f"m{i}_t20"][period]["monthly_mean"]["gross"] * 1e4,
                "net": trials[f"m{i}_t20"][period]["monthly_mean"]["base"] * 1e4,
            }
            for period in ("development", "validation")
            for i in range(5)
        ]
        figures.save(figures.models(pd.DataFrame(rows)), target / "models.svg")

        selection = self._result("selection")
        drawn = figures.trials(
            selection["net_sharpe"], selection["expected_best_by_luck"], self.selected
        )
        figures.save(drawn, target / "trials.svg")

        costs = np.linspace(0, 0.0015, 61)
        borrow = SCENARIOS["base"].borrow
        holdout = {
            "Rolling OLS (M2, selected)": self.study.load("m2_t20", "holdout"),
            "Kalman filter (M3)": self.study.load("m3_t20", "holdout"),
        }
        curves = {
            label: np.array([sharpe(run.returns(Costs(c, borrow))) for c in costs])
            for label, run in holdout.items()
        }
        even = {label: break_even_cost(run, borrow) for label, run in holdout.items()}
        figures.save(figures.cost_curve(costs, curves, even), target / "costs.svg")
        named = persistence.rename(index=PERIODS)
        figures.save(figures.persistence(named), target / "persistence.svg")
        return self._trades(target / "trades.svg")

    def _trades(self, path: Path) -> dict[str, dict[str, Any]]:
        """The trades with the largest gain and the largest loss on the holdout."""
        table = self.study.load("m2_t20", "holdout").trades
        chosen = {
            "gain": table.iloc[int(table["gross"].argmax())],
            "loss": table.iloc[int(table["gross"].argmin())],
        }
        examples = []
        for trade in chosen.values():
            formed = trade["formation_date"]
            window = self.returns.loc[
                formed - pd.DateOffset(months=12) : formed + pd.DateOffset(months=6)
            ].iloc[:-1]
            days = window.index[window.index >= formed]
            returns = window[[trade["a"], trade["b"]]].fillna(0.0).to_numpy()
            logs = np.log1p(returns).cumsum(axis=0)
            zscore = pd.Series(rolling_ols(logs[:, 0], logs[:, 1], len(days)).zscore, days)
            around = zscore.loc[
                trade["entry"] - pd.Timedelta(days=45) : trade["exit"] + pd.Timedelta(days=20)
            ]
            title = f"{trade['a']} and {trade['b']}: {trade['gross'] * 100:+.0f}%"
            examples.append((title.replace("-", "−"), around, trade["entry"], trade["exit"]))
        figures.save(figures.trades(examples, 2.0), path)
        return {name: {str(k): v for k, v in trade.items()} for name, trade in chosen.items()}
