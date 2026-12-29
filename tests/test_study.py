"""The study end to end on random prices, including the locks around the holdout."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statarb import study as module
from statarb.config import load_data_config, load_strategy_config
from statarb.data.calendar import month_starts, trading_sessions
from statarb.data.store import RawStore
from statarb.data.synthetic import random_walk_prices
from statarb.study import Study

CONFIGS = Path(__file__).parents[1] / "configs"
DATES = {
    "development": ("2005-01-01", "2007-12-31"),
    "validation": ("2008-01-01", "2008-06-30"),
    "holdout": ("2008-07-01", "2009-06-30"),
}


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Study:
    config = load_data_config(CONFIGS / "data.yaml")
    config.manual.returns.clear()
    names = [f"S{i:02d}" for i in range(12)]
    sessions = trading_sessions(pd.Timestamp("2006-06-01"), pd.Timestamp("2009-06-30"))
    store = RawStore(tmp_path / "raw" / config.snapshot)
    for ticker, frame in random_walk_prices(names, sessions, seed=1).items():
        store.add(ticker, frame)
    store.save()
    processed = tmp_path / "processed" / config.snapshot
    processed.mkdir(parents=True)
    dates = [d for d in month_starts(sessions) if d >= pd.Timestamp("2007-06-01")]
    pd.DataFrame(
        [(d, t, "XY"[i % 2]) for d in dates for i, t in enumerate(names)],
        columns=["formation_date", "ticker", "industry"],
    ).to_parquet(processed / "universe.parquet")
    rng = np.random.default_rng(1)
    factors = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    pd.DataFrame(rng.normal(0, 0.01, (len(sessions), 6)), sessions, factors).to_parquet(
        processed / "factors.parquet"
    )

    def dates_for(name: str, unlocked: bool = False) -> tuple[pd.Timestamp, pd.Timestamp]:
        if name in ("holdout", "seen", "forward"):
            if not unlocked:
                raise PermissionError
            name = "holdout"
        return pd.Timestamp(DATES[name][0]), pd.Timestamp(DATES[name][1])

    monkeypatch.setattr(module, "period_dates", dates_for)
    monkeypatch.setattr(module, "SECOND_STUDY", CONFIGS / "second-study")
    monkeypatch.setattr(module, "STRATEGIES", CONFIGS / "strategies")
    monkeypatch.setattr(module, "PLACEBO_RUNS", 2)
    monkeypatch.setattr(module, "WORKERS", 1)
    (tmp_path / "experiments").mkdir()
    return Study(config, tmp_path, tmp_path / "experiments")


def test_study_runs_once_through(study: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    for path in sorted((CONFIGS / "strategies").glob("*.yaml")):
        study.backtest(load_strategy_config(path), "validation")
    selection = study.select()
    assert selection["selected"] == max(
        selection["net_sharpe"], key=lambda n: selection["net_sharpe"][n]
    )
    with pytest.raises(PermissionError, match="run the holdout first"):
        study.robustness()
    with pytest.raises(PermissionError):
        study.backtest(load_strategy_config(CONFIGS / "strategies" / "m0_t20.yaml"), "holdout")

    monkeypatch.setattr(module, "_require_frozen_code", lambda: "commit")
    outcome = study.holdout()
    assert {"h1", "h2", "h3"} <= set(outcome)
    assert "m2_t20" in outcome["metrics"]
    with pytest.raises(PermissionError, match="already been used"):
        study.holdout()
    assert len((study.experiments / "trials.jsonl").read_text().splitlines()) >= 17

    tests = study.robustness()
    assert tests["holdout"]["monthly_mean"] == pytest.approx(outcome["h1"]["mean"])


def test_second_study_runs_once_through(study: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PermissionError, match="select first"):
        study.seen()
    for path in sorted((CONFIGS / "strategies").glob("*.yaml")):
        study.backtest(load_strategy_config(path), "validation")
    for path in sorted((CONFIGS / "second-study").glob("*.yaml")):
        study.backtest(load_strategy_config(path), "validation")
    chosen = study.select_second()["selected"]
    assert chosen in {"m2_t20", "r1", "r2", "r3"}
    assert set(study.seen()) == {"r1", "r2", "r3"}

    monkeypatch.setattr(module, "_require_unchanged_since", lambda tag: "commit")
    outcome = study.forward()
    assert outcome["selected"] == chosen
    assert outcome["f1"]["low"] <= outcome["f1"]["mean"] <= outcome["f1"]["high"]
    with pytest.raises(PermissionError, match="already been run"):
        study.forward()


def test_forward_test_notices_changed_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *identity, *args], check=True, capture_output=True)

    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    code, data = tmp_path / "src" / "a.py", tmp_path / "configs" / "data-2026.yaml"
    code.write_text("a = 1\n")
    data.write_text("a: 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "first")
    with pytest.raises(PermissionError, match="does not exist"):
        module._require_unchanged_since("freeze")
    git("tag", "freeze")
    data.write_text("a: 2\n")  # a documented data correction is allowed
    assert len(module._require_unchanged_since("freeze")) == 40
    code.write_text("a = 2\n")
    with pytest.raises(PermissionError, match="has changed"):
        module._require_unchanged_since("freeze")


def test_holdout_needs_the_freeze_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # not a git repository
    with pytest.raises(PermissionError, match="holdout-freeze"):
        module._require_frozen_code()
