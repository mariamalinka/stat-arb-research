"""The explanations offered after the holdout run, checked where the truth is known."""

import numpy as np
import pandas as pd
import pytest

from statarb.exploratory import persistence, speed_bias


def test_unrelated_stocks_seem_to_revert() -> None:
    table = speed_bias([0.0, 20.0], pairs=640)
    assert table["median"][0] > 5  # the true speed is zero
    assert table["passing_when_selected"][0] == 1
    assert table["rejected"][0] < 0.06
    assert table["rejected"][1] > 0.4


def test_real_cointegration_persists() -> None:
    days = pd.bdate_range("2020-01-01", periods=520)
    rng = np.random.default_rng(3)
    walks = {f"{side}{i}": rng.normal(0, 0.015, 520).cumsum() for side in "AXY" for i in range(6)}
    for i in range(6):  # B follows A, with a gap that half closes in about two sessions
        gap = np.zeros(520)
        for t in range(1, 520):
            gap[t] = 0.7 * gap[t - 1] + rng.normal(0, 0.01)
        walks[f"B{i}"] = walks[f"A{i}"] + gap
    returns = np.expm1(pd.DataFrame(walks, index=days).diff().fillna(0.0))
    date = days[253]
    universe = pd.DataFrame(
        [(date, name, ("real" if name[0] in "AB" else "none") + name[1]) for name in returns],
        columns=["formation_date", "ticker", "industry"],
    )
    names = [str(i) for i in range(6)]
    chosen = pd.DataFrame(
        {"formation_date": date, "a": ["A" + i for i in names], "b": ["B" + i for i in names]}
    ).assign(pvalue=0.01)
    result = persistence(returns, universe, chosen)
    assert result["selected_after"] > 0.8
    assert result["all_after"] == pytest.approx(result["selected_after"] / 2, abs=0.2)
