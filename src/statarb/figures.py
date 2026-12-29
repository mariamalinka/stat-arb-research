"""The figures of the report. Each function draws one finished figure from numbers it is given."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f3f3f1"

STYLE = {
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 8.5,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "svg.fonttype": "path",
    "svg.hashsalt": "statarb",
}


def _new(
    rows: int = 1, columns: int = 1, height: float = 2.6, **options: bool
) -> tuple[Figure, list[Axes]]:
    mpl.rcParams.update(STYLE)
    figure, axes = plt.subplots(rows, columns, figsize=(6.5, height), squeeze=False, **options)
    return figure, list(axes.ravel())


def save(figure: Figure, path: Path) -> None:
    figure.savefig(path, bbox_inches="tight", pad_inches=0.05, metadata={"Date": None})
    plt.close(figure)


def cumulative(before: pd.Series, after: pd.Series) -> Figure:
    """Cumulative return of the selected strategy over the three periods."""
    figure, (axis,) = _new(height=2.8)
    axis.axvspan(pd.Timestamp("2020-01-01"), after.index[-1], color=SHADE, lw=0)
    axis.axhline(0, color=MUTED, lw=0.6)
    lines = [(before, ORANGE, "Before costs"), (after, BLUE, "After base costs")]
    for series, color, label in lines:
        total = series.cumsum() * 100
        axis.plot(total.index, total, color=color, lw=1.4, label=label)
        axis.annotate(
            f"{total.iloc[-1]:.0f}%",
            (total.index[-1], total.iloc[-1]),
            xytext=(4, -3),
            textcoords="offset points",
            color=INK,
        )
    top = axis.get_ylim()[1]
    for start, name in [("2005", "Development"), ("2013", "Validation"), ("2020", "Holdout")]:
        axis.text(pd.Timestamp(start) + pd.Timedelta(days=60), top, name, color=MUTED, va="top")
        if start != "2005":
            axis.axvline(pd.Timestamp(start), color=MUTED, lw=0.6)
    axis.set_ylabel("Cumulative return, % of capital")
    axis.set_xlim(before.index[0], before.index[-1])
    axis.legend(loc="lower right", ncols=2, bbox_to_anchor=(1, 1), borderaxespad=0.2)
    return figure


def models(table: pd.DataFrame) -> Figure:
    """Mean monthly return before and after costs. Columns: period, model, gross, net."""
    figure, axes = _new(1, 2, height=2.3, sharey=True)
    for axis, (period, rows) in zip(axes, table.groupby("period", sort=False), strict=True):
        x = np.arange(len(rows))
        axis.axhline(0, color=MUTED, lw=0.6)
        axis.vlines(x, rows["net"], rows["gross"], color="#c9c9c9", lw=1.5, zorder=2)
        for column, color, label in [
            ("gross", ORANGE, "Before costs"),
            ("net", BLUE, "After base costs"),
        ]:
            axis.scatter(
                x, rows[column], s=44, color=color, edgecolor="white", lw=1, label=label, zorder=3
            )
        axis.set_xticks(x, list(rows["model"]))
        axis.set_xlim(-0.5, len(rows) - 0.5)
        axis.set_title(str(period))
    axes[0].set_ylabel("Basis points per month")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        bbox_to_anchor=(0.91, 1.12),
        handletextpad=0.2,
    )
    figure.subplots_adjust(wspace=0.08)
    return figure


def trials(sharpes: dict[str, float], luck: float, selected: str) -> Figure:
    """Validation Sharpe ratio of all 15 configurations against the best expected from luck."""
    figure, (axis,) = _new(height=2.75)
    names = list(sharpes)[::-1]
    values = [sharpes[n] for n in names]
    y = np.arange(len(names))
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", visible=True)
    axis.axvline(0, color=MUTED, lw=0.6)
    colors = [BLUE if n == selected else "#b9c3cf" for n in names]
    axis.barh(y, values, height=0.62, color=colors)
    axis.axvline(luck, color=ORANGE, lw=1.5)
    axis.text(luck - 0.04, 1, "Best expected from\n15 unskilled trials", ha="right", va="center")
    chosen = names.index(selected)
    axis.text(sharpes[selected] + 0.04, chosen, f"Selected: {sharpes[selected]:.2f}", va="center")
    axis.set_yticks(y, [f"{n[:2].upper()}, {n[-2]}.{n[-1]}" for n in names])
    axis.set_xlabel("Net Sharpe ratio, 2013–2019")
    axis.set_xlim(min(values) - 0.1, luck + 0.15)
    return figure


def cost_curve(costs: np.ndarray, curves: dict[str, np.ndarray], even: dict[str, float]) -> Figure:
    """Net Sharpe ratio on the holdout as trading becomes more expensive."""
    figure, (axis,) = _new(height=2.15)
    axis.axhline(0, color=MUTED, lw=0.6)
    axis.axvline(5, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    for (label, values), color in zip(curves.items(), (BLUE, ORANGE), strict=True):
        axis.plot(costs * 1e4, values, color=color, lw=2, label=label)
        if even[label] > 0:
            axis.plot(even[label] * 1e4, 0, "o", color=color, ms=7, mec="white", mew=1)
            axis.annotate(
                f"Break-even at {even[label] * 1e4:.1f} bps",
                (even[label] * 1e4, 0),
                xytext=(5, 6),
                textcoords="offset points",
            )
    axis.text(5.15, axis.get_ylim()[0] * 0.97, "Base cost", color=MUTED, va="bottom")
    axis.set_xlabel("Cost of a one-way trade in each leg, basis points")
    axis.set_ylabel("Net Sharpe ratio, 2020–2025")
    axis.set_xlim(costs[0] * 1e4, costs[-1] * 1e4)
    for (label, values), above in zip(curves.items(), (True, False), strict=True):
        axis.annotate(
            label,
            (costs[0] * 1e4, values[0]),
            xytext=(5, 6 if above else -24),
            textcoords="offset points",
        )
    axis.set_ylim(top=max(v[0] for v in curves.values()) + 0.5)
    return figure


def persistence(table: pd.DataFrame) -> Figure:
    """Share of pairs that look cointegrated in the formation year and in the year after."""
    figure, (axis,) = _new(height=2.4)
    x = np.arange(len(table))
    series = [
        ("selected_before", BLUE, "Selected pairs, formation year"),
        ("selected_after", ORANGE, "Selected pairs, next year"),
        ("all_after", AQUA, "All same-industry pairs, next year"),
    ]
    for i, (column, color, label) in enumerate(series):
        bars = axis.bar(
            x + (i - 1) * 0.25, table[column] * 100, width=0.22, color=color, label=label
        )
        axis.bar_label(bars, fmt="%.0f%%", padding=2, color=INK)
    axis.set_xticks(x, list(table.index))
    axis.set_ylim(0, 105)
    axis.set_ylabel("Pairs with p < 0.05, %")
    axis.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=3, columnspacing=1, handlelength=1
    )
    return figure


def trades(
    examples: Sequence[tuple[str, pd.Series, pd.Timestamp, pd.Timestamp]], threshold: float
) -> Figure:
    """The standardised spread around single trades. The holding period is shaded."""
    figure, axes = _new(1, len(examples), height=2.2, sharey=True)
    for axis, (title, zscore, entry, leave) in zip(axes, examples, strict=True):
        axis.axvspan(entry, leave, color="#e9f1fb", lw=0)
        axis.axhline(0, color=MUTED, lw=0.6)
        for level in (-threshold, threshold):
            axis.axhline(level, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        axis.plot(zscore.index, zscore, color=BLUE)
        axis.set_title(title)
        locator = mdates.AutoDateLocator(maxticks=5)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[0].set_ylabel("Standardised spread")
    figure.subplots_adjust(wspace=0.08)
    return figure
