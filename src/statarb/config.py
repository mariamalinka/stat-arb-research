"""Typed settings, loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DownloadConfig:
    batch_size: int
    pause_seconds: float
    max_attempts: int


@dataclass(frozen=True)
class QualityConfig:
    max_abs_move: float
    stale_run: int
    max_split_day_dividend: float


@dataclass(frozen=True)
class UniverseConfig:
    size: int
    lookback_months: int
    min_price: float
    shortlist_size: int
    first_formation: date

    def __post_init__(self) -> None:
        if self.shortlist_size < self.size:
            raise ValueError("shortlist_size must be at least size")


@dataclass(frozen=True)
class ReturnFix:
    date: date
    value: float
    reason: str


@dataclass(frozen=True)
class ManualConfig:
    """Corrections of source errors, each explained in the configuration file."""

    exclude: dict[str, str]
    profiles: dict[str, dict[str, str]]
    returns: dict[str, list[ReturnFix]]


@dataclass(frozen=True)
class DataConfig:
    snapshot: str
    start: date
    end: date
    download: DownloadConfig
    quality: QualityConfig
    universe: UniverseConfig
    manual: ManualConfig

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError("start must be before end")


def _manual(raw: dict[str, Any]) -> ManualConfig:
    fixes = {t: [ReturnFix(**f) for f in items] for t, items in raw["returns"].items()}
    return ManualConfig(exclude=raw["exclude"], profiles=raw["profiles"], returns=fixes)


@dataclass(frozen=True)
class StrategyConfig:
    """One of the preregistered configurations."""

    name: str
    model: str
    entry_threshold: float
    pairs: int | None  # None trades every candidate
    formation_months: int
    trading_months: int
    delay: int
    min_reversion: float | None = None

    def __post_init__(self) -> None:
        if self.model not in {"distance", "ols", "rolling_ols", "kalman", "frozen", "basket"}:
            raise ValueError(f"unknown model {self.model!r}")
        if self.delay < 1:
            raise ValueError("a signal cannot be traded at the price that produced it")


def load_strategy_config(path: Path) -> StrategyConfig:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return StrategyConfig(name=path.stem, **raw)


def load_data_config(path: Path) -> DataConfig:
    """Read a data configuration. Unknown or missing keys raise an error."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DataConfig(
        **{
            **raw,
            "download": DownloadConfig(**raw["download"]),
            "quality": QualityConfig(**raw["quality"]),
            "universe": UniverseConfig(**raw["universe"]),
            "manual": _manual(raw["manual"]),
        }
    )
