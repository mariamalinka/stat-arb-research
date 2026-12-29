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
class ManualConfig:
    """Corrections of source errors, each explained in the configuration file."""

    exclude: dict[str, str]
    profiles: dict[str, dict[str, str]]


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


def load_data_config(path: Path) -> DataConfig:
    """Read a data configuration. Unknown or missing keys raise an error."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DataConfig(
        **{
            **raw,
            "download": DownloadConfig(**raw["download"]),
            "quality": QualityConfig(**raw["quality"]),
            "universe": UniverseConfig(**raw["universe"]),
            "manual": ManualConfig(**raw["manual"]),
        }
    )
