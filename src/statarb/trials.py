"""The trial log: one line for every backtest that is run, including the failures."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from statarb.config import StrategyConfig


def git_state() -> str:
    """The current commit, marked when source files have uncommitted changes."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD") or "unknown"
    return commit + ("-dirty" if git("status", "--porcelain", "--", "src", "configs") else "")


def log_trial(
    path: Path, config: StrategyConfig, period: str, data_checksum: str, metrics: dict[str, Any]
) -> None:
    """Append one record. Earlier records are never changed."""
    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "period": period,
        "config": asdict(config),
        "commit": git_state(),
        "data": data_checksum,
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record) + "\n")
