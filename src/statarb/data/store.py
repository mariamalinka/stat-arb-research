"""Write-once storage for raw downloads.

Yahoo restates its history without notice, so a result can only be reproduced from the files it
was computed on. Each file is written once, made read-only and recorded in a manifest with its
SHA-256 checksum and download time.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


class IntegrityError(RuntimeError):
    """A stored file no longer matches its manifest entry."""


@dataclass(frozen=True)
class Entry:
    file: str
    sha256: str
    downloaded_at: str
    rows: int
    first: str
    last: str


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RawStore:
    """One Parquet file per ticker, plus a manifest."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest_path = root / "manifest.json"
        self.entries: dict[str, Entry] = {}
        self.no_data: dict[str, str] = {}
        if self.manifest_path.exists():
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.entries = {k: Entry(**v) for k, v in raw["files"].items()}
            self.no_data = raw["no_data"]

    def add(self, ticker: str, frame: pd.DataFrame) -> None:
        """Store one ticker. Replacing an existing file is an error."""
        if ticker in self.entries:
            raise FileExistsError(f"{ticker} is already stored; use a new snapshot name instead")
        if frame.empty:
            raise ValueError(f"{ticker} has no rows")
        # The prefix matters: Windows reserves names such as CON and PRN, and CON is a ticker.
        path = self.root / "prices" / f"px_{ticker}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary)
        if path.exists():  # left by a run that stopped before the manifest was saved
            path.chmod(stat.S_IWRITE | stat.S_IREAD)
        os.replace(temporary, path)
        path.chmod(stat.S_IREAD)
        self.no_data.pop(ticker, None)
        self.entries[ticker] = Entry(
            file=path.relative_to(self.root).as_posix(),
            sha256=sha256(path),
            downloaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
            rows=len(frame),
            first=str(frame.index[0].date()),
            last=str(frame.index[-1].date()),
        )

    def mark_no_data(self, ticker: str) -> None:
        """Record that the source was asked for a ticker and returned nothing."""
        self.no_data[ticker] = datetime.now(UTC).isoformat(timespec="seconds")

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "files": {k: asdict(v) for k, v in sorted(self.entries.items())},
            "no_data": dict(sorted(self.no_data.items())),
        }
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    def load(self, ticker: str) -> pd.DataFrame:
        """Read one ticker after checking its checksum."""
        entry = self.entries[ticker]
        path = self.root / entry.file
        if sha256(path) != entry.sha256:
            raise IntegrityError(f"{path} does not match the checksum in the manifest")
        return pd.read_parquet(path)

    def checksum(self) -> str:
        """One checksum for the whole snapshot, to record next to every result."""
        lines = [f"{ticker} {entry.sha256}" for ticker, entry in sorted(self.entries.items())]
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()
