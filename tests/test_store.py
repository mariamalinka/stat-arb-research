from pathlib import Path

import pandas as pd
import pytest

from statarb.data.store import IntegrityError, RawStore
from statarb.data.synthetic import random_walk_prices


def test_round_trip_survives_a_restart(tmp_path: Path, sessions: pd.DatetimeIndex) -> None:
    frame = random_walk_prices(["CON"], sessions, seed=1)["CON"]
    store = RawStore(tmp_path)
    store.add("CON", frame)  # a reserved file name on Windows
    store.mark_no_data("GONE")
    store.save()

    reopened = RawStore(tmp_path)
    pd.testing.assert_frame_equal(reopened.load("CON"), frame, check_freq=False)
    assert reopened.checksum() == store.checksum()
    assert set(reopened.no_data) == {"GONE"}


def test_stored_files_cannot_be_replaced(tmp_path: Path, sessions: pd.DatetimeIndex) -> None:
    frame = random_walk_prices(["A"], sessions, seed=1)["A"]
    store = RawStore(tmp_path)
    store.add("A", frame)
    with pytest.raises(FileExistsError):
        store.add("A", frame)


def test_changed_file_is_detected(tmp_path: Path, sessions: pd.DatetimeIndex) -> None:
    frames = random_walk_prices(["A", "B"], sessions, seed=1)
    store = RawStore(tmp_path)
    store.add("A", frames["A"])
    path = tmp_path / store.entries["A"].file
    path.chmod(0o600)
    frames["B"].to_parquet(path)
    with pytest.raises(IntegrityError):
        store.load("A")


def test_file_left_by_an_interrupted_run_is_replaced(
    tmp_path: Path, sessions: pd.DatetimeIndex
) -> None:
    frame = random_walk_prices(["A"], sessions, seed=1)["A"]
    RawStore(tmp_path).add("A", frame)  # the manifest is never saved
    store = RawStore(tmp_path)
    store.add("A", frame)
    assert len(store.load("A")) == len(frame)
