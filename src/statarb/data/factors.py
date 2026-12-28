"""Daily Fama-French factors and momentum from the Ken French library."""

from __future__ import annotations

import io
import re
import zipfile

import pandas as pd

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "five_factors": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "momentum": "F-F_Momentum_Factor_daily_CSV.zip",
}


def parse_factor_file(content: bytes) -> pd.DataFrame:
    """Read one zipped file. Returns decimal returns, with missing values as NaN."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    first = next(i for i, line in enumerate(lines) if re.match(r"\s*\d{8}\s*,", line))
    header = next(line for line in reversed(lines[:first]) if line.strip())
    rows = [line for line in lines[first:] if re.match(r"\s*\d{8}\s*,", line)]
    names = [name.strip().lower().replace("-", "_") for name in header.split(",")][1:]
    frame = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date", *names])
    frame.index = pd.DatetimeIndex(
        pd.to_datetime(frame.pop("date").astype(str), format="%Y%m%d"), name="date"
    ).as_unit("ns")
    return frame.mask(frame <= -99) / 100
