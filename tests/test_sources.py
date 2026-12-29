"""Parsers for the public files, tested on short samples in the original layouts."""

import io
import zipfile

import pandas as pd
import pytest

from statarb.data.candidates import company_key, parse_directories
from statarb.data.coverage import classify_removals, parse_sp500_removals, summarise
from statarb.data.factors import parse_factor_file
from statarb.data.store import Entry

NASDAQ = """\
Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
GOOG|Alphabet Inc. - Class C Capital Stock|Q|N|N|100|N|N
GOOGL|Alphabet Inc. - Class A Common Stock|Q|N|N|100|N|N
NTRS|Northern Trust Corporation - Common Stock|Q|N|N|100|N|N
QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N
ABCAW|Example Holdings - Warrant|Q|N|N|100|N|N
SPAC|Example Acquisition Corp. - Class A Common Stock|Q|N|N|100|N|N
ASML|ASML Holding N.V. - New York Registry Shares|Q|N|N|100|N|N
PDD|PDD Holdings Inc. - American Depositary Shares|Q|N|N|100|N|N
ZZZT|Test Stock - Common Stock|Q|Y|N|100|N|N
File Creation Time: 1228202621:31|||||||
"""
OTHER = """\
ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
BRK.B|Berkshire Hathaway Inc. New Common Stock|N|BRK.B|N|100|N|BRK=B
NA|Example Mining Corp Common Stock|A|NA|N|100|N|NA
BAC$B|Bank of America Corporation Depositary Shares|N|BACpB|N|100|N|BAC-B
SPY|SPDR S&P 500|P|SPY|Y|100|N|SPY
UAL|United Airlines Holdings, Inc. Common Stock|N|UAL|N|100|N|UAL
File Creation Time: 1228202621:31|||||||
"""


def test_only_common_stocks_are_candidates() -> None:
    table = parse_directories(NASDAQ, OTHER)
    assert table["ticker"].tolist() == ["BRK-B", "GOOG", "GOOGL", "NA", "NTRS", "UAL"]
    companies = table.set_index("ticker")["company"]
    assert companies["GOOG"] == companies["GOOGL"] == "alphabet inc"


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Fox Corporation - Class B Common Stock", "fox corporation"),
        ("Under Armour, Inc. Class A Common Stock", "under armour inc"),
        ("Lennar Corporation Class B", "lennar corporation"),
        ("Nike, Inc. Common Stock", "nike inc"),
        ("Berkshire Hathaway Inc. New Common Stock", "berkshire hathaway inc"),
    ],
)
def test_company_key(name: str, key: str) -> None:
    assert company_key(name) == key


SP500 = """
<table><tr><th>Symbol</th><th>Security</th></tr><tr><td>MMM</td><td>3M</td></tr></table>
<table>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th>
<th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>September 16, 2008</td><td>HRS</td><td>Harris</td><td>LEH</td><td>Lehman</td>
<td>Bankruptcy</td></tr>
<tr><td>December 31, 2008</td><td>X1</td><td>New</td><td>WB</td><td>Wachovia</td>
<td>Acquired</td></tr>
<tr><td>April 1, 2010</td><td>X4</td><td>New</td><td>GENZ</td><td>Genzyme</td>
<td>Acquired</td></tr>
<tr><td>June 1, 2010</td><td>X2</td><td>New</td><td>OLD</td><td>Old Co</td><td>Size</td></tr>
<tr><td>June 2, 2010</td><td>X3</td><td>New</td><td></td><td></td><td>Added only</td></tr>
</table>
"""


def test_coverage_counts_reused_tickers_as_not_covered() -> None:
    removals = parse_sp500_removals(SP500)
    assert removals["ticker"].tolist() == ["LEH", "WB", "GENZ", "OLD"]
    entries = {
        "WB": Entry("f", "h", "t", 1, "2014-04-17", "2025-12-31"),  # Weibo, not Wachovia
        "GENZ": Entry("f", "h", "t", 1, "2008-01-24", "2025-12-31"),  # now a fund
        "OLD": Entry("f", "h", "t", 1, "2004-01-02", "2025-12-31"),
    }
    start, end = pd.Timestamp("2004-01-01"), pd.Timestamp("2025-12-31")
    classified = classify_removals(removals, entries, start, end)
    assert classified["status"].tolist() == ["missing", "reused", "reused", "covered"]
    assert summarise(classified).loc["total", "not_covered"] == pytest.approx(3 / 4)


def test_factor_file() -> None:
    text = (
        "This file was created by CMPT_ME_BEME_OP_INV_RETS_DAILY\n\n"
        ",Mkt-RF,SMB,RF\n20040102,  0.50, -1.00, 0.004\n20040105, -99.99, 1.00, 0.004\n"
        "\nCopyright 2025\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("factors.csv", text)
    table = parse_factor_file(buffer.getvalue())
    assert table.columns.tolist() == ["mkt_rf", "smb", "rf"]
    assert table.loc["2004-01-02"].tolist() == pytest.approx([0.005, -0.01, 0.00004])
    assert pd.isna(table.loc["2004-01-05", "mkt_rf"])
