from pathlib import Path

import pytest

from statarb.data.prices import KNOWN_TICKER, SourceUnavailableError
from statarb.data.profiles import Profile, load_profiles

BLANK = Profile("", "")
GOOD = Profile("Software", "United States")


class FakeYahoo:
    """Answers from a list of replies per ticker; the last reply repeats."""

    def __init__(self, replies: dict[str, list[Profile]]) -> None:
        self.replies = replies

    def __call__(self, ticker: str) -> Profile:
        queue = self.replies[ticker]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def test_refused_request_is_tried_again(tmp_path: Path) -> None:
    source = FakeYahoo({"A": [BLANK, GOOD], KNOWN_TICKER: [GOOD]})
    assert load_profiles(["A"], tmp_path / "p.json", source, lambda _: None) == {"A": GOOD}


def test_blocked_source_stops_and_keeps_earlier_answers(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    blocked = FakeYahoo({"A": [GOOD], "B": [BLANK], KNOWN_TICKER: [BLANK]})
    with pytest.raises(SourceUnavailableError):
        load_profiles(["A", "B"], path, blocked, lambda _: None)
    later = FakeYahoo({"B": [BLANK], KNOWN_TICKER: [GOOD]})  # A is not asked for again
    assert load_profiles(["A", "B"], path, later, lambda _: None) == {"A": GOOD, "B": BLANK}


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        (GOOD, True),
        (Profile("Software", "Canada"), False),
        (Profile("REIT - Office", "United States"), False),
        (Profile("Shell Companies", "United States"), False),
        (BLANK, False),
    ],
)
def test_eligible_companies(profile: Profile, expected: bool) -> None:
    assert profile.is_us_operating_company is expected
