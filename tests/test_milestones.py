from pathlib import Path

from so101.keys import DASHBOARD_KEYS, clear_live_keys, push_live_key
from so101.milestones import (
    MILESTONE_VALUES,
    format_milestone_prompt,
    mean_milestone,
    milestone_from_key,
    milestone_hist,
)


def test_milestone_from_key_digits() -> None:
    assert milestone_from_key("0") == 0.0
    assert milestone_from_key("1") == 0.1
    assert milestone_from_key("3") == 0.3
    assert milestone_from_key("5") == 0.5
    assert milestone_from_key("7") == 0.7
    assert milestone_from_key("9") == 1.0
    assert milestone_from_key("c") is None
    assert milestone_from_key(None) is None


def test_mean_and_hist() -> None:
    vals = [0.0, 0.3, 1.0, 1.0]
    assert mean_milestone(vals) == 0.575
    assert milestone_hist(vals) == {
        "0.0": 1,
        "0.1": 0,
        "0.3": 1,
        "0.5": 0,
        "0.7": 0,
        "1.0": 2,
    }
    assert "approach" in format_milestone_prompt().lower()
    assert MILESTONE_VALUES == (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)


def test_dashboard_accepts_milestone_digits(tmp_path: Path) -> None:
    for ch in "013579":
        assert ch in DASHBOARD_KEYS
    path = tmp_path / "live_keys.json"
    clear_live_keys(path=path)
    assert push_live_key("3", path=path) == "3"
    clear_live_keys(path=path)
