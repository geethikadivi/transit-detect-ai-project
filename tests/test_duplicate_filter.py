"""Automated unit tests for Phase 5 cooldown duplicate detection filter."""

import pytest

from src.duplicate_filter import DuplicateDetectionFilter


def test_duplicate_filter_invalid_cooldown_raises():
    """Negative cooldown_seconds raises ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        DuplicateDetectionFilter(cooldown_seconds=-1.0)


def test_duplicate_filter_suppresses_normalized_duplicates_until_cooldown_expires():
    """Equivalent formatted plates are suppressed inside cooldown and accepted afterwards."""
    now = [100.0]
    flt = DuplicateDetectionFilter(cooldown_seconds=30.0, clock=lambda: now[0])

    assert flt.should_accept("KA-01 FA-1762") is True
    assert flt.is_in_cooldown("ka01fa1762") is True
    assert flt.remaining_cooldown("KA 01 FA 1762") == pytest.approx(30.0)

    # Same bus within cooldown is rejected
    now[0] = 115.0
    assert flt.should_accept("KA01FA1762") is False
    assert flt.remaining_cooldown("KA01FA1762") == pytest.approx(15.0)

    # Once cooldown elapses, the same bus is accepted again
    now[0] = 130.0
    assert flt.is_in_cooldown("KA01FA1762") is False
    assert flt.should_accept("KA01FA1762") is True


def test_duplicate_filter_tracks_multiple_buses_independently():
    """Suppressing one bus does not suppress another bus in the same batch."""
    now = [10.0]
    flt = DuplicateDetectionFilter(cooldown_seconds=20.0, clock=lambda: now[0])

    assert flt.filter_new(["KA01FA1762", "KA-01FA-1762", "KL154290"]) == [
        "KA01FA1762",
        "KL154290",
    ]
    now[0] = 15.0
    assert flt.filter_new(["KA01FA1762", "KL154290", "KA01FA2281"]) == ["KA01FA2281"]


def test_duplicate_filter_prune_and_reset_and_empty_input():
    """Empty inputs return False; prune_expired and reset clear stale state."""
    now = [0.0]
    flt = DuplicateDetectionFilter(cooldown_seconds=10.0, clock=lambda: now[0])

    assert flt.should_accept("   ---  ") is False
    assert flt.should_accept("KA01FA1762") is True

    now[0] = 12.0
    assert flt.prune_expired() == 1
    assert flt.should_accept("KA01FA1762") is True

    flt.reset()
    assert flt.is_in_cooldown("KA01FA1762") is False
