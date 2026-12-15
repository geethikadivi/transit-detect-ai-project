"""Automated unit tests for Phase 4 Indian registration plate validation and confirmation."""

import pytest

from src.validator import (
    PlateConfirmationTracker,
    normalize_plate_text,
    resolve_indian_plate_with_evidence,
    validate_indian_plate,
)


def test_normalize_plate_text_strips_punctuation_without_guessing_characters():
    """Normalization uppercases and removes separators without altering ambiguous chars."""
    assert normalize_plate_text(" ka-01 fa-1762 ") == "KA01FA1762"
    assert normalize_plate_text("KL-15 4290") == "KL154290"
    # O/0 and I/1 must never be silently rewritten
    assert normalize_plate_text("OL1P C9098") == "OL1PC9098"


@pytest.mark.parametrize(
    ("raw_text", "expected_normalized", "expected_format"),
    [
        ("KA 01-FA-1762", "KA01FA1762", "indian_standard"),
        ("KA-01FA-2281", "KA01FA2281", "indian_standard"),
        ("KL-15 4290", "KL154290", "indian_standard"),
        ("DL1P C9096", "DL1PC9096", "indian_standard"),
        ("MH 01 LA 6269", "MH01LA6269", "indian_standard"),
        ("22 BH 1234 AA", "22BH1234AA", "indian_bh"),
    ],
)
def test_validate_indian_plate_accepts_valid_indian_formats(
    raw_text, expected_normalized, expected_format
):
    """Valid Indian standard (including state transport 0-letter series) and BH plates pass."""
    result = validate_indian_plate(raw_text)
    assert result.is_valid is True
    assert result.normalized_text == expected_normalized
    assert result.format_name == expected_format


@pytest.mark.parametrize(
    ("raw_text", "expected_format"),
    [
        ("", "invalid_empty"),
        ("   ---  ", "invalid_empty"),
        ("03", "invalid_length"),
        ("LIMITDSTOP", "invalid_pattern"),
        ("OLIPC9098", "invalid_pattern"),
        ("ZZ01AB1234", "invalid_state_code"),
        ("KA01AB123", "invalid_pattern"),
    ],
)
def test_validate_indian_plate_rejects_non_plates_and_uncertain_reads(
    raw_text, expected_format
):
    """Non-plate text, unknown state codes, and partial fragments are rejected cleanly."""
    result = validate_indian_plate(raw_text)
    assert result.is_valid is False
    assert result.format_name == expected_format


def test_plate_confirmation_tracker_requires_multi_frame_consensus():
    """Plates confirm only after reaching required_confirmations within sliding window."""
    tracker = PlateConfirmationTracker(required_confirmations=3, window_size=4)

    assert tracker.update(["KA01FA1762"]) == set()
    assert tracker.update(["KA01FA1762", "KL154290"]) == set()
    assert tracker.update(["KA01FA1762"]) == {"KA01FA1762"}

    # Once KA01FA1762 drops out of the current frame, it is not returned as active.
    assert tracker.update(["KL154290"]) == set()
    assert tracker.update(["KL154290"]) == {"KL154290"}

    tracker.reset()
    assert tracker.update(["KL154290"]) == set()


def test_plate_confirmation_tracker_validates_init_params():
    """Invalid confirmation parameters raise ValueError."""
    with pytest.raises(ValueError, match="required_confirmations"):
        PlateConfirmationTracker(required_confirmations=0, window_size=3)
    with pytest.raises(ValueError, match="window_size"):
        PlateConfirmationTracker(required_confirmations=4, window_size=3)


def test_resolve_indian_plate_requires_independent_evidence_for_ambiguity():
    """Visual confusions require corroboration across independent passes; non-plates reject."""
    # Single pass alone must not blindly guess ambiguous substitutions
    single = resolve_indian_plate_with_evidence([("KA-OI FA1782", 0.85)], min_confidence=0.70)
    assert single.is_valid is False

    # Independent passes supplying direct evidence for each ambiguous glyph corroborate cleanly
    corroborated = resolve_indian_plate_with_evidence(
        [
            ("KA-0I FA1782", 0.84),  # supplies '0' and '8'
            ("KA-O1 FA17B2", 0.86),  # supplies '1'
        ],
        min_confidence=0.70,
    )
    assert corroborated.is_valid is True
    assert corroborated.normalized_text == "KA01FA1782"
    assert corroborated.supporting_passes == 2

    # Unrelated words, ads, and non-visual mismatches (like OLIPC9098 or LIMITDSTOP) reject
    rejected = resolve_indian_plate_with_evidence(
        [("OLIP C9098", 0.85), ("OLIP C9098", 0.84)], min_confidence=0.70
    )
    assert rejected.is_valid is False

    ad_text = resolve_indian_plate_with_evidence(
        [("LIMITD STOP", 0.96), ("LIMITD STOP", 0.95)], min_confidence=0.70
    )
    assert ad_text.is_valid is False
