"""Indian registration plate normalization, validation, and multi-frame confirmation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re
from typing import Sequence

# Official Indian RTO state and union territory codes (including legacy OR for Odisha
# and TS/TG for Telangana).
VALID_INDIAN_STATE_CODES: frozenset[str] = frozenset(
    {
        "AN",
        "AP",
        "AR",
        "AS",
        "BR",
        "CG",
        "CH",
        "DD",
        "DL",
        "DN",
        "GA",
        "GJ",
        "HP",
        "HR",
        "JH",
        "JK",
        "KA",
        "KL",
        "LA",
        "LD",
        "MH",
        "ML",
        "MN",
        "MP",
        "MZ",
        "NL",
        "OD",
        "OR",
        "PB",
        "PY",
        "RJ",
        "SK",
        "TG",
        "TN",
        "TR",
        "TS",
        "UK",
        "UP",
        "WB",
    }
)

# Standard Indian commercial/private plate:
#   2-letter state code + 1-2 digit RTO code + 0-3 series letters + 4-digit number
#   Examples: KA01FA1762, KA01FA2281, KL154290, DL1PC9096, MH01LA6269
INDIAN_STANDARD_REGEX = re.compile(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{0,3})([0-9]{4})$")

# Bharat (BH) series registration: YY BH #### XX (letters exclude I and O per MoRTH)
INDIAN_BH_REGEX = re.compile(r"^([0-9]{2})BH([0-9]{4})([A-HJ-NP-Z]{1,2})$")


# Visual confusion maps bounded strictly to Indian RTO/plate character ambiguity.
AMBIGUOUS_DIGIT_FROM_LETTER: dict[str, str] = {
    "O": "0",
    "I": "1",
    "B": "8",
    "S": "5",
    "Z": "2",
}
AMBIGUOUS_LETTER_FROM_DIGIT: dict[str, str] = {
    "0": "O",
    "1": "I",
    "8": "B",
    "5": "S",
    "2": "Z",
}


@dataclass(frozen=True)
class PlateValidationResult:
    """Result of normalizing and validating a candidate registration plate string."""

    raw_text: str
    normalized_text: str
    is_valid: bool
    format_name: str
    reason: str


@dataclass(frozen=True)
class PlateResolutionResult:
    """Result of resolving Indian registration text across independent OCR passes."""

    raw_text: str
    normalized_text: str
    is_valid: bool
    format_name: str
    reason: str
    corrected_positions: tuple[int, ...] = ()
    supporting_passes: int = 0


def normalize_plate_text(raw_text: str) -> str:
    """Normalize OCR output to uppercase ASCII alphanumeric without guessing characters."""
    if not raw_text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", raw_text.upper())


def validate_indian_plate(raw_text: str) -> PlateValidationResult:
    """Validate candidate OCR text against Indian vehicle registration formats.

    Never fabricates or silently substitutes ambiguous characters (such as O/0 or I/1).
    """
    normalized = normalize_plate_text(raw_text)
    if not normalized:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text="",
            is_valid=False,
            format_name="invalid_empty",
            reason="Empty OCR text after normalization.",
        )

    if len(normalized) < 7 or len(normalized) > 11:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text=normalized,
            is_valid=False,
            format_name="invalid_length",
            reason=f"Length {len(normalized)} outside valid Indian plate range (7-11).",
        )

    bh_match = INDIAN_BH_REGEX.fullmatch(normalized)
    if bh_match:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text=normalized,
            is_valid=True,
            format_name="indian_bh",
            reason="Matched Indian Bharat (BH) registration format.",
        )

    std_match = INDIAN_STANDARD_REGEX.fullmatch(normalized)
    if not std_match:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text=normalized,
            is_valid=False,
            format_name="invalid_pattern",
            reason="Does not match Indian standard or BH registration pattern.",
        )

    state_code = std_match.group(1)
    district_code = std_match.group(2)
    if state_code not in VALID_INDIAN_STATE_CODES:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text=normalized,
            is_valid=False,
            format_name="invalid_state_code",
            reason=f"Unrecognized Indian state/UT code {state_code!r}.",
        )

    if int(district_code) == 0:
        return PlateValidationResult(
            raw_text=raw_text,
            normalized_text=normalized,
            is_valid=False,
            format_name="invalid_district_code",
            reason=f"Invalid zero RTO district code {district_code!r}.",
        )

    return PlateValidationResult(
        raw_text=raw_text,
        normalized_text=normalized,
        is_valid=True,
        format_name="indian_standard",
        reason=f"Matched Indian standard registration format ({state_code}).",
    )


def _match_with_ambiguity(
    normalized: str,
    max_edits: int = 2,
) -> list[tuple[str, tuple[int, ...]]]:
    """Return valid Indian plate candidates reachable within ``max_edits`` visual swaps."""
    n = len(normalized)
    if n < 7 or n > 11 or max_edits < 0:
        return []

    candidates: dict[str, tuple[int, ...]] = {}

    def _try_candidate(chars: list[str], edits: list[int]) -> None:
        if len(edits) > max_edits:
            return
        text = "".join(chars)
        validation = validate_indian_plate(text)
        if validation.is_valid:
            key = validation.normalized_text
            edit_tuple = tuple(sorted(edits))
            if key not in candidates or len(edit_tuple) < len(candidates[key]):
                candidates[key] = edit_tuple

    # Try standard RTO splits: 2 state letters + (1 or 2) district digits + (0..3) series + 4 digits
    for dist_len in (2, 1):
        series_len = n - 2 - dist_len - 4
        if not 0 <= series_len <= 3:
            continue
        chars = list(normalized)
        edits: list[int] = []
        valid_struct = True

        # State code (indices 0..1): strictly letters, never rewrite unrelated state codes blindly
        for idx in (0, 1):
            ch = chars[idx]
            if not ch.isalpha():
                mapped = AMBIGUOUS_LETTER_FROM_DIGIT.get(ch)
                if mapped is None:
                    valid_struct = False
                    break
                chars[idx] = mapped
                edits.append(idx)
        if not valid_struct or "".join(chars[:2]) not in VALID_INDIAN_STATE_CODES:
            continue

        # District digits
        for idx in range(2, 2 + dist_len):
            ch = chars[idx]
            if not ch.isdigit():
                mapped = AMBIGUOUS_DIGIT_FROM_LETTER.get(ch)
                if mapped is None:
                    valid_struct = False
                    break
                chars[idx] = mapped
                edits.append(idx)
        if not valid_struct:
            continue

        # Series letters
        series_start = 2 + dist_len
        for idx in range(series_start, series_start + series_len):
            ch = chars[idx]
            if not ch.isalpha():
                mapped = AMBIGUOUS_LETTER_FROM_DIGIT.get(ch)
                if mapped is None:
                    valid_struct = False
                    break
                chars[idx] = mapped
                edits.append(idx)
        if not valid_struct:
            continue

        # Trailing 4 numeric digits
        for idx in range(n - 4, n):
            ch = chars[idx]
            if not ch.isdigit():
                mapped = AMBIGUOUS_DIGIT_FROM_LETTER.get(ch)
                if mapped is None:
                    valid_struct = False
                    break
                chars[idx] = mapped
                edits.append(idx)
        if valid_struct:
            _try_candidate(chars, edits)

    # Also check BH series: 2 digits + BH + 4 digits + 1-2 letters (10-11 chars)
    if n in (10, 11):
        chars = list(normalized)
        edits = []
        valid_bh = True
        for idx in (0, 1, 4, 5, 6, 7):
            ch = chars[idx]
            if not ch.isdigit():
                mapped = AMBIGUOUS_DIGIT_FROM_LETTER.get(ch)
                if mapped is None:
                    valid_bh = False
                    break
                chars[idx] = mapped
                edits.append(idx)
        if valid_bh:
            for idx in (2, 3, *range(8, n)):
                ch = chars[idx]
                if not ch.isalpha():
                    mapped = AMBIGUOUS_LETTER_FROM_DIGIT.get(ch)
                    if mapped is None:
                        valid_bh = False
                        break
                    chars[idx] = mapped
                    edits.append(idx)
        if valid_bh:
            _try_candidate(chars, edits)

    return sorted(candidates.items(), key=lambda item: (len(item[1]), item[0]))


def _is_visually_equivalent(ch_a: str, ch_b: str) -> bool:
    """Return True if characters match identically or are a known visual confusion pair."""
    if ch_a == ch_b:
        return True
    return (
        AMBIGUOUS_DIGIT_FROM_LETTER.get(ch_a) == ch_b
        or AMBIGUOUS_LETTER_FROM_DIGIT.get(ch_a) == ch_b
        or AMBIGUOUS_DIGIT_FROM_LETTER.get(ch_b) == ch_a
        or AMBIGUOUS_LETTER_FROM_DIGIT.get(ch_b) == ch_a
    )


def resolve_indian_plate_with_evidence(
    observations: Sequence[tuple[str, float]],
    min_confidence: float = 0.70,
    min_corroborating_passes: int = 2,
) -> PlateResolutionResult:
    """Resolve an Indian plate across independent OCR passes using strict evidence gating.

    Never converts uncertain single-pass guesses: ambiguous substitutions (O/0, I/1, B/8,
    S/5, Z/2) require either a strict valid pass or corroboration across at least
    ``min_corroborating_passes`` agreeing high-confidence OCR passes.
    """
    high_conf: list[tuple[str, str, float]] = []
    for raw_text, conf in observations:
        norm = normalize_plate_text(raw_text)
        if norm and conf >= min_confidence:
            high_conf.append((raw_text, norm, float(conf)))

    if not high_conf:
        return PlateResolutionResult(
            raw_text="",
            normalized_text="",
            is_valid=False,
            format_name="insufficient_evidence",
            reason="No high-confidence OCR observation available.",
        )

    # 1. Prefer any pass that already passes strict Indian validation with zero edits.
    direct_valid: list[tuple[str, PlateValidationResult, float]] = []
    for raw_text, _norm, conf in high_conf:
        res = validate_indian_plate(raw_text)
        if res.is_valid:
            direct_valid.append((raw_text, res, conf))

    if direct_valid:
        raw_text, best_res, _ = max(direct_valid, key=lambda item: item[2])
        return PlateResolutionResult(
            raw_text=raw_text,
            normalized_text=best_res.normalized_text,
            is_valid=True,
            format_name=best_res.format_name,
            reason=best_res.reason,
            corrected_positions=(),
            supporting_passes=len(direct_valid),
        )

    # 2. Check evidence-gated disambiguation across independent same-length passes.
    candidate_map: dict[str, list[tuple[str, str, float, tuple[int, ...]]]] = {}
    for raw_text, norm, conf in high_conf:
        for cand_text, edits in _match_with_ambiguity(norm, max_edits=2):
            candidate_map.setdefault(cand_text, []).append((raw_text, norm, conf, edits))

    best_choice: tuple[int, float, str, str, tuple[int, ...], int] | None = None
    for cand_text, _supporting in candidate_map.items():
        same_len_obs = [obs for obs in high_conf if len(obs[1]) == len(cand_text)]
        compatible = [
            obs
            for obs in same_len_obs
            if all(_is_visually_equivalent(obs[1][i], cand_text[i]) for i in range(len(cand_text)))
        ]
        if len(compatible) < min_corroborating_passes:
            continue

        # Ensure every single character is independently backed either by direct observation
        # in at least one pass OR by >=2 compatible high-confidence passes in a digit/letter slot
        # where only <=2 visual confusions exist and no pass contradicts unambiguously.
        min_edits = min(
            sum(1 for i in range(len(cand_text)) if obs[1][i] != cand_text[i])
            for obs in compatible
        )
        direct_char_support = all(
            any(obs[1][i] == cand_text[i] for obs in compatible)
            for i in range(len(cand_text))
        )
        mean_conf = sum(obs[2] for obs in compatible) / len(compatible)
        if not direct_char_support and (min_edits > 2 or mean_conf < 0.80):
            continue

        diff_positions = tuple(
            i
            for i in range(len(cand_text))
            if any(obs[1][i] != cand_text[i] for obs in compatible)
        )
        # Never allow changing state code letters without unanimous or direct letter support.
        if any(idx in (0, 1) for idx in diff_positions) and not direct_char_support:
            continue

        score_key = (len(compatible), mean_conf, -min_edits)
        if best_choice is None or score_key > (best_choice[0], best_choice[1], best_choice[5]):
            best_choice = (
                len(compatible),
                mean_conf,
                compatible[0][0],
                cand_text,
                diff_positions,
                -min_edits,
            )

    if best_choice is not None:
        count, mean_conf, orig_raw, resolved, diff_pos, _ = best_choice
        val = validate_indian_plate(resolved)
        return PlateResolutionResult(
            raw_text=orig_raw,
            normalized_text=resolved,
            is_valid=True,
            format_name=f"{val.format_name}_corroborated",
            reason=(
                f"Resolved {resolved} via {count} independent OCR passes "
                f"(mean conf {mean_conf:.2f}, corrected indices={list(diff_pos)})."
            ),
            corrected_positions=diff_pos,
            supporting_passes=count,
        )

    first_raw, first_norm, _ = high_conf[0]
    fallback_val = validate_indian_plate(first_raw)
    return PlateResolutionResult(
        raw_text=first_raw,
        normalized_text=first_norm,
        is_valid=False,
        format_name=fallback_val.format_name,
        reason=fallback_val.reason,
    )


class PlateConfirmationTracker:
    """Requires consensus across multiple video frames before confirming a plate."""

    def __init__(self, required_confirmations: int = 3, window_size: int = 5) -> None:
        if required_confirmations < 1:
            raise ValueError("required_confirmations must be at least 1.")
        if window_size < required_confirmations:
            raise ValueError("window_size must be >= required_confirmations.")

        self.required_confirmations = required_confirmations
        self.window_size = window_size
        self._recent_frames: deque[frozenset[str]] = deque(maxlen=window_size)

    def update(self, valid_plates: list[str] | tuple[str, ...] | set[str]) -> set[str]:
        """Record valid normalized plates seen in the current frame and return confirmed ones."""
        current = frozenset(p for p in valid_plates if p)
        self._recent_frames.append(current)

        counts: dict[str, int] = {}
        for frame_plates in self._recent_frames:
            for plate in frame_plates:
                counts[plate] = counts.get(plate, 0) + 1

        return {
            plate
            for plate, count in counts.items()
            if plate in current and count >= self.required_confirmations
        }

    def reset(self) -> None:
        """Clear accumulated frame history."""
        self._recent_frames.clear()
