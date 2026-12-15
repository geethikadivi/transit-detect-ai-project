"""Automated unit tests for Phase 4 OCR engine and plate preprocessing (OCR mocked)."""

import numpy as np
import pytest

from src.ocr_engine import (
    OcrEngineError,
    OcrResult,
    PlateOcrCache,
    PlateOcrEngine,
    bbox_iou,
    build_alternative_ocr_preprocesses,
    draw_ocr_results,
    parse_rapidocr_output,
    preprocess_plate_for_ocr,
)
from src.plate_detector import PlateDetection


def test_preprocess_plate_for_ocr_upscales_and_pads_small_crops():
    """Small plate crops are upscaled to at least min_width and padded cleanly."""
    crop = np.full((40, 100, 3), 180, dtype=np.uint8)
    prepared = preprocess_plate_for_ocr(crop, min_width=220, padding=16)

    assert prepared.ndim == 3
    assert prepared.shape[1] == 220 + 32
    assert prepared.shape[0] == 88 + 32


def test_preprocess_plate_for_ocr_rejects_empty_crop():
    """Empty crop raises ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        preprocess_plate_for_ocr(np.array([], dtype=np.uint8))


def test_parse_rapidocr_output_orders_multiline_top_to_bottom():
    """Two-line Indian bus plate lines are ordered top-to-bottom regardless of raw order."""
    raw_items = [
        [[[15.0, 50.0], [85.0, 50.0], [85.0, 75.0], [15.0, 75.0]], "4290", 0.99],
        [[[18.0, 10.0], [82.0, 10.0], [82.0, 32.0], [18.0, 32.0]], "KL-15", 0.96],
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], "   ", 0.90],
    ]
    texts, confs = parse_rapidocr_output(raw_items)
    assert texts == ("KL-15", "4290")
    assert confs == pytest.approx((0.96, 0.99))


def test_recognize_plates_accepts_valid_indian_plate():
    """High-confidence valid Indian plate passes confidence filter and validation."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(100, 200, 220, 250), confidence=0.84, bus_index=0)

    mock_runner = lambda _img: (
        [[[[10.0, 10.0], [100.0, 10.0], [100.0, 40.0], [10.0, 40.0]], "KA 01-FA-1762", 0.96]],
        [0.05, 0.0, 0.02],
    )
    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=mock_runner)
    results = engine.recognize_plates(frame, [plate])

    assert len(results) == 1
    assert results[0].is_valid_plate is True
    assert results[0].normalized_text == "KA01FA1762"
    assert results[0].status == "valid"
    assert results[0].ocr_confidence == pytest.approx(0.96)


def test_recognize_plates_rejects_low_confidence_without_guessing():
    """Uncertain OCR below threshold is rejected cleanly instead of being guessed."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(100, 200, 220, 250), confidence=0.88, bus_index=0)

    mock_runner = lambda _img: (
        [
            [[[10.0, 10.0], [90.0, 10.0], [90.0, 35.0], [10.0, 35.0]], "OLIP", 0.60],
            [[[10.0, 40.0], [95.0, 40.0], [95.0, 70.0], [10.0, 70.0]], "C9098", 0.75],
        ],
        [0.05, 0.0, 0.02],
    )
    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=mock_runner)
    results = engine.recognize_plates(frame, [plate])

    assert len(results) == 1
    assert results[0].is_valid_plate is False
    assert results[0].status == "rejected_low_confidence"
    assert results[0].normalized_text == "OLIPC9098"


def test_recognize_plates_rejects_service_board_invalid_format():
    """High-confidence non-plate text (e.g. LIMITDSTOP) is rejected by Indian validation."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(100, 200, 220, 250), confidence=0.83, bus_index=0)

    mock_runner = lambda _img: (
        [[[[5.0, 5.0], [110.0, 5.0], [110.0, 40.0], [5.0, 40.0]], "LIMITDSTOP", 0.97]],
        [0.05, 0.0, 0.02],
    )
    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=mock_runner)
    results = engine.recognize_plates(frame, [plate])

    assert len(results) == 1
    assert results[0].is_valid_plate is False
    assert results[0].status == "rejected_invalid_format"


def test_recognize_plates_handles_unreadable_and_tiny_boxes():
    """Empty OCR results and tiny crops return unreadable status cleanly."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    tiny = PlateDetection(bbox=(10, 10, 11, 15), confidence=0.40, bus_index=0)
    normal = PlateDetection(bbox=(100, 200, 150, 240), confidence=0.45, bus_index=0)

    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=lambda _img: (None, None))
    results = engine.recognize_plates(frame, [tiny, normal])

    assert len(results) == 2
    assert all(not r.is_valid_plate and r.status == "unreadable" for r in results)


def test_recognize_plates_wraps_runner_exception_as_ocr_engine_error():
    """Unexpected OCR backend exceptions raise OcrEngineError instead of silently failing."""
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(20, 20, 120, 60), confidence=0.90, bus_index=0)

    def broken_runner(_img):
        raise RuntimeError("ONNX failure")

    engine = PlateOcrEngine(ocr_runner=broken_runner)
    with pytest.raises(OcrEngineError, match="OCR inference failed"):
        engine.recognize_plates(frame, [plate])


def test_draw_ocr_results_returns_annotated_copy():
    """Drawing OCR labels annotates a copy without mutating the source frame."""
    frame = np.zeros((300, 500, 3), dtype=np.uint8)
    results = [
        OcrResult(
            bbox=(50, 100, 200, 140),
            bus_index=0,
            detection_confidence=0.85,
            raw_text="KA 01-FA-1762",
            normalized_text="KA01FA1762",
            ocr_confidence=0.96,
            is_valid_plate=True,
            status="valid",
            reason="ok",
        ),
        OcrResult(
            bbox=(250, 100, 400, 140),
            bus_index=0,
            detection_confidence=0.83,
            raw_text="LIMITDSTOP",
            normalized_text="LIMITDSTOP",
            ocr_confidence=0.97,
            is_valid_plate=False,
            status="rejected_invalid_format",
            reason="invalid",
        ),
    ]
    annotated = draw_ocr_results(frame, results, confirmed_plates={"KA01FA1762"})
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros_like(frame))
    assert annotated.sum() > 0


def test_bbox_iou_and_plate_ocr_cache_skips_and_expires():
    """PlateOcrCache reuses confirmed stationary ROIs and expires by TTL or max_skips."""
    assert bbox_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert bbox_iou((0, 0, 100, 100), (200, 200, 300, 300)) == pytest.approx(0.0)

    now = [10.0]
    cache = PlateOcrCache(
        ttl_seconds=2.0, iou_threshold=0.55, max_skips=2, clock=lambda: now[0]
    )
    res = OcrResult(
        bbox=(100, 200, 220, 250),
        bus_index=0,
        detection_confidence=0.80,
        raw_text="KA 01-FA-1762",
        normalized_text="KA01FA1762",
        ocr_confidence=0.96,
        is_valid_plate=True,
        status="valid",
        reason="ok",
    )
    cache.store(res)

    # Unconfirmed plate -> miss
    det_near = PlateDetection(bbox=(102, 201, 222, 251), confidence=0.85, bus_index=0)
    assert cache.lookup(det_near, confirmed_plates=set()) is None

    # Disjoint ROI (e.g. another bus's plate) -> miss
    det_far = PlateDetection(bbox=(400, 200, 520, 250), confidence=0.88, bus_index=1)
    assert cache.lookup(det_far, confirmed_plates={"KA01FA1762"}) is None

    # Confirmed overlapping ROI -> hit up to max_skips=2, updating bbox and det conf
    hit1 = cache.lookup(det_near, confirmed_plates={"KA01FA1762"})
    assert hit1 is not None and hit1.normalized_text == "KA01FA1762"
    assert hit1.bbox == det_near.bbox and hit1.detection_confidence == pytest.approx(0.85)
    assert cache.lookup(det_near, confirmed_plates={"KA01FA1762"}) is not None

    # Third hit exceeds max_skips=2 -> forces fresh re-verification
    assert cache.lookup(det_near, confirmed_plates={"KA01FA1762"}) is None

    # Re-store and verify TTL expiration
    cache.store(res)
    now[0] = 12.1
    assert cache.lookup(det_near, confirmed_plates={"KA01FA1762"}) is None


def test_plate_ocr_cache_throttles_repeated_rejected_rois_when_enabled():
    """Repeated stationary non-plate ROIs can be short-term cached when cache_rejected=True."""
    now = [0.0]
    cache = PlateOcrCache(
        cache_rejected=True,
        rejected_ttl_seconds=1.0,
        max_rejected_skips=2,
        clock=lambda: now[0],
    )
    bad = OcrResult(
        bbox=(50, 50, 150, 90),
        bus_index=0,
        detection_confidence=0.80,
        raw_text="LIMITDSTOP",
        normalized_text="LIMITDSTOP",
        ocr_confidence=0.95,
        is_valid_plate=False,
        status="rejected_invalid_format",
        reason="invalid",
    )
    cache.store(bad)
    det = PlateDetection(bbox=(51, 50, 151, 90), confidence=0.81, bus_index=0)
    assert cache.lookup(det, confirmed_plates=set()) is not None
    assert cache.lookup(det, confirmed_plates=set()) is not None
    # Third lookup exceeds max_rejected_skips=2 -> forces fresh recheck
    assert cache.lookup(det, confirmed_plates=set()) is None


def test_build_alternative_ocr_preprocesses_produces_valid_variants():
    """Alternative preprocessing generates deskewed, sharpened, and contrast-enhanced crops."""
    crop = np.full((90, 110, 3), 200, dtype=np.uint8)
    variants = build_alternative_ocr_preprocesses(crop, min_width=220, padding=16)
    names = [name for name, _img in variants]
    assert names == ["aspect_deskew", "sharpened_up", "gray_contrast"]
    assert all(img.ndim == 3 and img.size > 0 for _name, img in variants)


def test_recognize_plate_retries_alternative_preprocessing_and_preserves_raw_text():
    """Initial failed OCR retries alternative preprocessing and preserves original raw text."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(100, 150, 220, 260), confidence=0.75, bus_index=0)

    responses = iter(
        [
            (
                [
                    [[[10.0, 10.0], [100.0, 10.0], [100.0, 35.0], [10.0, 35.0]], "KL-IS", 0.81],
                    [[[10.0, 45.0], [100.0, 45.0], [100.0, 75.0], [10.0, 75.0]], "429O", 0.90],
                ],
                [0.01],
            ),
            (
                [
                    [[[10.0, 10.0], [100.0, 10.0], [100.0, 35.0], [10.0, 35.0]], "KL-15", 0.88],
                    [[[10.0, 45.0], [100.0, 45.0], [100.0, 75.0], [10.0, 75.0]], "4290", 0.95],
                ],
                [0.01],
            ),
        ]
    )
    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=lambda _img: next(responses))
    res = engine.recognize_plate(frame, plate)

    assert res.is_valid_plate is True
    assert res.status == "valid"
    assert res.normalized_text == "KL154290"
    assert res.raw_text == "KL-IS 429O"
    assert res.initial_raw_text == "KL-IS 429O"


def test_recognize_plate_corroborates_visually_similar_chars_across_passes():
    """Two-line plate ambiguity resolves only when independent passes corroborate chars."""
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    plate = PlateDetection(bbox=(100, 150, 220, 260), confidence=0.75, bus_index=0)

    responses = iter(
        [
            (
                [
                    [[[10.0, 10.0], [100.0, 10.0], [100.0, 35.0], [10.0, 35.0]], "KA 0I", 0.84],
                    [[[10.0, 45.0], [100.0, 45.0], [100.0, 75.0], [10.0, 75.0]], "FA1782", 0.91],
                ],
                [0.01],
            ),
            (
                [
                    [[[10.0, 10.0], [100.0, 10.0], [100.0, 35.0], [10.0, 35.0]], "KA 01", 0.86],
                    [[[10.0, 45.0], [100.0, 45.0], [100.0, 75.0], [10.0, 75.0]], "FA17B2", 0.90],
                ],
                [0.01],
            ),
        ]
    )
    engine = PlateOcrEngine(confidence_threshold=0.70, ocr_runner=lambda _img: next(responses))
    res = engine.recognize_plate(frame, plate)

    assert res.is_valid_plate is True
    assert res.normalized_text == "KA01FA1782"
    assert res.raw_text == "KA 0I FA1782"
