"""Automated unit tests for Phase 3 ONNX number plate detector (session mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.detector import BusDetection
from src.plate_detector import (
    PlateDetection,
    PlateDetector,
    PlateModelNotFoundError,
    draw_plate_detections,
    nms_plate_detections,
    parse_plate_predictions,
    preprocess_plate_roi,
)


def _make_mock_session(outputs_by_call=None, input_size: int = 384):
    """Build a minimal mock ONNX Runtime InferenceSession."""
    session = MagicMock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="images", shape=[1, 3, input_size, input_size])
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="output0")]
    if outputs_by_call is not None:
        session.run.side_effect = outputs_by_call
    else:
        session.run.return_value = [np.empty((0, 7), dtype=np.float32)]
    return session


def test_missing_plate_weights_raises_model_not_found(tmp_path):
    """Missing local ONNX weights must raise PlateModelNotFoundError without download."""
    detector = PlateDetector(model_path=tmp_path / "missing.onnx")
    with pytest.raises(PlateModelNotFoundError, match="weights not found"):
        detector.load()


def test_invalid_plate_detector_params_raise(tmp_path):
    """Invalid threshold or input size raises ValueError."""
    with pytest.raises(ValueError, match="confidence_threshold"):
        PlateDetector(model_path=tmp_path / "plate.onnx", confidence_threshold=0.0)
    with pytest.raises(ValueError, match="input_size"):
        PlateDetector(model_path=tmp_path / "plate.onnx", input_size=0)


def test_preprocess_plate_roi_produces_nchw_float32_tensor():
    """Preprocessing returns normalized NCHW float32 tensor with expected shape."""
    roi = np.full((192, 384, 3), 255, dtype=np.uint8)
    tensor, ratio, padding = preprocess_plate_roi(roi, input_size=384)

    assert tensor.shape == (1, 3, 384, 384)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert ratio == pytest.approx((1.0, 1.0))
    assert padding == pytest.approx((0.0, 96.0))


def test_detect_in_buses_maps_roi_coordinates_back_to_original_frame(tmp_path):
    """Plate coordinates in letterboxed 384x384 space map back to exact frame coords."""
    # Frame: 720x1280; bus ROI: (100, 200) -> (484, 584) which is exact 384x384 (ratio=1, pad=0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    buses = [BusDetection(bbox=(100, 200, 484, 584), confidence=0.92, class_id=5)]

    # Plate inside ROI at (50, 300, 170, 340) -> in frame: (150, 500, 270, 540)
    raw_pred = np.array(
        [
            [0.0, 50.0, 300.0, 170.0, 340.0, 0.0, 0.87],
            [0.0, 10.0, 10.0, 60.0, 30.0, 0.0, 0.15],  # below 0.25 threshold (ignored)
        ],
        dtype=np.float32,
    )
    mock_session = _make_mock_session(outputs_by_call=[[raw_pred]])

    detector = PlateDetector(
        model_path=tmp_path / "plate.onnx",
        confidence_threshold=0.25,
        session=mock_session,
    )
    plates = detector.detect_in_buses(frame, buses)

    assert len(plates) == 1
    assert plates[0].bbox == (150, 500, 270, 540)
    assert plates[0].confidence == pytest.approx(0.87)
    assert plates[0].bus_index == 0


def test_detect_in_buses_supports_multiple_buses_and_multiple_plates(tmp_path):
    """Multiple buses and multiple plates per bus are mapped and indexed properly."""
    frame = np.zeros((800, 1400, 3), dtype=np.uint8)
    buses = [
        BusDetection(bbox=(50, 100, 434, 484), confidence=0.90, class_id=5),   # 384x384
        BusDetection(bbox=(600, 120, 984, 504), confidence=0.85, class_id=5),  # 384x384
    ]
    bus0_preds = np.array(
        [
            [0.0, 20.0, 250.0, 120.0, 290.0, 0.0, 0.81],
            [0.0, 200.0, 260.0, 300.0, 300.0, 0.0, 0.64],
        ],
        dtype=np.float32,
    )
    bus1_preds = np.array(
        [[0.0, 100.0, 300.0, 220.0, 345.0, 0.0, 0.76]],
        dtype=np.float32,
    )
    mock_session = _make_mock_session(outputs_by_call=[[bus0_preds], [bus1_preds]])

    detector = PlateDetector(
        model_path=tmp_path / "plate.onnx",
        confidence_threshold=0.25,
        session=mock_session,
    )
    plates = detector.detect_in_buses(frame, buses)

    assert mock_session.run.call_count == 2
    assert len(plates) == 3
    assert plates[0].bus_index == 0 and plates[0].bbox == (70, 350, 170, 390)
    assert plates[1].bus_index == 0 and plates[1].bbox == (250, 360, 350, 400)
    assert plates[2].bus_index == 1 and plates[2].bbox == (700, 420, 820, 465)


def test_detect_in_buses_handles_no_buses_tiny_crops_and_no_plates(tmp_path):
    """Missing buses, tiny/degenerate bus crops, and empty predictions fail safely."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_session = _make_mock_session()
    detector = PlateDetector(model_path=tmp_path / "plate.onnx", session=mock_session)

    # No buses -> no plate inference calls
    assert detector.detect_in_buses(frame, []) == []
    mock_session.run.assert_not_called()

    # Degenerate 1px bus + normal bus with 0 plates detected -> returns []
    buses = [
        BusDetection(bbox=(10, 10, 11, 50), confidence=0.50, class_id=5),
        BusDetection(bbox=(100, 100, 300, 300), confidence=0.88, class_id=5),
    ]
    assert detector.detect_in_buses(frame, buses) == []
    assert mock_session.run.call_count == 1


def test_draw_plate_detections_returns_annotated_copy():
    """Drawing plate boxes does not mutate original frame and draws visual labels."""
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    plates = [PlateDetection(bbox=(80, 120, 190, 155), confidence=0.79, bus_index=0)]

    annotated = draw_plate_detections(frame, plates)
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros_like(frame))
    assert annotated.sum() > 0


def test_parse_plate_predictions_skips_non_finite_rows():
    """Malformed NaN/inf prediction rows are ignored safely without raising."""
    raw = np.array(
        [
            [0.0, np.nan, 10.0, 50.0, 40.0, 0.0, 0.90],
            [0.0, 10.0, 10.0, np.inf, 40.0, 0.0, 0.85],
            [0.0, 20.0, 30.0, 120.0, 70.0, 0.0, 0.82],
        ],
        dtype=np.float32,
    )
    plates = parse_plate_predictions(
        predictions=raw,
        roi_shape=(384, 384),
        ratio=(1.0, 1.0),
        padding=(0.0, 0.0),
        confidence_threshold=0.25,
    )
    assert len(plates) == 1
    assert plates[0].bbox == (20, 30, 120, 70)
    assert plates[0].confidence == pytest.approx(0.82)


def test_nms_plate_detections_deduplicates_overlapping_boxes():
    """Overlapping multi-scale detections collapse to the highest-confidence box."""
    dets = [
        PlateDetection(bbox=(100, 100, 220, 180), confidence=0.45, bus_index=0),
        PlateDetection(bbox=(102, 102, 222, 182), confidence=0.78, bus_index=0),
        PlateDetection(bbox=(400, 100, 520, 180), confidence=0.61, bus_index=0),
    ]
    kept = nms_plate_detections(dets, iou_threshold=0.40)
    assert len(kept) == 2
    assert kept[0].confidence == pytest.approx(0.78)
    assert kept[1].bbox == (400, 100, 520, 180)


def test_detect_in_buses_runs_multiscale_and_yellow_fallback_when_primary_empty(tmp_path):
    """Large bus crops trigger tiled and yellow fallback when primary detection finds zero plates."""
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    # Paint a bright yellow commercial plate patch inside the lower-right bus region.
    frame[700:790, 1180:1300] = (0, 215, 255)  # BGR yellow
    buses = [BusDetection(bbox=(100, 100, 1500, 900), confidence=0.91, class_id=5)]

    calls = []

    def side_effect(_outputs, feed):
        calls.append(feed["images"].shape)
        # Call 1 is the primary full-bus pass (return empty to trigger fallback).
        if len(calls) == 1:
            return [np.empty((0, 7), dtype=np.float32)]
        # Call 2 is the first 4x1 tile; return a box inside that tile.
        if len(calls) == 2:
            return [np.array([[0.0, 40.0, 100.0, 160.0, 180.0, 0.0, 0.72]], dtype=np.float32)]
        return [np.empty((0, 7), dtype=np.float32)]

    mock_session = _make_mock_session(outputs_by_call=side_effect)
    detector = PlateDetector(
        model_path=tmp_path / "plate.onnx",
        confidence_threshold=0.25,
        enable_fallback=True,
        session=mock_session,
    )
    plates = detector.detect_in_buses(frame, buses)

    assert len(calls) > 1
    assert len(plates) == 1
    assert plates[0].confidence == pytest.approx(0.72)
    x1, y1, x2, y2 = plates[0].bbox
    assert 0 <= x1 < x2 <= 1600 and 0 <= y1 < y2 <= 1000


def test_detect_in_buses_respects_enable_fallback_false(tmp_path):
    """Disabling fallback runs only a single primary inference per bus."""
    frame = np.zeros((1000, 1600, 3), dtype=np.uint8)
    buses = [BusDetection(bbox=(100, 100, 1500, 900), confidence=0.91, class_id=5)]
    mock_session = _make_mock_session()

    detector = PlateDetector(
        model_path=tmp_path / "plate.onnx",
        enable_fallback=False,
        session=mock_session,
    )
    assert detector.detect_in_buses(frame, buses) == []
    assert mock_session.run.call_count == 1
