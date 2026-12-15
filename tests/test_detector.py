"""Automated unit tests for Phase 2 YOLOv8n bus detector (model mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.detector import (
    BusDetection,
    BusDetector,
    ModelNotFoundError,
    draw_bus_detections,
)


def _make_box(xyxy, conf: float, cls_id: int):
    """Build a minimal object matching Ultralytics box tensor indexing."""
    return SimpleNamespace(
        xyxy=[np.array(xyxy, dtype=float)],
        conf=[np.array(conf, dtype=float)],
        cls=[np.array(cls_id, dtype=float)],
    )


def test_missing_weights_raises_model_not_found(tmp_path):
    """Missing local weights must raise ModelNotFoundError without silent download."""
    detector = BusDetector(model_path=tmp_path / "missing.pt")
    with pytest.raises(ModelNotFoundError, match="weights not found"):
        detector.load()


def test_invalid_confidence_threshold_raises(tmp_path):
    """Confidence threshold outside (0, 1] raises ValueError."""
    with pytest.raises(ValueError, match="confidence_threshold"):
        BusDetector(model_path=tmp_path / "yolov8n.pt", confidence_threshold=0.0)


def test_detect_filters_only_bus_class_and_supports_multiple_buses(tmp_path):
    """Detector keeps multiple buses above threshold and ignores unrelated classes."""
    mock_model = MagicMock()
    mock_result = SimpleNamespace(
        boxes=[
            _make_box([10.2, 20.8, 120.4, 200.1], conf=0.88, cls_id=5),  # bus
            _make_box([150.0, 30.0, 290.0, 210.0], conf=0.72, cls_id=5),  # second bus
            _make_box([5.0, 5.0, 40.0, 50.0], conf=0.95, cls_id=2),       # car (ignored)
            _make_box([200.0, 40.0, 250.0, 90.0], conf=0.30, cls_id=5),  # low conf (ignored)
        ],
        names={5: "bus", 2: "car"},
    )
    mock_model.predict.return_value = [mock_result]

    detector = BusDetector(
        model_path=tmp_path / "yolov8n.pt",
        confidence_threshold=0.45,
        device="cpu",
        imgsz=640,
        model=mock_model,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    mock_model.predict.assert_called_once_with(
        source=frame,
        conf=0.45,
        classes=[5],
        device="cpu",
        imgsz=640,
        verbose=False,
    )
    assert len(detections) == 2
    assert detections[0].bbox == (10, 21, 120, 200)
    assert detections[0].confidence == pytest.approx(0.88)
    assert detections[1].bbox == (150, 30, 290, 210)


def test_detect_clamps_boxes_to_frame_bounds(tmp_path):
    """Out-of-bounds coordinates are clamped cleanly inside frame dimensions."""
    mock_model = MagicMock()
    mock_model.predict.return_value = [
        SimpleNamespace(
            boxes=[_make_box([-15.0, -5.0, 400.0, 300.0], conf=0.91, cls_id=5)],
            names={5: "bus"},
        )
    ]
    detector = BusDetector(model_path=tmp_path / "yolov8n.pt", model=mock_model)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 1
    assert detections[0].bbox == (0, 0, 199, 99)


def test_detect_empty_frame_raises(tmp_path):
    """Empty frame input raises ValueError."""
    detector = BusDetector(model_path=tmp_path / "yolov8n.pt", model=MagicMock())
    with pytest.raises(ValueError, match="non-empty"):
        detector.detect(np.array([], dtype=np.uint8))


def test_draw_bus_detections_returns_annotated_copy():
    """Drawing detections does not mutate the original frame and modifies the output."""
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    detections = [BusDetection(bbox=(20, 30, 150, 100), confidence=0.85, class_id=5)]

    annotated = draw_bus_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros_like(frame))
    assert annotated.sum() > 0


def test_detect_downscales_oversized_frames_and_scales_boxes_back(tmp_path):
    """Frames wider than 1280px are downscaled for YOLOv8n and boxes map back cleanly."""
    mock_model = MagicMock()
    # Input is 2560x1280 -> downscaled to 1280x640 (scale_back = 2.0)
    mock_model.predict.return_value = [
        SimpleNamespace(
            boxes=[_make_box([100.0, 50.0, 500.0, 400.0], conf=0.92, cls_id=5)],
            names={5: "bus"},
        )
    ]
    detector = BusDetector(model_path=tmp_path / "yolov8n.pt", model=mock_model)
    large_frame = np.zeros((1280, 2560, 3), dtype=np.uint8)
    detections = detector.detect(large_frame)

    called_source = mock_model.predict.call_args.kwargs["source"]
    assert called_source.shape == (640, 1280, 3)
    assert len(detections) == 1
    assert detections[0].bbox == (200, 100, 1000, 800)
