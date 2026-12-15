"""Automated unit and Streamlit AppTest tests for Phase 7 dashboard."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.dashboard_utils import (
    analyze_frame_with_pipeline,
    build_analytics_data,
    classify_source_origin,
    compute_overview_metrics,
    records_to_csv_bytes,
)
from src.database import DetectionDatabase, DetectionRecord
from src.detector import BusDetection
from src.duplicate_filter import DuplicateDetectionFilter
from src.ocr_engine import OcrResult, PlateOcrCache
from src.performance import PerformanceMonitor
from src.plate_detector import PlateDetection
from src.validator import PlateConfirmationTracker


def test_classify_source_origin_distinguishes_live_and_uploaded():
    """Live camera, USB, IP stream, uploaded media, and CLI samples are clearly separated."""
    assert classify_source_origin("0") == "Live Camera"
    assert classify_source_origin("live:0") == "Live Camera"
    assert classify_source_origin("usb:1") == "Live Camera"
    assert classify_source_origin("ip:rtsp://***:***@192.168.1.10/stream") == "Live Camera"
    assert classify_source_origin("rtsp://192.168.1.10/stream") == "Live Camera"
    assert classify_source_origin("upload:bmtc.jpg") == "Uploaded Media"
    assert classify_source_origin("file:london_bus_sample.webm") == "CLI / Sample Media"
    assert classify_source_origin("data/indian_bus_bmtc_2014.jpg") == "CLI / Sample Media"


def test_compute_overview_metrics_empty_and_populated():
    """Overview metrics compute real counts/averages and avoid fake empty values."""
    empty = compute_overview_metrics([], today_str="2026-12-15")
    assert empty.total_detections == 0
    assert empty.unique_buses == 0
    assert empty.todays_detections == 0
    assert empty.avg_ocr_confidence is None

    records = [
        DetectionRecord(
            id=1,
            registration_number="KA01FA1762",
            raw_text="KA 01-FA-1762",
            detected_date="2026-12-15",
            detected_time="10:00:00",
            detected_at="2026-12-15 10:00:00",
            source="live:0",
            bus_confidence=0.95,
            plate_confidence=0.79,
            ocr_confidence=0.96,
            status="confirmed",
        ),
        DetectionRecord(
            id=2,
            registration_number="KA01FA1762",
            raw_text="KA01FA1762",
            detected_date="2026-12-14",
            detected_time="09:00:00",
            detected_at="2026-12-14 09:00:00",
            source="upload:bus.jpg",
            bus_confidence=0.90,
            plate_confidence=0.80,
            ocr_confidence=0.94,
            status="confirmed",
        ),
        DetectionRecord(
            id=3,
            registration_number="KL154290",
            raw_text="KL-15 4290",
            detected_date="2026-12-15",
            detected_time="11:00:00",
            detected_at="2026-12-15 11:00:00",
            source="upload:ksrtc.jpg",
            bus_confidence=0.82,
            plate_confidence=0.86,
            ocr_confidence=0.98,
            status="confirmed",
        ),
    ]

    metrics = compute_overview_metrics(records, today_str="2026-12-15")
    assert metrics.total_detections == 3
    assert metrics.unique_buses == 2
    assert metrics.todays_detections == 2
    assert metrics.avg_ocr_confidence == pytest.approx(0.96)
    assert metrics.live_detections == 1
    assert metrics.uploaded_detections == 2

    analytics = build_analytics_data(records)
    assert analytics["detections_by_date"] == [
        {"Date": "2026-12-14", "Detections": 1},
        {"Date": "2026-12-15", "Detections": 2},
    ]
    assert analytics["top_buses"][0]["Registration"] == "KA01FA1762"
    assert analytics["top_buses"][0]["Detections"] == 2

    csv_text = records_to_csv_bytes(records).decode("utf-8")
    assert "registration_number" in csv_text
    assert "Uploaded Media" in csv_text
    assert "Live Camera" in csv_text


def test_analyze_frame_with_pipeline_integrates_all_backend_modules(tmp_path):
    """Pipeline helper coordinates mocked detectors, OCR, cooldown, audio, and SQLite."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    bus_det = MagicMock()
    bus_det.detect.return_value = [
        BusDetection(bbox=(50, 40, 400, 300), confidence=0.94, class_id=5)
    ]
    plate_det = MagicMock()
    plate_det.detect_in_buses.return_value = [
        PlateDetection(bbox=(150, 220, 260, 260), confidence=0.85, bus_index=0)
    ]
    ocr_eng = MagicMock()
    ocr_eng.recognize_plate.return_value = OcrResult(
        bbox=(150, 220, 260, 260),
        bus_index=0,
        detection_confidence=0.85,
        raw_text="KA 01-FA-1762",
        normalized_text="KA01FA1762",
        ocr_confidence=0.96,
        is_valid_plate=True,
        status="valid",
        reason="ok",
    )

    announcer = MagicMock()
    db = DetectionDatabase(tmp_path / "dash_test.db")
    tracker = PlateConfirmationTracker(required_confirmations=1, window_size=1)
    dedup = DuplicateDetectionFilter(cooldown_seconds=30.0)
    monitor = PerformanceMonitor()

    res1 = analyze_frame_with_pipeline(
        frame=frame,
        bus_detector=bus_det,
        plate_detector=plate_det,
        ocr_engine=ocr_eng,
        tracker=tracker,
        monitor=monitor,
        source_label="upload:test.jpg",
        dedup_filter=dedup,
        announcer=announcer,
        database=db,
        cooldown_seconds=30.0,
        is_single_image=True,
        audio_status="ON",
    )
    assert res1.newly_accepted_plates == ["KA01FA1762"]
    assert len(res1.saved_record_ids) == 1
    announcer.enqueue_plate.assert_called_once_with("KA01FA1762")
    assert db.count_detections() == 1

    # Second immediate call is suppressed by cooldown without duplicate DB/audio calls
    res2 = analyze_frame_with_pipeline(
        frame=frame,
        bus_detector=bus_det,
        plate_detector=plate_det,
        ocr_engine=ocr_eng,
        tracker=tracker,
        monitor=monitor,
        source_label="upload:test.jpg",
        dedup_filter=dedup,
        announcer=announcer,
        database=db,
        cooldown_seconds=30.0,
        is_single_image=True,
        audio_status="ON",
    )
    assert res2.newly_accepted_plates == []
    assert res2.saved_record_ids == []
    assert db.count_detections() == 1


def test_analyze_frame_with_ocr_cache_skips_redundant_ocr(tmp_path):
    """Cached overlapping plate skips repeated OCR calls after confirmation."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    bus_det = MagicMock()
    bus_det.detect.return_value = [
        BusDetection(bbox=(50, 40, 400, 300), confidence=0.94, class_id=5)
    ]
    plate_det = MagicMock()
    plate_det.detect_in_buses.return_value = [
        PlateDetection(bbox=(150, 220, 260, 260), confidence=0.85, bus_index=0)
    ]
    ocr_eng = MagicMock()
    ocr_eng.recognize_plate.return_value = OcrResult(
        bbox=(150, 220, 260, 260),
        bus_index=0,
        detection_confidence=0.85,
        raw_text="KA 01-FA-1762",
        normalized_text="KA01FA1762",
        ocr_confidence=0.96,
        is_valid_plate=True,
        status="valid",
        reason="ok",
    )

    tracker = PlateConfirmationTracker(required_confirmations=2, window_size=3)
    monitor = PerformanceMonitor()
    ocr_cache = PlateOcrCache(ttl_seconds=5.0, max_skips=4)
    confirmed_history: set[str] = set()

    # Frame 1 & 2 run OCR to reach 2-frame confirmation
    for _ in range(2):
        analyze_frame_with_pipeline(
            frame,
            bus_det,
            plate_det,
            ocr_eng,
            tracker,
            monitor,
            "live:0",
            ocr_cache=ocr_cache,
            confirmed_history=confirmed_history,
        )
    assert ocr_eng.recognize_plate.call_count == 2
    assert "KA01FA1762" in confirmed_history

    # Frame 3 & 4 hit PlateOcrCache without invoking ocr_eng.recognize_plate
    for _ in range(2):
        res = analyze_frame_with_pipeline(
            frame,
            bus_det,
            plate_det,
            ocr_eng,
            tracker,
            monitor,
            "live:0",
            ocr_cache=ocr_cache,
            confirmed_history=confirmed_history,
        )
        assert res.confirmed_plates == {"KA01FA1762"}
    assert ocr_eng.recognize_plate.call_count == 2


def test_streamlit_app_renders_all_navigation_pages_cleanly(tmp_path, monkeypatch):
    """Streamlit AppTest renders every sidebar page against an isolated DB without errors."""
    from streamlit.testing.v1 import AppTest

    iso_db = tmp_path / "ui_test.db"
    db = DetectionDatabase(iso_db)
    db.record_detection(
        registration_number="KA01FA1762",
        raw_text="KA 01-FA-1762",
        source="live:0",
        bus_confidence=0.95,
        plate_confidence=0.79,
        ocr_confidence=0.96,
        detected_at=datetime(2026, 12, 15, 20, 0, 0),
    )
    monkeypatch.setenv("DB_PATH", str(iso_db))

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_file, default_timeout=15)
    at.run()
    assert not at.exception

    for page_name in [
        "Live Detection",
        "Upload Media",
        "Detection History",
        "Analytics & Performance",
        "About & Workflow",
        "Overview",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception

    # Verify Live Detection blocks an un-authorized IP stream cleanly without crashing
    at.sidebar.radio[0].set_value("Live Detection").run()
    at.selectbox[0].set_value("Authorized IP Stream (RTSP / HTTP)").run()
    at.text_input[0].set_value("rtsp://192.168.1.50/stream1").run()
    start_btn = [b for b in at.button if b.label == "Start Detection"][0]
    start_btn.click().run()
    assert not at.exception
    assert any("authorization" in err.value.lower() for err in at.error)
