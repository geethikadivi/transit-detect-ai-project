"""Automated unit tests for genuine performance metrics tracking."""

import numpy as np
import pytest

from src.performance import PerformanceMonitor, draw_performance_overlay


def test_performance_monitor_initial_snapshot():
    """Initial snapshot reports zeros with no fabricated metrics."""
    monitor = PerformanceMonitor(window_size=10)
    snap = monitor.snapshot()
    assert snap.frames_processed == 0
    assert snap.inferences_run == 0
    assert snap.display_fps == 0.0
    assert snap.inference_fps == 0.0
    assert snap.avg_inference_ms == 0.0


def test_performance_monitor_calculates_real_fps_and_latency():
    """Monitor computes display FPS and average inference latency from real samples."""
    monitor = PerformanceMonitor(window_size=5)
    monitor.record_frame(now=1.00)
    monitor.record_frame(now=1.10)  # 0.1s -> 10 FPS
    monitor.record_frame(now=1.20)  # 0.1s -> 10 FPS
    monitor.record_inference_ms(40.0)
    monitor.record_inference_ms(60.0)  # avg 50 ms -> 20 inference FPS
    monitor.record_plate_inference_ms(20.0)
    monitor.record_plate_inference_ms(30.0)  # avg 25 ms -> 40 plate inference FPS
    monitor.record_ocr_inference_ms(100.0)
    monitor.record_ocr_inference_ms(300.0)  # avg 200 ms -> 5 OCR inference FPS

    snap = monitor.snapshot()
    assert snap.frames_processed == 3
    assert snap.inferences_run == 2
    assert snap.plate_inferences_run == 2
    assert snap.ocr_inferences_run == 2
    assert snap.display_fps == pytest.approx(10.0)
    assert snap.last_inference_ms == pytest.approx(60.0)
    assert snap.avg_inference_ms == pytest.approx(50.0)
    assert snap.inference_fps == pytest.approx(20.0)
    assert snap.last_plate_inference_ms == pytest.approx(30.0)
    assert snap.avg_plate_inference_ms == pytest.approx(25.0)
    assert snap.plate_inference_fps == pytest.approx(40.0)
    assert snap.last_ocr_inference_ms == pytest.approx(300.0)
    assert snap.avg_ocr_inference_ms == pytest.approx(200.0)
    assert snap.ocr_inference_fps == pytest.approx(5.0)


def test_draw_performance_overlay_updates_frame():
    """Overlay renders text onto frame without errors for Phase 2 and Phase 3."""
    monitor = PerformanceMonitor()
    monitor.record_inference_ms(25.0)
    monitor.record_plate_inference_ms(12.5)
    frame = np.zeros((160, 560, 3), dtype=np.uint8)
    out_p2 = draw_performance_overlay(frame.copy(), monitor.snapshot(), bus_count=2)
    out_p3 = draw_performance_overlay(
        frame.copy(), monitor.snapshot(), bus_count=2, plate_count=1
    )
    assert out_p2.shape == frame.shape
    assert out_p3.shape == frame.shape
    assert out_p3.sum() > out_p2.sum() > 0


def test_draw_performance_overlay_handles_zero_plates_and_high_res():
    """Overlay handles undetected plates gracefully and scales on high-res frames."""
    monitor = PerformanceMonitor()
    monitor.record_inference_ms(30.0)
    monitor.record_plate_inference_ms(15.0)
    snap = monitor.snapshot()

    frame_hd = np.zeros((160, 600, 3), dtype=np.uint8)
    out_none = draw_performance_overlay(frame_hd, snap, bus_count=1, plate_count=0)
    assert out_none.shape == frame_hd.shape
    assert out_none.sum() > 0

    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    out_4k = draw_performance_overlay(frame_4k, snap, bus_count=1, plate_count=1)
    assert out_4k.shape == frame_4k.shape
    assert out_4k.sum() > 0
