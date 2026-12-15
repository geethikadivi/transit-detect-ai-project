"""Genuine runtime performance metrics tracker (FPS and stage latencies)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class PerformanceSnapshot:
    """Measured runtime performance metrics without fabricated defaults."""

    frames_processed: int
    inferences_run: int
    display_fps: float
    inference_fps: float
    last_inference_ms: float
    avg_inference_ms: float
    plate_inferences_run: int = 0
    plate_inference_fps: float = 0.0
    last_plate_inference_ms: float = 0.0
    avg_plate_inference_ms: float = 0.0
    ocr_inferences_run: int = 0
    ocr_inference_fps: float = 0.0
    last_ocr_inference_ms: float = 0.0
    avg_ocr_inference_ms: float = 0.0


class PerformanceMonitor:
    """Tracks actual frame display FPS and AI inference latency over a rolling window."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._inference_ms: deque[float] = deque(maxlen=window_size)
        self._plate_inference_ms: deque[float] = deque(maxlen=window_size)
        self._ocr_inference_ms: deque[float] = deque(maxlen=window_size)
        self._last_frame_ts: float | None = None
        self._frames_processed = 0
        self._inferences_run = 0
        self._plate_inferences_run = 0
        self._ocr_inferences_run = 0

    def record_frame(self, now: float | None = None) -> None:
        """Record completion of one displayed/processed video frame."""
        ts = time.perf_counter() if now is None else now
        if self._last_frame_ts is not None:
            delta = ts - self._last_frame_ts
            if delta > 0:
                self._frame_times.append(delta)
        self._last_frame_ts = ts
        self._frames_processed += 1

    def record_inference_ms(self, elapsed_ms: float) -> None:
        """Record actual bus detection inference duration in milliseconds."""
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms must be non-negative.")
        self._inference_ms.append(elapsed_ms)
        self._inferences_run += 1

    def record_plate_inference_ms(self, elapsed_ms: float) -> None:
        """Record actual plate detection inference duration in milliseconds."""
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms must be non-negative.")
        self._plate_inference_ms.append(elapsed_ms)
        self._plate_inferences_run += 1

    def record_ocr_inference_ms(self, elapsed_ms: float) -> None:
        """Record actual OCR inference duration in milliseconds."""
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms must be non-negative.")
        self._ocr_inference_ms.append(elapsed_ms)
        self._ocr_inferences_run += 1

    def snapshot(self) -> PerformanceSnapshot:
        """Return current measured FPS and latency statistics."""
        display_fps = 0.0
        if self._frame_times:
            avg_frame_sec = sum(self._frame_times) / len(self._frame_times)
            if avg_frame_sec > 0:
                display_fps = 1.0 / avg_frame_sec

        last_ms = self._inference_ms[-1] if self._inference_ms else 0.0
        avg_ms = (
            sum(self._inference_ms) / len(self._inference_ms)
            if self._inference_ms
            else 0.0
        )
        inference_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

        last_plate_ms = (
            self._plate_inference_ms[-1] if self._plate_inference_ms else 0.0
        )
        avg_plate_ms = (
            sum(self._plate_inference_ms) / len(self._plate_inference_ms)
            if self._plate_inference_ms
            else 0.0
        )
        plate_inference_fps = (1000.0 / avg_plate_ms) if avg_plate_ms > 0 else 0.0

        last_ocr_ms = self._ocr_inference_ms[-1] if self._ocr_inference_ms else 0.0
        avg_ocr_ms = (
            sum(self._ocr_inference_ms) / len(self._ocr_inference_ms)
            if self._ocr_inference_ms
            else 0.0
        )
        ocr_inference_fps = (1000.0 / avg_ocr_ms) if avg_ocr_ms > 0 else 0.0

        return PerformanceSnapshot(
            frames_processed=self._frames_processed,
            inferences_run=self._inferences_run,
            display_fps=display_fps,
            inference_fps=inference_fps,
            last_inference_ms=last_ms,
            avg_inference_ms=avg_ms,
            plate_inferences_run=self._plate_inferences_run,
            plate_inference_fps=plate_inference_fps,
            last_plate_inference_ms=last_plate_ms,
            avg_plate_inference_ms=avg_plate_ms,
            ocr_inferences_run=self._ocr_inferences_run,
            ocr_inference_fps=ocr_inference_fps,
            last_ocr_inference_ms=last_ocr_ms,
            avg_ocr_inference_ms=avg_ocr_ms,
        )


def draw_performance_overlay(
    frame: np.ndarray,
    snapshot: PerformanceSnapshot,
    bus_count: int,
    plate_count: int | None = None,
    valid_plates: list[str] | tuple[str, ...] | None = None,
    audio_status: str | None = None,
) -> np.ndarray:
    """Overlay measured display FPS, inference FPS, latency, and detection counts."""
    frame_h, frame_w = frame.shape[:2]
    scale = max(1.0, frame_w / 1280.0)
    font_scale = 0.55 * scale
    font_thickness = max(1, int(round(scale)))
    line_step = int(round(22 * scale))
    margin = int(round(8 * scale))
    text_x = int(round(16 * scale))
    text_y_start = int(round(28 * scale))

    lines = [
        f"Display FPS: {snapshot.display_fps:.1f} | Bus FPS: {snapshot.inference_fps:.1f}",
        f"Bus Inference: {snapshot.last_inference_ms:.1f} ms (avg {snapshot.avg_inference_ms:.1f} ms)",
    ]
    if plate_count is None:
        lines.append(f"Buses in frame: {bus_count}")
        box_bottom = min(frame_h - 1, int(round(82 * scale)))
        box_right = min(frame_w - 1, int(round(430 * scale)))
    else:
        plate_status = (
            "0 (none/unclear)" if (bus_count > 0 and plate_count == 0) else str(plate_count)
        )
        lines.append(
            f"Plate Inference: {snapshot.last_plate_inference_ms:.1f} ms "
            f"(avg {snapshot.avg_plate_inference_ms:.1f} ms | {snapshot.plate_inference_fps:.1f} FPS)"
        )
        lines.append(f"Buses in frame: {bus_count} | Plates in frame: {plate_status}")
        if valid_plates is not None:
            lines.append(
                f"OCR Inference: {snapshot.last_ocr_inference_ms:.1f} ms "
                f"(avg {snapshot.avg_ocr_inference_ms:.1f} ms)"
            )
            plate_summary = ", ".join(valid_plates) if valid_plates else "None validated"
            lines.append(f"Validated Plates: {plate_summary}")
            if audio_status is not None:
                lines.append(f"Audio: {audio_status}")
                box_bottom = min(frame_h - 1, int(round(170 * scale)))
            else:
                box_bottom = min(frame_h - 1, int(round(148 * scale)))
            box_right = min(frame_w - 1, int(round(620 * scale)))
        else:
            box_bottom = min(frame_h - 1, int(round(104 * scale)))
            box_right = min(frame_w - 1, int(round(580 * scale)))

    overlay = frame.copy()
    cv2.rectangle(overlay, (margin, margin), (box_right, box_bottom), (45, 25, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    y = text_y_start
    for line in lines:
        cv2.putText(
            frame,
            line,
            (text_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )
        y += line_step
    return frame
