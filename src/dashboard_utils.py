"""Reusable analytics, formatting, and pipeline helpers for the Streamlit dashboard."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import io
import time
from typing import Any, Sequence

import numpy as np

from src.audio import AudioAnnouncer
from src.camera import redact_source_credentials
from src.database import DatabaseError, DetectionDatabase, DetectionRecord
from src.detector import BusDetection, BusDetector, draw_bus_detections
from src.duplicate_filter import DuplicateDetectionFilter
from src.ocr_engine import OcrResult, PlateOcrCache, PlateOcrEngine, draw_ocr_results
from src.performance import PerformanceMonitor, PerformanceSnapshot, draw_performance_overlay
from src.plate_detector import PlateDetection, PlateDetector, draw_plate_detections
from src.validator import PlateConfirmationTracker


@dataclass(frozen=True)
class OverviewMetrics:
    """Genuine summary KPIs computed strictly from persisted SQLite records."""

    total_detections: int
    unique_buses: int
    todays_detections: int
    avg_ocr_confidence: float | None
    live_detections: int
    uploaded_detections: int


@dataclass(frozen=True)
class FrameAnalysisResult:
    """Output of running one frame through the Phase 2-6 pipeline."""

    annotated_bgr: np.ndarray
    buses: list[BusDetection]
    plates: list[PlateDetection]
    ocr_results: list[OcrResult]
    confirmed_plates: set[str]
    newly_accepted_plates: list[str]
    saved_record_ids: list[int]
    snapshot: PerformanceSnapshot


def classify_source_origin(source: str) -> str:
    """Distinguish live camera/USB/IP streams from uploaded or CLI test media."""
    normalized = (source or "").strip().lower()
    if normalized.startswith("upload:"):
        return "Uploaded Media"
    if (
        normalized.startswith(("live:", "usb:", "ip:"))
        or normalized.isdigit()
        or normalized.startswith(("rtsp://", "rtsps://", "http://", "https://"))
    ):
        return "Live Camera"
    if normalized.startswith("file:") or normalized.endswith(
        (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mp4", ".webm", ".avi", ".mkv", ".mov")
    ):
        return "CLI / Sample Media"
    return "Other"


def compute_overview_metrics(
    records: Sequence[DetectionRecord],
    today_str: str | None = None,
) -> OverviewMetrics:
    """Compute overview KPIs solely from actual database records (never fabricated)."""
    target_date = today_str or date.today().strftime("%Y-%m-%d")
    total = len(records)
    unique_buses = len({rec.registration_number for rec in records})
    todays = sum(1 for rec in records if rec.detected_date == target_date)

    avg_ocr = (
        sum(rec.ocr_confidence for rec in records) / total if total > 0 else None
    )
    live_count = sum(
        1 for rec in records if classify_source_origin(rec.source) == "Live Camera"
    )
    uploaded_count = sum(
        1 for rec in records if classify_source_origin(rec.source) == "Uploaded Media"
    )

    return OverviewMetrics(
        total_detections=total,
        unique_buses=unique_buses,
        todays_detections=todays,
        avg_ocr_confidence=avg_ocr,
        live_detections=live_count,
        uploaded_detections=uploaded_count,
    )


def build_analytics_data(records: Sequence[DetectionRecord]) -> dict[str, Any]:
    """Build genuine chart datasets from SQLite detection records."""
    by_date: dict[str, int] = {}
    bus_stats: dict[str, list[float]] = {}
    origin_counts: dict[str, int] = {}
    bus_confs: list[float] = []
    plate_confs: list[float] = []
    ocr_confs: list[float] = []

    for rec in records:
        by_date[rec.detected_date] = by_date.get(rec.detected_date, 0) + 1
        bus_stats.setdefault(rec.registration_number, []).append(rec.ocr_confidence)
        origin = classify_source_origin(rec.source)
        origin_counts[origin] = origin_counts.get(origin, 0) + 1

        if rec.bus_confidence is not None:
            bus_confs.append(rec.bus_confidence)
        if rec.plate_confidence is not None:
            plate_confs.append(rec.plate_confidence)
        ocr_confs.append(rec.ocr_confidence)

    date_rows = [
        {"Date": d, "Detections": by_date[d]} for d in sorted(by_date.keys())
    ]
    top_bus_rows = sorted(
        [
            {
                "Registration": reg,
                "Detections": len(confs),
                "Avg OCR Confidence": round(sum(confs) / len(confs), 4),
            }
            for reg, confs in bus_stats.items()
        ],
        key=lambda row: (-row["Detections"], row["Registration"]),
    )
    origin_rows = [
        {"Origin": k, "Count": v}
        for k, v in sorted(origin_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    return {
        "detections_by_date": date_rows,
        "top_buses": top_bus_rows,
        "origin_breakdown": origin_rows,
        "avg_bus_conf": (sum(bus_confs) / len(bus_confs)) if bus_confs else None,
        "avg_plate_conf": (sum(plate_confs) / len(plate_confs)) if plate_confs else None,
        "avg_ocr_conf": (sum(ocr_confs) / len(ocr_confs)) if ocr_confs else None,
    }


def records_to_csv_bytes(records: Sequence[DetectionRecord]) -> bytes:
    """Serialize detection records to UTF-8 CSV bytes for dashboard download."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "registration_number",
            "raw_text",
            "detected_date",
            "detected_time",
            "detected_at",
            "source",
            "origin",
            "bus_confidence",
            "plate_confidence",
            "ocr_confidence",
            "status",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec.id,
                rec.registration_number,
                rec.raw_text,
                rec.detected_date,
                rec.detected_time,
                rec.detected_at,
                rec.source,
                classify_source_origin(rec.source),
                f"{rec.bus_confidence:.4f}" if rec.bus_confidence is not None else "",
                f"{rec.plate_confidence:.4f}" if rec.plate_confidence is not None else "",
                f"{rec.ocr_confidence:.4f}",
                rec.status,
            ]
        )
    return buffer.getvalue().encode("utf-8")


def _best_valid_ocr(plate_str: str, ocr_results: Sequence[OcrResult]) -> OcrResult | None:
    matches = [
        r for r in ocr_results if r.is_valid_plate and r.normalized_text == plate_str
    ]
    return max(matches, key=lambda r: r.ocr_confidence) if matches else None


def analyze_frame_with_pipeline(
    frame: np.ndarray,
    bus_detector: BusDetector,
    plate_detector: PlateDetector,
    ocr_engine: PlateOcrEngine,
    tracker: PlateConfirmationTracker,
    monitor: PerformanceMonitor,
    source_label: str,
    dedup_filter: DuplicateDetectionFilter | None = None,
    announcer: AudioAnnouncer | None = None,
    database: DetectionDatabase | None = None,
    cooldown_seconds: float = 30.0,
    is_single_image: bool = False,
    audio_status: str | None = None,
    ocr_cache: PlateOcrCache | None = None,
    confirmed_history: set[str] | None = None,
) -> FrameAnalysisResult:
    """Run one frame through bus -> plate -> OCR -> validation -> cooldown/audio/DB."""
    t_bus = time.perf_counter()
    buses = bus_detector.detect(frame)
    monitor.record_inference_ms((time.perf_counter() - t_bus) * 1000.0)

    if buses:
        t_plate = time.perf_counter()
        plates = plate_detector.detect_in_buses(frame, buses)
        monitor.record_plate_inference_ms((time.perf_counter() - t_plate) * 1000.0)
    else:
        plates = []

    ocr_results: list[OcrResult] = []
    if plates:
        known_confirmed = confirmed_history or set()
        uncached_indices: list[int] = []
        cached_map: dict[int, OcrResult] = {}

        if ocr_cache is not None:
            for idx, det in enumerate(plates):
                cached_res = ocr_cache.lookup(det, known_confirmed)
                if cached_res is not None:
                    cached_map[idx] = cached_res
                else:
                    uncached_indices.append(idx)
        else:
            uncached_indices = list(range(len(plates)))

        if uncached_indices:
            t_ocr = time.perf_counter()
            for idx in uncached_indices:
                res = ocr_engine.recognize_plate(frame, plates[idx])
                cached_map[idx] = res
                if ocr_cache is not None:
                    ocr_cache.store(res)
            monitor.record_ocr_inference_ms((time.perf_counter() - t_ocr) * 1000.0)

        ocr_results = [cached_map[i] for i in range(len(plates))]

    valid_now = [r.normalized_text for r in ocr_results if r.is_valid_plate]
    confirmed = tracker.update(valid_now)
    if confirmed_history is not None and confirmed:
        confirmed_history.update(confirmed)

    newly_accepted: list[str] = []
    saved_ids: list[int] = []
    target_plates = sorted(confirmed) if confirmed else []

    if target_plates:
        newly_accepted = (
            dedup_filter.filter_new(target_plates)
            if dedup_filter is not None
            else target_plates
        )
        for plate_str in newly_accepted:
            if announcer is not None:
                announcer.enqueue_plate(plate_str)

            if database is not None:
                match = _best_valid_ocr(plate_str, ocr_results)
                if match is not None:
                    bus_conf = (
                        buses[match.bus_index].confidence
                        if 0 <= match.bus_index < len(buses)
                        else None
                    )
                    try:
                        row_id = database.record_detection(
                            registration_number=plate_str,
                            raw_text=match.raw_text,
                            source=redact_source_credentials(source_label),
                            bus_confidence=bus_conf,
                            plate_confidence=match.detection_confidence,
                            ocr_confidence=match.ocr_confidence,
                            cooldown_seconds=cooldown_seconds,
                        )
                        if row_id is not None:
                            saved_ids.append(row_id)
                    except DatabaseError:
                        pass

    monitor.record_frame()
    annotated = draw_bus_detections(frame, buses)
    annotated = draw_plate_detections(annotated, plates)
    annotated = draw_ocr_results(
        annotated,
        ocr_results,
        confirmed_plates=None if is_single_image else confirmed,
    )
    snapshot = monitor.snapshot()
    valid_labels = (
        [r.normalized_text for r in ocr_results if r.is_valid_plate]
        if is_single_image
        else sorted(confirmed)
    )
    annotated = draw_performance_overlay(
        annotated,
        snapshot,
        bus_count=len(buses),
        plate_count=len(plates),
        valid_plates=valid_labels,
        audio_status=audio_status,
    )
    return FrameAnalysisResult(
        annotated_bgr=annotated,
        buses=buses,
        plates=plates,
        ocr_results=ocr_results,
        confirmed_plates=confirmed,
        newly_accepted_plates=newly_accepted,
        saved_record_ids=saved_ids,
        snapshot=snapshot,
    )
