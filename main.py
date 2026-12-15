"""CLI entry point for Transit Detect AI (Phase 1 Camera, Phase 2 Bus, Phase 3 Plate)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

from config import load_config
from src.audio import AudioAnnouncer
from src.camera import (
    DEFAULT_WINDOW_TITLE,
    _is_window_closed,
    get_max_preview_size,
    redact_source_credentials,
    resize_frame_to_fit,
    run_camera_preview,
)
from src.database import DatabaseError, DetectionDatabase
from src.detector import (
    BusDetection,
    BusDetector,
    BusDetectorError,
    draw_bus_detections,
)
from src.duplicate_filter import DuplicateDetectionFilter
from src.ocr_engine import (
    OcrEngineError,
    OcrResult,
    PlateOcrCache,
    PlateOcrEngine,
    draw_ocr_results,
)
from src.performance import PerformanceMonitor, draw_performance_overlay
from src.plate_detector import (
    PlateDetection,
    PlateDetector,
    PlateDetectorError,
    draw_plate_detections,
)
from src.validator import PlateConfirmationTracker

DETECTION_WINDOW_TITLE = "Transit Detect AI - Bus Detection"
PLATE_WINDOW_TITLE = "Transit Detect AI - Bus & Plate Detection"
OCR_WINDOW_TITLE = "Transit Detect AI - Plate OCR & Validation"
ANNOUNCE_WINDOW_TITLE = "Transit Detect AI - Bus Audio Announcer"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def configure_logging() -> None:
    """Set up concise console logging for runtime diagnostics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    cfg = load_config()
    parser = argparse.ArgumentParser(
        description="Transit Detect AI - Live Camera, Bus & Number Plate Detection"
    )
    parser.add_argument(
        "--source",
        default=cfg.camera_source,
        help="Camera index (default: 0), recorded video file, or image file.",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional preview window title.",
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="Enable Phase 2 real-time YOLOv8n bus detection.",
    )
    parser.add_argument(
        "--detect-plates",
        action="store_true",
        help="Enable Phase 3 bus detection plus ONNX number plate detection inside bus ROIs.",
    )
    parser.add_argument(
        "--detect-ocr",
        action="store_true",
        help="Enable Phase 4 bus, plate detection, OCR extraction, and Indian plate validation.",
    )
    parser.add_argument(
        "--announce",
        action="store_true",
        help="Enable Phase 5 offline pyttsx3 audio announcements with duplicate cooldown.",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Mute spoken audio announcements while keeping detection and cooldown active.",
    )
    parser.add_argument(
        "--voice-rate",
        type=int,
        default=cfg.audio_rate,
        help=f"Offline TTS speech rate in WPM (default: {cfg.audio_rate}).",
    )
    parser.add_argument(
        "--voice-volume",
        type=float,
        default=cfg.audio_volume,
        help=f"Offline TTS volume 0.0-1.0 (default: {cfg.audio_volume}).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=cfg.duplicate_cooldown_seconds,
        help=f"Duplicate announcement cooldown in seconds (default: {cfg.duplicate_cooldown_seconds}).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=cfg.db_path,
        help=f"Path to local SQLite detection database (default: {cfg.db_path}).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Disable saving confirmed detections to SQLite during OCR/audio sessions.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Query and print stored detection history from SQLite and exit.",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Filter --history results by registration plate substring.",
    )
    parser.add_argument(
        "--date-from",
        default=None,
        help="Filter --history results from date YYYY-MM-DD (inclusive).",
    )
    parser.add_argument(
        "--date-to",
        default=None,
        help="Filter --history results up to date YYYY-MM-DD (inclusive).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum --history rows to display (default: 50).",
    )
    parser.add_argument(
        "--delete-id",
        type=int,
        default=None,
        help="Delete a single detection record by ID from SQLite and exit.",
    )
    parser.add_argument(
        "--prune-days",
        type=int,
        default=None,
        help="Delete SQLite detection records older than N days and exit.",
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Export filtered SQLite detection records to a CSV file and exit.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=cfg.bus_model_path,
        help=f"Path to YOLOv8n bus weights (default: {cfg.bus_model_path}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=cfg.bus_confidence_threshold,
        help=f"Bus confidence threshold (default: {cfg.bus_confidence_threshold}).",
    )
    parser.add_argument(
        "--plate-model",
        type=Path,
        default=cfg.plate_model_path,
        help=f"Path to ONNX plate weights (default: {cfg.plate_model_path}).",
    )
    parser.add_argument(
        "--plate-conf",
        type=float,
        default=cfg.plate_confidence_threshold,
        help=f"Plate confidence threshold (default: {cfg.plate_confidence_threshold}).",
    )
    parser.add_argument(
        "--ocr-conf",
        type=float,
        default=cfg.ocr_confidence_threshold,
        help=f"Minimum OCR line confidence threshold (default: {cfg.ocr_confidence_threshold}).",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=cfg.ocr_confirmation_frames,
        help=(
            "Consecutive/windowed video frames required to confirm a valid plate "
            f"(default: {cfg.ocr_confirmation_frames})."
        ),
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=cfg.frame_skip,
        help=f"Run inference every N frames (default: {cfg.frame_skip}).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    return parser


def _is_image_source(source: str) -> bool:
    """Return True if ``source`` points to an existing still image file."""
    path = Path(source)
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _run_image_preview(
    image_path: Path,
    window_title: str,
    frame_processor,
    max_frames: int | None = None,
) -> int:
    """Run detection on a static image and display it until Q or window close."""
    logger = logging.getLogger(__name__)
    frame = cv2.imread(str(image_path))
    if frame is None or frame.size == 0:
        logger.error("Failed to load image file: %s", image_path)
        return 1

    try:
        annotated = frame_processor(frame)
        max_disp_w, max_disp_h = get_max_preview_size()
        display_frame = resize_frame_to_fit(annotated, max_disp_w, max_disp_h)
        disp_h, disp_w = display_frame.shape[:2]

        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.imshow(window_title, display_frame)
        cv2.resizeWindow(window_title, disp_w, disp_h)
        if max_frames is not None and max_frames <= 1:
            cv2.waitKey(1)
            return 0

        logger.info("Image preview ready. Press 'Q' in the window to close.")
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), ord("Q")) or _is_window_closed(window_title):
                break
        return 0
    except Exception as exc:
        logger.exception("Image preview failed: %s", exc)
        return 1
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def run_bus_detection_session(
    source: str,
    model_path: Path,
    confidence: float,
    frame_skip: int = 1,
    window_title: str = DETECTION_WINDOW_TITLE,
    max_frames: int | None = None,
) -> int:
    """Run live/recorded video preview with YOLOv8n bus detection and timing."""
    cfg = load_config()
    logger = logging.getLogger(__name__)

    try:
        detector = BusDetector(
            model_path=model_path,
            confidence_threshold=confidence,
            bus_class_id=cfg.bus_class_id,
            device=cfg.inference_device,
            imgsz=cfg.inference_imgsz,
        )
        detector.load()
    except (BusDetectorError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    monitor = PerformanceMonitor()
    state: dict[str, object] = {
        "frame_idx": 0,
        "last_detections": [],
    }
    step = max(1, frame_skip)

    def process_frame(frame):
        idx = int(state["frame_idx"])
        detections: list[BusDetection] = list(state["last_detections"])  # type: ignore[arg-type]

        if idx % step == 0:
            t_start = time.perf_counter()
            detections = detector.detect(frame)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            monitor.record_inference_ms(elapsed_ms)
            state["last_detections"] = detections

        state["frame_idx"] = idx + 1
        monitor.record_frame()
        annotated = draw_bus_detections(frame, detections)
        snapshot = monitor.snapshot()
        return draw_performance_overlay(annotated, snapshot, len(detections))

    if _is_image_source(source):
        exit_code = _run_image_preview(
            image_path=Path(source),
            window_title=window_title,
            frame_processor=process_frame,
            max_frames=max_frames,
        )
        if exit_code == 0:
            found_buses: list[BusDetection] = list(state["last_detections"])  # type: ignore[arg-type]
            logger.info("Image detection | buses=%d", len(found_buses))
    else:
        exit_code = run_camera_preview(
            source=source,
            window_title=window_title,
            max_frames=max_frames,
            frame_processor=process_frame,
        )

    summary = monitor.snapshot()
    logger.info(
        "Session summary | frames=%d | inferences=%d | display_fps=%.2f | "
        "inference_fps=%.2f | avg_bus_inference_ms=%.2f",
        summary.frames_processed,
        summary.inferences_run,
        summary.display_fps,
        summary.inference_fps,
        summary.avg_inference_ms,
    )
    return exit_code


def run_bus_and_plate_detection_session(
    source: str,
    bus_model_path: Path,
    bus_confidence: float,
    plate_model_path: Path,
    plate_confidence: float,
    frame_skip: int = 1,
    window_title: str = PLATE_WINDOW_TITLE,
    max_frames: int | None = None,
) -> int:
    """Run Phase 3 YOLOv8n bus detection + ONNX number plate detection inside bus ROIs."""
    cfg = load_config()
    logger = logging.getLogger(__name__)

    try:
        bus_detector = BusDetector(
            model_path=bus_model_path,
            confidence_threshold=bus_confidence,
            bus_class_id=cfg.bus_class_id,
            device=cfg.inference_device,
            imgsz=cfg.inference_imgsz,
        )
        bus_detector.load()

        plate_detector = PlateDetector(
            model_path=plate_model_path,
            confidence_threshold=plate_confidence,
            input_size=cfg.plate_input_size,
        )
        plate_detector.load()
    except (BusDetectorError, PlateDetectorError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    monitor = PerformanceMonitor()
    state: dict[str, object] = {
        "frame_idx": 0,
        "last_buses": [],
        "last_plates": [],
    }
    step = max(1, frame_skip)

    def process_frame(frame):
        idx = int(state["frame_idx"])
        bus_detections: list[BusDetection] = list(state["last_buses"])  # type: ignore[arg-type]
        plate_detections: list[PlateDetection] = list(state["last_plates"])  # type: ignore[arg-type]

        if idx % step == 0:
            t_bus = time.perf_counter()
            bus_detections = bus_detector.detect(frame)
            bus_ms = (time.perf_counter() - t_bus) * 1000.0
            monitor.record_inference_ms(bus_ms)

            if bus_detections:
                t_plate = time.perf_counter()
                plate_detections = plate_detector.detect_in_buses(frame, bus_detections)
                plate_ms = (time.perf_counter() - t_plate) * 1000.0
                monitor.record_plate_inference_ms(plate_ms)
            else:
                plate_detections = []

            state["last_buses"] = bus_detections
            state["last_plates"] = plate_detections

        state["frame_idx"] = idx + 1
        monitor.record_frame()
        annotated = draw_bus_detections(frame, bus_detections)
        annotated = draw_plate_detections(annotated, plate_detections)
        snapshot = monitor.snapshot()
        return draw_performance_overlay(
            annotated,
            snapshot,
            bus_count=len(bus_detections),
            plate_count=len(plate_detections),
        )

    if _is_image_source(source):
        exit_code = _run_image_preview(
            image_path=Path(source),
            window_title=window_title,
            frame_processor=process_frame,
            max_frames=max_frames,
        )
        if exit_code == 0:
            buses_found: list[BusDetection] = list(state["last_buses"])  # type: ignore[arg-type]
            plates_found: list[PlateDetection] = list(state["last_plates"])  # type: ignore[arg-type]
            if not buses_found:
                logger.info("Image detection | buses=0 | plates=0 (no bus detected)")
            elif not plates_found:
                logger.info(
                    "Image detection | buses=%d | plates=0 "
                    "(no clear number plate detected inside bus ROI)",
                    len(buses_found),
                )
            else:
                plate_summary = ", ".join(
                    f"bus#{p.bus_index} bbox={p.bbox} conf={p.confidence:.3f}"
                    for p in plates_found
                )
                logger.info(
                    "Image detection | buses=%d | plates=%d | %s",
                    len(buses_found),
                    len(plates_found),
                    plate_summary,
                )
    else:
        exit_code = run_camera_preview(
            source=source,
            window_title=window_title,
            max_frames=max_frames,
            frame_processor=process_frame,
        )

    summary = monitor.snapshot()
    logger.info(
        "Session summary | frames=%d | bus_inferences=%d | plate_inferences=%d | "
        "display_fps=%.2f | bus_fps=%.2f | avg_bus_ms=%.2f | "
        "plate_fps=%.2f | avg_plate_ms=%.2f",
        summary.frames_processed,
        summary.inferences_run,
        summary.plate_inferences_run,
        summary.display_fps,
        summary.inference_fps,
        summary.avg_inference_ms,
        summary.plate_inference_fps,
        summary.avg_plate_inference_ms,
    )
    return exit_code


def run_ocr_detection_session(
    source: str,
    bus_model_path: Path,
    bus_confidence: float,
    plate_model_path: Path,
    plate_confidence: float,
    ocr_confidence: float,
    confirm_frames: int = 3,
    frame_skip: int = 1,
    window_title: str = OCR_WINDOW_TITLE,
    max_frames: int | None = None,
    enable_audio: bool = False,
    audio_muted: bool = False,
    audio_rate: int = 165,
    audio_volume: float = 1.0,
    cooldown_seconds: float = 30.0,
    enable_db: bool = True,
    db_path: Path | None = None,
) -> int:
    """Run Phase 4/5/6 OCR validation, cooldown deduplication, audio, and SQLite logging."""
    cfg = load_config()
    logger = logging.getLogger(__name__)
    is_image = _is_image_source(source)

    try:
        bus_detector = BusDetector(
            model_path=bus_model_path,
            confidence_threshold=bus_confidence,
            bus_class_id=cfg.bus_class_id,
            device=cfg.inference_device,
            imgsz=cfg.inference_imgsz,
        )
        bus_detector.load()

        plate_detector = PlateDetector(
            model_path=plate_model_path,
            confidence_threshold=plate_confidence,
            input_size=cfg.plate_input_size,
        )
        plate_detector.load()

        ocr_engine = PlateOcrEngine(
            confidence_threshold=ocr_confidence,
            min_plate_width=cfg.ocr_min_plate_width,
        )
        ocr_engine.load()

        req_confirm = 1 if is_image else max(1, confirm_frames)
        window_size = max(req_confirm, cfg.ocr_confirmation_window)
        tracker = PlateConfirmationTracker(
            required_confirmations=req_confirm,
            window_size=window_size,
        )
        dedup_filter = (
            DuplicateDetectionFilter(cooldown_seconds=cooldown_seconds)
            if (enable_audio or enable_db)
            else None
        )
        announcer = (
            AudioAnnouncer(
                rate=audio_rate,
                volume=audio_volume,
                muted=audio_muted,
            )
            if enable_audio
            else None
        )
        database: DetectionDatabase | None = None
        if enable_db:
            database = DetectionDatabase(db_path or cfg.db_path)
            database.initialize()
    except (BusDetectorError, PlateDetectorError, OcrEngineError, DatabaseError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if announcer is not None:
        announcer.start()

    monitor = PerformanceMonitor()
    ocr_cache = None if is_image else PlateOcrCache(ttl_seconds=2.0, max_skips=8, cache_rejected=True)
    state: dict[str, object] = {
        "frame_idx": 0,
        "last_buses": [],
        "last_plates": [],
        "last_ocr": [],
        "confirmed_plates": set(),
        "confirmed_history": set(),
        "announced_plates": [],
        "db_saved_count": 0,
    }
    step = max(1, frame_skip)

    def _audio_status_label() -> str | None:
        if announcer is None:
            return None
        if announcer.muted:
            return f"MUTED (cooldown {cooldown_seconds:.0f}s)"
        if not announcer.is_available:
            return "UNAVAILABLE (silent)"
        return f"ON (cooldown {cooldown_seconds:.0f}s | queued {announcer.queued_count})"

    def _best_ocr_for_plate(
        plate_str: str,
        ocr_results: list[OcrResult],
    ) -> OcrResult | None:
        matches = [
            r for r in ocr_results if r.is_valid_plate and r.normalized_text == plate_str
        ]
        if not matches:
            return None
        return max(matches, key=lambda r: r.ocr_confidence)

    def process_frame(frame):
        idx = int(state["frame_idx"])
        bus_detections: list[BusDetection] = list(state["last_buses"])  # type: ignore[arg-type]
        plate_detections: list[PlateDetection] = list(state["last_plates"])  # type: ignore[arg-type]
        ocr_results: list[OcrResult] = list(state["last_ocr"])  # type: ignore[arg-type]
        confirmed: set[str] = set(state["confirmed_plates"])  # type: ignore[arg-type]

        if idx % step == 0:
            t_bus = time.perf_counter()
            bus_detections = bus_detector.detect(frame)
            monitor.record_inference_ms((time.perf_counter() - t_bus) * 1000.0)

            if bus_detections:
                t_plate = time.perf_counter()
                plate_detections = plate_detector.detect_in_buses(frame, bus_detections)
                monitor.record_plate_inference_ms((time.perf_counter() - t_plate) * 1000.0)
            else:
                plate_detections = []

            if plate_detections:
                known_confirmed: set[str] = set(state["confirmed_history"])  # type: ignore[arg-type]
                uncached_indices: list[int] = []
                cached_map: dict[int, OcrResult] = {}

                if ocr_cache is not None:
                    for p_idx, det in enumerate(plate_detections):
                        cached_res = ocr_cache.lookup(det, known_confirmed)
                        if cached_res is not None:
                            cached_map[p_idx] = cached_res
                        else:
                            uncached_indices.append(p_idx)
                else:
                    uncached_indices = list(range(len(plate_detections)))

                if uncached_indices:
                    t_ocr = time.perf_counter()
                    for p_idx in uncached_indices:
                        res = ocr_engine.recognize_plate(frame, plate_detections[p_idx])
                        cached_map[p_idx] = res
                        if ocr_cache is not None:
                            ocr_cache.store(res)
                    monitor.record_ocr_inference_ms((time.perf_counter() - t_ocr) * 1000.0)

                ocr_results = [cached_map[i] for i in range(len(plate_detections))]
            else:
                ocr_results = []

            valid_now = [r.normalized_text for r in ocr_results if r.is_valid_plate]
            confirmed = tracker.update(valid_now)
            if confirmed:
                history_set: set[str] = set(state["confirmed_history"])  # type: ignore[arg-type]
                history_set.update(confirmed)
                state["confirmed_history"] = history_set

            if dedup_filter is not None and confirmed:
                new_plates = dedup_filter.filter_new(sorted(confirmed))
                for plate_str in new_plates:
                    queued = False
                    if announcer is not None:
                        queued = announcer.enqueue_plate(plate_str)
                        announced_list: list[str] = list(state["announced_plates"])  # type: ignore[arg-type]
                        announced_list.append(plate_str)
                        state["announced_plates"] = announced_list

                    saved_id: int | None = None
                    if database is not None:
                        match = _best_ocr_for_plate(plate_str, ocr_results)
                        if match is not None:
                            bus_conf = (
                                bus_detections[match.bus_index].confidence
                                if 0 <= match.bus_index < len(bus_detections)
                                else None
                            )
                            try:
                                saved_id = database.record_detection(
                                    registration_number=plate_str,
                                    raw_text=match.raw_text,
                                    source=redact_source_credentials(source),
                                    bus_confidence=bus_conf,
                                    plate_confidence=match.detection_confidence,
                                    ocr_confidence=match.ocr_confidence,
                                    cooldown_seconds=cooldown_seconds,
                                )
                                if saved_id is not None:
                                    state["db_saved_count"] = int(state["db_saved_count"]) + 1
                            except DatabaseError as db_exc:
                                logger.warning("Failed to record detection to SQLite: %s", db_exc)

                    logger.info(
                        "Confirmed bus plate=%s | db_id=%s | queued_for_audio=%s | muted=%s",
                        plate_str,
                        saved_id,
                        queued,
                        announcer.muted if announcer is not None else True,
                    )

            state["last_buses"] = bus_detections
            state["last_plates"] = plate_detections
            state["last_ocr"] = ocr_results
            state["confirmed_plates"] = confirmed

        state["frame_idx"] = idx + 1
        monitor.record_frame()
        annotated = draw_bus_detections(frame, bus_detections)
        annotated = draw_plate_detections(annotated, plate_detections)
        annotated = draw_ocr_results(
            annotated,
            ocr_results,
            confirmed_plates=None if is_image else confirmed,
        )
        snapshot = monitor.snapshot()
        valid_labels = (
            [r.normalized_text for r in ocr_results if r.is_valid_plate]
            if is_image
            else sorted(confirmed)
        )
        return draw_performance_overlay(
            annotated,
            snapshot,
            bus_count=len(bus_detections),
            plate_count=len(plate_detections),
            valid_plates=valid_labels,
            audio_status=_audio_status_label(),
        )

    exit_code = 1
    try:
        if is_image:
            exit_code = _run_image_preview(
                image_path=Path(source),
                window_title=window_title,
                frame_processor=process_frame,
                max_frames=max_frames,
            )
            if exit_code == 0:
                buses_found: list[BusDetection] = list(state["last_buses"])  # type: ignore[arg-type]
                ocr_found: list[OcrResult] = list(state["last_ocr"])  # type: ignore[arg-type]
                if not buses_found:
                    logger.info("Image OCR | buses=0 | plates=0 (no bus detected)")
                elif not ocr_found:
                    logger.info(
                        "Image OCR | buses=%d | plates=0 (no clear number plate detected)",
                        len(buses_found),
                    )
                else:
                    for i, r in enumerate(ocr_found):
                        logger.info(
                            "Image OCR | plate[%d] bus#%d | raw=%r | normalized=%r | "
                            "ocr_conf=%.3f | status=%s | valid=%s | reason=%s",
                            i,
                            r.bus_index,
                            r.raw_text,
                            r.normalized_text,
                            r.ocr_confidence,
                            r.status,
                            r.is_valid_plate,
                            r.reason,
                        )
            if announcer is not None and not announcer.muted and announcer.is_available:
                announcer.flush(timeout=8.0)
        else:
            exit_code = run_camera_preview(
                source=source,
                window_title=window_title,
                max_frames=max_frames,
                frame_processor=process_frame,
            )
    finally:
        if announcer is not None:
            announcer.stop(wait=True, timeout=5.0)

    summary = monitor.snapshot()
    announced_count = announcer.announced_count if announcer is not None else 0
    db_saved_count = int(state["db_saved_count"])
    logger.info(
        "Session summary | frames=%d | bus_inferences=%d | plate_inferences=%d | "
        "ocr_inferences=%d | display_fps=%.2f | avg_bus_ms=%.2f | "
        "avg_plate_ms=%.2f | avg_ocr_ms=%.2f | audio_announced=%d | db_saved=%d",
        summary.frames_processed,
        summary.inferences_run,
        summary.plate_inferences_run,
        summary.ocr_inferences_run,
        summary.display_fps,
        summary.avg_inference_ms,
        summary.avg_plate_inference_ms,
        summary.avg_ocr_inference_ms,
        announced_count,
        db_saved_count,
    )
    return exit_code


def _run_history_cli(args: argparse.Namespace) -> int:
    """Handle Phase 6 SQLite history query, export, delete, and retention commands."""
    logger = logging.getLogger(__name__)
    db = DetectionDatabase(args.db_path)
    try:
        if args.delete_id is not None:
            deleted = db.delete_detection(args.delete_id)
            if deleted:
                logger.info("Deleted detection record id=%d from %s.", args.delete_id, db.db_path)
                return 0
            logger.warning("No detection record found with id=%d in %s.", args.delete_id, db.db_path)
            return 1

        if args.prune_days is not None:
            removed = db.delete_older_than(days=args.prune_days)
            logger.info(
                "Pruned %d detection record(s) older than %d day(s) from %s.",
                removed,
                args.prune_days,
                db.db_path,
            )
            return 0

        if args.export_csv is not None:
            exported = db.export_csv(
                output_path=args.export_csv,
                search_query=args.search,
                start_date=args.date_from,
                end_date=args.date_to,
            )
            logger.info("Exported %d record(s) to %s.", exported, args.export_csv)
            return 0

        records = db.list_detections(
            search_query=args.search,
            start_date=args.date_from,
            end_date=args.date_to,
            limit=max(1, args.limit),
        )
        print(f"Database: {db.db_path} | Matching records: {len(records)}")
        if not records:
            print("No detection records found.")
            return 0

        for rec in records:
            bus_c = f"{rec.bus_confidence:.2f}" if rec.bus_confidence is not None else "n/a"
            plt_c = f"{rec.plate_confidence:.2f}" if rec.plate_confidence is not None else "n/a"
            print(
                f"#{rec.id} | {rec.detected_at} | {rec.registration_number} | "
                f"bus={bus_c} plate={plt_c} ocr={rec.ocr_confidence:.2f} | src={rec.source}"
            )
        return 0
    except (DatabaseError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Run Phase 1-6 CLI modes (camera, bus, plate, OCR, audio, SQLite history)."""
    configure_logging()
    args = build_parser().parse_args(argv)

    if (
        args.history
        or args.delete_id is not None
        or args.prune_days is not None
        or args.export_csv is not None
    ):
        return _run_history_cli(args)

    if args.announce:
        cfg = load_config()
        title = args.title or ANNOUNCE_WINDOW_TITLE
        return run_ocr_detection_session(
            source=args.source,
            bus_model_path=args.model,
            bus_confidence=args.conf,
            plate_model_path=args.plate_model,
            plate_confidence=args.plate_conf,
            ocr_confidence=args.ocr_conf,
            confirm_frames=args.confirm_frames,
            frame_skip=args.frame_skip,
            window_title=title,
            max_frames=args.max_frames,
            enable_audio=cfg.audio_enabled,
            audio_muted=bool(args.mute or cfg.audio_muted),
            audio_rate=args.voice_rate,
            audio_volume=args.voice_volume,
            cooldown_seconds=args.cooldown,
            enable_db=not args.no_db,
            db_path=args.db_path,
        )

    if args.detect_ocr:
        title = args.title or OCR_WINDOW_TITLE
        return run_ocr_detection_session(
            source=args.source,
            bus_model_path=args.model,
            bus_confidence=args.conf,
            plate_model_path=args.plate_model,
            plate_confidence=args.plate_conf,
            ocr_confidence=args.ocr_conf,
            confirm_frames=args.confirm_frames,
            frame_skip=args.frame_skip,
            window_title=title,
            max_frames=args.max_frames,
            cooldown_seconds=args.cooldown,
            enable_db=not args.no_db,
            db_path=args.db_path,
        )

    if args.detect_plates:
        title = args.title or PLATE_WINDOW_TITLE
        return run_bus_and_plate_detection_session(
            source=args.source,
            bus_model_path=args.model,
            bus_confidence=args.conf,
            plate_model_path=args.plate_model,
            plate_confidence=args.plate_conf,
            frame_skip=args.frame_skip,
            window_title=title,
            max_frames=args.max_frames,
        )

    if args.detect:
        title = args.title or DETECTION_WINDOW_TITLE
        return run_bus_detection_session(
            source=args.source,
            model_path=args.model,
            confidence=args.conf,
            frame_skip=args.frame_skip,
            window_title=title,
            max_frames=args.max_frames,
        )

    title = args.title or DEFAULT_WINDOW_TITLE
    return run_camera_preview(
        source=args.source,
        window_title=title,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    sys.exit(main())
