"""Streamlit dashboard for Transit Detect AI (Phase 7)."""

from __future__ import annotations

from datetime import date, datetime
import gc
import os
from pathlib import Path
import tempfile
import time
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import load_config
from src.audio import AudioAnnouncer
from src.camera import (
    CameraCapture,
    CameraError,
    probe_available_cameras,
    redact_source_credentials,
    resize_frame_to_fit,
    validate_camera_source,
)
from src.cloud_utils import (
    CLOUD_MAX_VIDEO_FRAMES,
    ModelDownloadError,
    build_browser_tts_script,
    configure_cloud_runtime_env,
    ensure_model_weights,
    get_visitor_db_path,
    is_cloud_environment,
    validate_uploaded_video_limits,
)
from src.dashboard_utils import (
    FrameAnalysisResult,
    analyze_frame_with_pipeline,
    build_analytics_data,
    classify_source_origin,
    compute_overview_metrics,
    records_to_csv_bytes,
)
from src.database import DatabaseError, DetectionDatabase, DetectionRecord
from src.detector import BusDetector, BusDetectorError
from src.duplicate_filter import DuplicateDetectionFilter
from src.ocr_engine import OcrEngineError, PlateOcrCache, PlateOcrEngine
from src.performance import PerformanceMonitor, PerformanceSnapshot
from src.plate_detector import PlateDetector, PlateDetectorError
from src.validator import PlateConfirmationTracker

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".webm", ".avi", ".mov", ".mkv"}

st.set_page_config(
    page_title="Transit Detect AI | Bus Plate Recognition",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_styles() -> None:
    """Apply clean Navy Blue, Cyan, and White portfolio styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #071324 0%, #0A192F 100%);
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] {
            background-color: #0E2038;
            border-right: 1px solid rgba(0, 212, 255, 0.18);
        }
        .td-hero {
            background: linear-gradient(135deg, #112240 0%, #0D2B4E 100%);
            border: 1px solid rgba(0, 212, 255, 0.35);
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .td-hero-title {
            color: #FFFFFF;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: 0.2px;
        }
        .td-hero-sub {
            color: #B8D4EE;
            font-size: 0.95rem;
            margin-top: 0.3rem;
            margin-bottom: 0;
        }
        .td-accent {
            color: #00D4FF;
        }
        .td-kpi {
            background-color: #112240;
            border: 1px solid rgba(0, 212, 255, 0.28);
            border-top: 3px solid #00D4FF;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.6rem;
        }
        .td-kpi-label {
            color: #9FB8D3;
            font-size: 0.80rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.25rem;
        }
        .td-kpi-value {
            color: #FFFFFF;
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .td-badge-live {
            display: inline-block;
            background: rgba(0, 212, 255, 0.16);
            color: #00D4FF;
            border: 1px solid #00D4FF;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .td-badge-upload {
            display: inline-block;
            background: rgba(255, 255, 255, 0.10);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.35);
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_resolved_model_path(preferred_path: str, model_key: str) -> str:
    """Resolve local weights or download and SHA256-verify from trusted sources once."""
    return str(ensure_model_weights(Path(preferred_path), model_key=model_key))


@st.cache_resource(show_spinner=False)
def get_bus_detector(model_path: str, conf: float, device: str, imgsz: int) -> BusDetector:
    """Load and cache the YOLOv8n bus detector across Streamlit reruns."""
    detector = BusDetector(
        model_path=Path(model_path),
        confidence_threshold=conf,
        device=device,
        imgsz=imgsz,
    )
    detector.load()
    return detector


@st.cache_resource(show_spinner=False)
def get_plate_detector(model_path: str, conf: float, input_size: int) -> PlateDetector:
    """Load and cache the ONNX number plate detector across reruns."""
    detector = PlateDetector(
        model_path=Path(model_path),
        confidence_threshold=conf,
        input_size=input_size,
    )
    detector.load()
    return detector


@st.cache_resource(show_spinner=False)
def get_ocr_engine(conf: float, min_width: int) -> PlateOcrEngine:
    """Load and cache RapidOCR PP-OCRv4 ONNX engine across reruns."""
    engine = PlateOcrEngine(confidence_threshold=conf, min_plate_width=min_width)
    engine.load()
    return engine


@st.cache_resource(show_spinner=False)
def get_shared_audio_announcer() -> AudioAnnouncer:
    """Create exactly one background pyttsx3 worker thread for local Windows runs."""
    cfg = load_config()
    announcer = AudioAnnouncer(
        rate=cfg.audio_rate,
        volume=cfg.audio_volume,
        muted=cfg.audio_muted,
    )
    announcer.start()
    return announcer


def _load_models(
    bus_conf: float,
    plate_conf: float,
    ocr_conf: float,
) -> tuple[BusDetector, PlateDetector, PlateOcrEngine]:
    """Ensure weights exist cleanly and load cached AI models with live thresholds."""
    cfg = load_config()
    resolved_bus = get_resolved_model_path(str(cfg.bus_model_path), "yolov8n.pt")
    resolved_plate = get_resolved_model_path(
        str(cfg.plate_model_path),
        "yolo-v9-t-384-license-plates-end2end.onnx",
    )

    bus_det = get_bus_detector(
        resolved_bus, bus_conf, cfg.inference_device, cfg.inference_imgsz
    )
    bus_det.confidence_threshold = bus_conf

    plate_det = get_plate_detector(
        resolved_plate, plate_conf, cfg.plate_input_size
    )
    plate_det.confidence_threshold = plate_conf

    ocr_eng = get_ocr_engine(ocr_conf, cfg.ocr_min_plate_width)
    ocr_eng.confidence_threshold = ocr_conf
    return bus_det, plate_det, ocr_eng


def _sync_audio_worker(
    enabled: bool,
    muted: bool,
    rate: int,
    volume: float,
    cloud_mode: bool = False,
) -> AudioAnnouncer | None:
    """Return local pyttsx3 worker on Windows desktop, or None in browser-TTS cloud mode."""
    if not enabled or cloud_mode:
        return None
    announcer = get_shared_audio_announcer()
    announcer.rate = int(rate)
    announcer.volume = float(volume)
    announcer.set_muted(muted)
    return announcer


def _trigger_browser_tts(
    plates: list[str],
    audio_enabled: bool,
    audio_muted: bool,
    voice_rate: int,
    voice_volume: float,
    cloud_mode: bool,
    announcer: AudioAnnouncer | None,
) -> None:
    """Speak validated registrations via Web Speech API when in cloud or fallback mode."""
    if not plates or not audio_enabled or audio_muted:
        return
    if cloud_mode or announcer is None or not announcer.is_available:
        script = build_browser_tts_script(plates, rate_wpm=voice_rate, volume=voice_volume)
        if script:
            components.html(script, height=0)


def _init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    defaults: dict[str, object] = {
        "live_running": False,
        "upload_video_running": False,
        "active_camera": None,
        "last_snapshot": None,
        "last_session_origin": None,
        "live_log": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "visitor_session_id" not in st.session_state:
        st.session_state["visitor_session_id"] = uuid.uuid4().hex[:12]


def _release_active_camera() -> None:
    """Ensure any previously opened CameraCapture is released cleanly."""
    cam = st.session_state.get("active_camera")
    if cam is not None:
        try:
            cam.release()
        except Exception:
            pass
        st.session_state["active_camera"] = None


def _start_live_callback() -> None:
    st.session_state["live_running"] = True


def _stop_live_callback() -> None:
    st.session_state["live_running"] = False
    _release_active_camera()


def _render_kpi_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="td-kpi">
            <div class="td-kpi-label">{label}</div>
            <div class="td-kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _records_to_dataframe(records: list[DetectionRecord]) -> pd.DataFrame:
    """Convert persisted SQLite records into a clean display DataFrame."""
    rows = [
        {
            "ID": rec.id,
            "Date": rec.detected_date,
            "Time": rec.detected_time,
            "Registration": rec.registration_number,
            "Origin": classify_source_origin(rec.source),
            "Source": rec.source,
            "Bus Conf": round(rec.bus_confidence, 3) if rec.bus_confidence is not None else None,
            "Plate Conf": round(rec.plate_confidence, 3) if rec.plate_confidence is not None else None,
            "OCR Conf": round(rec.ocr_confidence, 3),
            "Status": rec.status,
        }
        for rec in records
    ]
    return pd.DataFrame(rows)


def _render_frame_detections(result: FrameAnalysisResult, is_single_image: bool) -> None:
    """Display bus, plate, and OCR detection details below the video/image frame."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Buses Detected", len(result.buses))
    c2.metric("Plates Localized", len(result.plates))
    valid_ocr = [r for r in result.ocr_results if r.is_valid_plate]
    c3.metric("Validated Indian Plates", len(valid_ocr))

    if result.ocr_results:
        rows = [
            {
                "Bus #": r.bus_index,
                "Raw OCR": r.raw_text or "—",
                "Normalized": r.normalized_text or "—",
                "OCR Conf": f"{r.ocr_confidence:.3f}",
                "Plate Conf": f"{r.detection_confidence:.3f}",
                "Status": r.status,
                "Valid": "Yes" if r.is_valid_plate else "No",
                "Details": r.reason,
            }
            for r in result.ocr_results
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    elif result.buses:
        st.info("Bus detected, but no clear number plate was localized inside the bus region.")
    else:
        st.info("No bus detected in the current frame.")

    if not is_single_image and result.confirmed_plates:
        st.success(f"Multi-frame confirmed plates: {', '.join(sorted(result.confirmed_plates))}")


def _render_perf_metrics(snapshot: PerformanceSnapshot | None) -> None:
    """Render genuine FPS and per-stage latency telemetry."""
    if snapshot is None or snapshot.frames_processed == 0:
        st.info("No active or completed detection session yet. Start live detection or analyze uploaded media to view real CPU FPS and stage latency.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Display FPS", f"{snapshot.display_fps:.2f}")
    m2.metric("Bus Inference (avg)", f"{snapshot.avg_inference_ms:.1f} ms")
    m3.metric("Plate Inference (avg)", f"{snapshot.avg_plate_inference_ms:.1f} ms")
    m4.metric("OCR Inference (avg)", f"{snapshot.avg_ocr_inference_ms:.1f} ms")


def _render_overview_page(db: DetectionDatabase, cloud_mode: bool = False) -> None:
    """Page 1: Dashboard overview KPIs from real SQLite records."""
    st.subheader("System Overview")
    if cloud_mode:
        st.info(
            "**Cloud Demo Mode Active:** Models download once on first inference and are cached in RAM. "
            "Detection history is stored in an isolated, ephemeral per-visitor SQLite session — export CSV to keep your results."
        )
    records = db.list_detections(limit=10000)
    metrics = compute_overview_metrics(records)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Total Detections", str(metrics.total_detections))
    with k2:
        _render_kpi_card("Unique Buses", str(metrics.unique_buses))
    with k3:
        _render_kpi_card("Today's Detections", str(metrics.todays_detections))
    with k4:
        avg_str = (
            f"{metrics.avg_ocr_confidence * 100:.1f}%"
            if metrics.avg_ocr_confidence is not None
            else "—"
        )
        _render_kpi_card("Avg OCR Confidence", avg_str)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("#### Recent Validated Detections")
        recent = records[:10]
        if recent:
            st.dataframe(_records_to_dataframe(recent), use_container_width=True, hide_index=True)
        else:
            st.info(
                "No detections recorded yet in this session. Use **Upload Media** or **Live Detection (Browser Camera Snapshot)** to test real bus and plate recognition."
                if cloud_mode
                else "No detections recorded yet in `data/transit_detect.db`. Run Live Detection or Upload Media to record verified bus detections."
            )

    with col_right:
        st.markdown("#### Source Breakdown & Privacy")
        db_label = "Isolated ephemeral session DB" if cloud_mode else f"`{db.db_path}`"
        st.markdown(
            f"""
            - **Live Camera Records:** `{metrics.live_detections}`
            - **Uploaded Media Records:** `{metrics.uploaded_detections}`
            - **Other / CLI Sample Records:** `{metrics.total_detections - metrics.live_detections - metrics.uploaded_detections}`
            - **Database Scope:** {db_label}
            - **Raw Frame Saving:** `Disabled (privacy default)`
            """
        )


def _render_live_page(
    db: DetectionDatabase,
    bus_conf: float,
    plate_conf: float,
    ocr_conf: float,
    confirm_frames: int,
    cooldown_sec: float,
    frame_skip: int,
    audio_enabled: bool,
    audio_muted: bool,
    voice_rate: int,
    voice_volume: float,
    cloud_mode: bool = False,
) -> None:
    """Page 2: Non-freezing live / browser camera detection with safe cleanup."""
    st.markdown(
        '<h3>Live Camera Detection <span class="td-badge-live">LIVE FEED</span></h3>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Supports browser camera snapshots (`st.camera_input`), laptop/USB webcams (local desktop), authorized RTSP/HTTP streams, and video files."
    )

    source_options = (
        [
            "Browser Camera Snapshot (Web)",
            "Authorized IP Stream (RTSP / HTTP)",
            "Local Video File",
            "Laptop Webcam (Index 0)",
            "External USB Camera",
        ]
        if cloud_mode
        else [
            "Laptop Webcam (Index 0)",
            "Browser Camera Snapshot (Web)",
            "External USB Camera",
            "Authorized IP Stream (RTSP / HTTP)",
            "Local Video File",
        ]
    )
    source_mode = st.selectbox("Video Source Type", options=source_options)

    if source_mode == "Browser Camera Snapshot (Web)":
        save_browser_db = st.checkbox("Save validated snapshot plates to session history", value=True)
        captured = st.camera_input("Capture approaching bus image from your browser camera")
        if captured is None:
            st.info("Grant browser camera permission and click **Take Photo** to run real bus & plate recognition.")
            return

        try:
            raw_bytes = np.frombuffer(captured.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR) if raw_bytes.size > 0 else None
        except Exception:
            frame = None
        if frame is None or frame.size == 0:
            st.error("Unable to decode the captured browser camera image.")
            return

        try:
            with st.spinner("Loading AI models (downloaded once & cached) and running inference..."):
                bus_det, plate_det, ocr_eng = _load_models(bus_conf, plate_conf, ocr_conf)
                announcer = _sync_audio_worker(
                    audio_enabled, audio_muted, voice_rate, voice_volume, cloud_mode=cloud_mode
                )
                audio_label = (
                    "OFF"
                    if not audio_enabled
                    else ("MUTED" if audio_muted else ("BROWSER ON" if cloud_mode else "ON"))
                )
                tracker = PlateConfirmationTracker(required_confirmations=1, window_size=1)
                dedup = DuplicateDetectionFilter(cooldown_seconds=cooldown_sec)
                monitor = PerformanceMonitor()
                result = analyze_frame_with_pipeline(
                    frame=frame,
                    bus_detector=bus_det,
                    plate_detector=plate_det,
                    ocr_engine=ocr_eng,
                    tracker=tracker,
                    monitor=monitor,
                    source_label="live:browser_camera",
                    dedup_filter=dedup,
                    announcer=announcer,
                    database=db if save_browser_db else None,
                    cooldown_seconds=cooldown_sec,
                    is_single_image=True,
                    audio_status=audio_label,
                )
        except (ModelDownloadError, BusDetectorError, PlateDetectorError, OcrEngineError, ValueError) as exc:
            st.error(f"Model or inference unavailable: {exc}")
            return

        st.session_state["last_snapshot"] = result.snapshot
        st.session_state["last_session_origin"] = "Live Camera (Browser)"
        disp_bgr = resize_frame_to_fit(result.annotated_bgr, 960, 540)
        st.image(cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        _render_perf_metrics(result.snapshot)
        _render_frame_detections(result, is_single_image=True)
        _trigger_browser_tts(
            result.newly_accepted_plates,
            audio_enabled,
            audio_muted,
            voice_rate,
            voice_volume,
            cloud_mode,
            announcer,
        )
        if result.newly_accepted_plates:
            st.success(f"Validated & announced: {', '.join(result.newly_accepted_plates)}")
        gc.collect()
        return

    camera_source: str = "0"
    source_tag: str = "live:0"
    stream_authorized: bool = True

    if source_mode == "Laptop Webcam (Index 0)":
        if cloud_mode:
            st.warning(
                "Hardware webcam index `0` accesses devices attached to the remote server, not your browser. "
                "Use **Browser Camera Snapshot (Web)** above or **Upload Media** on Streamlit Cloud."
            )
        camera_source = "0"
        source_tag = "live:0"
    elif source_mode == "External USB Camera":
        if cloud_mode:
            st.warning(
                "USB camera indices are only available when running Transit Detect AI locally on Windows."
            )
        u1, u2 = st.columns([2, 1])
        usb_idx = u1.number_input("USB Camera Index", min_value=0, max_value=10, value=1, step=1)
        if u2.button("Scan Indices (0-3)", use_container_width=True):
            found = probe_available_cameras(max_index=3)
            st.session_state["probed_cameras"] = found
        if "probed_cameras" in st.session_state:
            probed = st.session_state["probed_cameras"]
            st.caption(
                f"Detected openable camera index/indices: `{probed}`"
                if probed
                else "No local/USB camera indices responded during scan (0-3)."
            )
        camera_source = str(int(usb_idx))
        source_tag = f"usb:{int(usb_idx)}"
    elif source_mode == "Authorized IP Stream (RTSP / HTTP)":
        camera_source = st.text_input(
            "Authorized IP Camera Stream URL",
            placeholder="rtsp://192.168.1.50:554/stream1",
        ).strip()
        stream_authorized = st.checkbox(
            "I confirm this IP camera stream is explicitly authorized for monitoring",
            value=False,
        )
        source_tag = f"ip:{redact_source_credentials(camera_source)}" if camera_source else "ip:unset"
    else:
        camera_source = st.text_input(
            "Local Recorded Video Path",
            value="data/london_bus_sample.webm",
        ).strip()
        source_tag = f"file:{Path(camera_source).name}" if camera_source else "file:unset"

    c_save, c_btn1, c_btn2 = st.columns([2, 1, 1])
    save_live_db = c_save.checkbox("Save confirmed plates to SQLite", value=True)
    c_btn1.button(
        "Start Detection",
        type="primary",
        disabled=st.session_state["live_running"],
        on_click=_start_live_callback,
        use_container_width=True,
    )
    c_btn2.button(
        "Stop Detection",
        disabled=not st.session_state["live_running"],
        on_click=_stop_live_callback,
        use_container_width=True,
    )

    if not st.session_state["live_running"]:
        _release_active_camera()
        st.info("Source is idle. Select a source and click **Start Detection** to begin inference.")
        _render_perf_metrics(st.session_state.get("last_snapshot"))
        return

    if source_mode == "Authorized IP Stream (RTSP / HTTP)" and not stream_authorized:
        st.session_state["live_running"] = False
        st.error("Explicit authorization confirmation is required before connecting to an IP stream.")
        return

    try:
        validate_camera_source(camera_source)
    except CameraError as exc:
        st.session_state["live_running"] = False
        st.error(f"Invalid source configuration: {exc}")
        return

    # Always release any stale handle before opening a new capture.
    _release_active_camera()

    try:
        with st.spinner("Loading AI models (downloaded once & cached)..."):
            bus_det, plate_det, ocr_eng = _load_models(bus_conf, plate_conf, ocr_conf)
            announcer = _sync_audio_worker(
                audio_enabled, audio_muted, voice_rate, voice_volume, cloud_mode=cloud_mode
            )
    except (ModelDownloadError, BusDetectorError, PlateDetectorError, OcrEngineError, ValueError) as exc:
        st.session_state["live_running"] = False
        st.error(f"Model initialization failed: {exc}")
        return

    cfg = load_config()
    tracker = PlateConfirmationTracker(
        required_confirmations=max(1, confirm_frames),
        window_size=max(confirm_frames, cfg.ocr_confirmation_window),
    )
    dedup = DuplicateDetectionFilter(cooldown_seconds=cooldown_sec)
    monitor = PerformanceMonitor()
    ocr_cache = PlateOcrCache(ttl_seconds=2.0, max_skips=8, cache_rejected=True)
    confirmed_history: set[str] = set()

    audio_label = (
        "OFF"
        if not audio_enabled
        else (
            "MUTED"
            if audio_muted
            else ("BROWSER ON" if cloud_mode else ("ON" if (announcer and announcer.is_available) else "BROWSER/OFF"))
        )
    )

    frame_placeholder = st.empty()
    metrics_placeholder = st.empty()
    table_placeholder = st.empty()
    status_placeholder = st.empty()
    tts_placeholder = st.empty()

    cam = CameraCapture(source=camera_source)
    try:
        with st.spinner(f"Opening camera source {redact_source_credentials(camera_source)!r}..."):
            cam.open()
        st.session_state["active_camera"] = cam
        step = max(1, int(frame_skip))
        frame_idx = 0
        last_result: FrameAnalysisResult | None = None

        while st.session_state.get("live_running", False):
            frame = cam.read_frame(allow_eof=cam.is_file_source)
            if frame is None:
                if frame_idx == 0:
                    st.error("The selected video file is empty or corrupted (0 readable frames).")
                else:
                    status_placeholder.info("Reached end of video stream.")
                break

            ran_inference = frame_idx % step == 0 or last_result is None
            if ran_inference:
                last_result = analyze_frame_with_pipeline(
                    frame=frame,
                    bus_detector=bus_det,
                    plate_detector=plate_det,
                    ocr_engine=ocr_eng,
                    tracker=tracker,
                    monitor=monitor,
                    source_label=source_tag,
                    dedup_filter=dedup,
                    announcer=announcer,
                    database=db if save_live_db else None,
                    cooldown_seconds=cooldown_sec,
                    is_single_image=False,
                    audio_status=audio_label,
                    ocr_cache=ocr_cache,
                    confirmed_history=confirmed_history,
                )
            else:
                monitor.record_frame()

            frame_idx += 1
            if ran_inference or frame_idx % 2 == 0:
                disp_bgr = resize_frame_to_fit(last_result.annotated_bgr, 960, 540)
                rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

            st.session_state["last_snapshot"] = last_result.snapshot
            st.session_state["last_session_origin"] = "Live Camera"

            if ran_inference:
                with metrics_placeholder.container():
                    _render_perf_metrics(last_result.snapshot)
                with table_placeholder.container():
                    _render_frame_detections(last_result, is_single_image=False)

                if last_result.newly_accepted_plates:
                    status_placeholder.success(
                        f"Confirmed & processed: {', '.join(last_result.newly_accepted_plates)}"
                    )
                    if audio_enabled and not audio_muted and (cloud_mode or announcer is None or not announcer.is_available):
                        script = build_browser_tts_script(
                            last_result.newly_accepted_plates, rate_wpm=voice_rate, volume=voice_volume
                        )
                        if script:
                            with tts_placeholder.container():
                                components.html(script, height=0)

            time.sleep(0.01)
    except CameraError as exc:
        st.error(f"Camera error: {exc}")
    except Exception as exc:
        st.error(f"Unexpected live detection error: {exc}")
    finally:
        cam.release()
        st.session_state["active_camera"] = None
        st.session_state["live_running"] = False
        gc.collect()


def _render_upload_page(
    db: DetectionDatabase,
    bus_conf: float,
    plate_conf: float,
    ocr_conf: float,
    confirm_frames: int,
    cooldown_sec: float,
    frame_skip: int,
    audio_enabled: bool,
    audio_muted: bool,
    voice_rate: int,
    voice_volume: float,
    cloud_mode: bool = False,
) -> None:
    """Page 3: Image and video upload testing clearly marked as Uploaded Media."""
    st.markdown(
        '<h3>Upload Test Media <span class="td-badge-upload">UPLOADED MEDIA</span></h3>',
        unsafe_allow_html=True,
    )
    st.info(
        "Uploaded files are treated as **Uploaded Test Media** (clearly distinguished from live camera detections in history and analytics)."
    )

    uploaded = st.file_uploader(
        "Upload a bus image (.jpg, .png, .webp) or video (.mp4, .webm, .avi, .mov)",
        type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "webm", "avi", "mov", "mkv"],
    )
    save_uploads = st.checkbox(
        "Save validated plates from uploaded media to SQLite (tagged as upload:<filename>)",
        value=cloud_mode,
    )

    if uploaded is None:
        st.caption("Upload an Indian bus photo or recorded transit clip to run the pipeline.")
        return

    suffix = Path(uploaded.name).suffix.lower()
    source_tag = f"upload:{Path(uploaded.name).name}"

    if suffix in IMAGE_SUFFIXES:
        try:
            raw_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR) if raw_bytes.size > 0 else None
        except Exception:
            frame = None
        if frame is None or frame.size == 0:
            st.error("Unable to decode the uploaded image file (empty or corrupted media).")
            return

        if st.button("Run Detection on Uploaded Image", type="primary"):
            try:
                with st.spinner("Loading AI models & running bus, plate, and OCR inference on CPU..."):
                    bus_det, plate_det, ocr_eng = _load_models(bus_conf, plate_conf, ocr_conf)
                    announcer = _sync_audio_worker(
                        audio_enabled, audio_muted, voice_rate, voice_volume, cloud_mode=cloud_mode
                    )
                    tracker = PlateConfirmationTracker(required_confirmations=1, window_size=1)
                    dedup = DuplicateDetectionFilter(cooldown_seconds=cooldown_sec)
                    monitor = PerformanceMonitor()
                    audio_label = (
                        "OFF"
                        if not audio_enabled
                        else ("MUTED" if audio_muted else ("BROWSER ON" if cloud_mode else "ON"))
                    )
                    result = analyze_frame_with_pipeline(
                        frame=frame,
                        bus_detector=bus_det,
                        plate_detector=plate_det,
                        ocr_engine=ocr_eng,
                        tracker=tracker,
                        monitor=monitor,
                        source_label=source_tag,
                        dedup_filter=dedup,
                        announcer=announcer,
                        database=db if save_uploads else None,
                        cooldown_seconds=cooldown_sec,
                        is_single_image=True,
                        audio_status=audio_label,
                    )
            except (ModelDownloadError, BusDetectorError, PlateDetectorError, OcrEngineError, ValueError) as exc:
                st.error(f"Detection failed: {exc}")
                return

            st.session_state["last_snapshot"] = result.snapshot
            st.session_state["last_session_origin"] = "Uploaded Image"
            disp_bgr = resize_frame_to_fit(result.annotated_bgr, 960, 540)
            rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
            st.image(rgb, caption=f"Uploaded Media: {uploaded.name}", channels="RGB", use_container_width=True)
            _render_perf_metrics(result.snapshot)
            _render_frame_detections(result, is_single_image=True)
            _trigger_browser_tts(
                result.newly_accepted_plates,
                audio_enabled,
                audio_muted,
                voice_rate,
                voice_volume,
                cloud_mode,
                announcer,
            )
            if save_uploads and result.saved_record_ids:
                st.success(f"Saved {len(result.saved_record_ids)} validated record(s) to SQLite tagged `{source_tag}`.")
            gc.collect()
        return

    if suffix in VIDEO_SUFFIXES:
        raw_video_bytes = uploaded.getvalue()
        allowed, limit_msg = validate_uploaded_video_limits(len(raw_video_bytes), cloud_mode=cloud_mode)
        if not allowed:
            st.error(limit_msg)
            return
        if cloud_mode:
            st.caption(
                f"Cloud Demo resource cap: processes up to `{CLOUD_MAX_VIDEO_FRAMES}` frames per clip (`frame_skip` recommended >= 2 for smoother throughput)."
            )

        col_run, col_stop = st.columns(2)
        start_vid = col_run.button("Start Video Analysis", type="primary", use_container_width=True)
        stop_vid = col_stop.button("Stop Video Analysis", use_container_width=True)
        if stop_vid:
            st.session_state["upload_video_running"] = False

        if start_vid:
            st.session_state["upload_video_running"] = True
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(raw_video_bytes)
                    tmp_path = Path(tmp.name)

                with st.spinner("Loading AI models and opening uploaded video..."):
                    bus_det, plate_det, ocr_eng = _load_models(bus_conf, plate_conf, ocr_conf)
                    announcer = _sync_audio_worker(
                        audio_enabled, audio_muted, voice_rate, voice_volume, cloud_mode=cloud_mode
                    )
                    cfg = load_config()
                    tracker = PlateConfirmationTracker(
                        required_confirmations=max(1, confirm_frames),
                        window_size=max(confirm_frames, cfg.ocr_confirmation_window),
                    )
                    dedup = DuplicateDetectionFilter(cooldown_seconds=cooldown_sec)
                    monitor = PerformanceMonitor()
                    ocr_cache = PlateOcrCache(ttl_seconds=2.0, max_skips=8, cache_rejected=True)
                    confirmed_history: set[str] = set()
                    audio_label = (
                        "OFF"
                        if not audio_enabled
                        else ("MUTED" if audio_muted else ("BROWSER ON" if cloud_mode else "ON"))
                    )

                frame_slot = st.empty()
                metrics_slot = st.empty()
                table_slot = st.empty()
                tts_slot = st.empty()
                step = max(1, int(frame_skip))
                frame_idx = 0
                last_result: FrameAnalysisResult | None = None

                with CameraCapture(source=str(tmp_path)) as vid:
                    while st.session_state.get("upload_video_running", False):
                        if cloud_mode and frame_idx >= CLOUD_MAX_VIDEO_FRAMES:
                            st.info(
                                f"Reached cloud demo clip limit ({CLOUD_MAX_VIDEO_FRAMES} frames). Run locally to process unlimited video length."
                            )
                            break
                        frame = vid.read_frame(allow_eof=True)
                        if frame is None:
                            if frame_idx == 0:
                                st.error("The uploaded video is empty or corrupted (0 readable frames).")
                            else:
                                st.info("Completed processing uploaded video.")
                            break
                        ran_inference = frame_idx % step == 0 or last_result is None
                        if ran_inference:
                            last_result = analyze_frame_with_pipeline(
                                frame=frame,
                                bus_detector=bus_det,
                                plate_detector=plate_det,
                                ocr_engine=ocr_eng,
                                tracker=tracker,
                                monitor=monitor,
                                source_label=source_tag,
                                dedup_filter=dedup,
                                announcer=announcer,
                                database=db if save_uploads else None,
                                cooldown_seconds=cooldown_sec,
                                is_single_image=False,
                                audio_status=audio_label,
                                ocr_cache=ocr_cache,
                                confirmed_history=confirmed_history,
                            )
                        else:
                            monitor.record_frame()

                        frame_idx += 1
                        if ran_inference or frame_idx % 2 == 0:
                            disp_bgr = resize_frame_to_fit(last_result.annotated_bgr, 960, 540)
                            rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
                            frame_slot.image(rgb, channels="RGB", use_container_width=True)
                        st.session_state["last_snapshot"] = last_result.snapshot
                        st.session_state["last_session_origin"] = "Uploaded Video"

                        if ran_inference:
                            with metrics_slot.container():
                                _render_perf_metrics(last_result.snapshot)
                            with table_slot.container():
                                _render_frame_detections(last_result, is_single_image=False)
                            if (
                                last_result.newly_accepted_plates
                                and audio_enabled
                                and not audio_muted
                                and (cloud_mode or announcer is None or not announcer.is_available)
                            ):
                                script = build_browser_tts_script(
                                    last_result.newly_accepted_plates,
                                    rate_wpm=voice_rate,
                                    volume=voice_volume,
                                )
                                if script:
                                    with tts_slot.container():
                                        components.html(script, height=0)
                        time.sleep(0.01)
            except (CameraError, ModelDownloadError, BusDetectorError, PlateDetectorError, OcrEngineError, ValueError) as exc:
                st.error(f"Uploaded video error: {exc}")
            finally:
                st.session_state["upload_video_running"] = False
                if tmp_path is not None and tmp_path.exists():
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                gc.collect()


def _render_history_page(db: DetectionDatabase, cloud_mode: bool = False) -> None:
    """Page 4: SQLite detection history search, date filter, delete, and CSV export."""
    st.subheader("Detection History (Session SQLite)" if cloud_mode else "Detection History (Local SQLite)")
    if cloud_mode:
        st.caption(
            "History is isolated to your current browser session in ephemeral storage and resets when the container restarts. Export CSV to keep a permanent copy."
        )

    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    search_text = f1.text_input("Search Registration Number", placeholder="e.g. KA01")
    use_date_filter = f2.checkbox("Filter by Date", value=False)
    start_d = f3.date_input("From Date", value=date.today(), disabled=not use_date_filter)
    end_d = f4.date_input("To Date", value=date.today(), disabled=not use_date_filter)

    origin_filter = st.selectbox(
        "Filter by Source Origin",
        options=["All", "Live Camera", "Uploaded Media", "CLI / Sample Media", "Other"],
    )

    try:
        records = db.list_detections(
            search_query=search_text or None,
            start_date=start_d.strftime("%Y-%m-%d") if use_date_filter else None,
            end_date=end_d.strftime("%Y-%m-%d") if use_date_filter else None,
            limit=5000,
        )
    except DatabaseError as exc:
        st.error(f"Failed to query SQLite database: {exc}")
        return

    if origin_filter != "All":
        records = [r for r in records if classify_source_origin(r.source) == origin_filter]

    if not records:
        st.info("No detection records match the current search or date filters.")
        return

    df = _records_to_dataframe(records)
    st.caption(f"Showing **{len(records)}** verified detection record(s) from `{db.db_path}`.")
    st.dataframe(df, use_container_width=True, hide_index=True)

    c_dl, c_del_id, c_del_btn, c_prune = st.columns([1.4, 1.2, 1, 1.4])
    c_dl.download_button(
        label="Download History CSV",
        data=records_to_csv_bytes(records),
        file_name=f"transit_detect_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    available_ids = [r.id for r in records]
    selected_id = c_del_id.selectbox("Select Record ID to Delete", options=available_ids)
    if c_del_btn.button("Delete Record", use_container_width=True):
        if db.delete_detection(int(selected_id)):
            st.success(f"Deleted record #{selected_id}.")
            st.rerun()
        else:
            st.warning(f"Record #{selected_id} was not found.")

    cfg = load_config()
    if c_prune.button(
        f"Prune > {cfg.db_retention_days} Days Old",
        use_container_width=True,
    ):
        removed = db.delete_older_than(days=cfg.db_retention_days)
        st.success(f"Removed {removed} expired record(s) older than {cfg.db_retention_days} days.")
        st.rerun()

    if cloud_mode:
        if st.button("Reset My Session History", use_container_width=False):
            deleted = db.clear_all()
            st.success(f"Cleared {deleted} record(s) from your current session database.")
            st.rerun()


def _render_analytics_page(db: DetectionDatabase) -> None:
    """Page 5: Genuine SQLite analytics charts and measured performance."""
    st.subheader("Analytics & Performance Monitoring")

    records = db.list_detections(limit=10000)
    st.markdown("#### Latest Detection Session Telemetry (Measured CPU Metrics)")
    origin_note = st.session_state.get("last_session_origin")
    if origin_note:
        st.caption(f"Last measured session type: **{origin_note}**")
    _render_perf_metrics(st.session_state.get("last_snapshot"))

    st.divider()
    st.markdown("#### Historical Bus Analytics (From SQLite Records)")
    if not records:
        st.info("No SQLite records available yet to generate analytics charts.")
        return

    analytics = build_analytics_data(records)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Detections by Date**")
        date_df = pd.DataFrame(analytics["detections_by_date"]).set_index("Date")
        st.bar_chart(date_df, color="#00D4FF")

    with c2:
        st.markdown("**Detections by Bus Registration**")
        bus_df = pd.DataFrame(analytics["top_buses"]).set_index("Registration")[["Detections"]]
        st.bar_chart(bus_df, color="#00B4D8")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Source Origin Breakdown**")
        origin_df = pd.DataFrame(analytics["origin_breakdown"])
        st.dataframe(origin_df, use_container_width=True, hide_index=True)

    with c4:
        st.markdown("**Average Confidence Scores Across Stored Records**")
        b_avg = analytics["avg_bus_conf"]
        p_avg = analytics["avg_plate_conf"]
        o_avg = analytics["avg_ocr_conf"]
        conf_rows = [
            {"Stage": "Bus Detection (YOLOv8n)", "Avg Score": f"{b_avg:.3f}" if b_avg is not None else "—"},
            {"Stage": "Plate Localization (YOLOv9 ONNX)", "Avg Score": f"{p_avg:.3f}" if p_avg is not None else "—"},
            {"Stage": "OCR Recognition (RapidOCR)", "Avg Score": f"{o_avg:.3f}" if o_avg is not None else "—"},
        ]
        st.dataframe(pd.DataFrame(conf_rows), use_container_width=True, hide_index=True)


def _render_about_page() -> None:
    """Page 6: Project documentation, workflow, and architecture overview."""
    st.subheader("About Transit Detect AI")
    st.markdown(
        """
        **Transit Detect AI** is a CPU-first computer vision application built in Python 3.11.9 for real-time bus identification and offline commuter audio announcements at bus stops.

        ### Pipeline Workflow
        1. **Video / Image Capture (`src/camera.py`):** Captures webcam or uploaded media frames safely with clean resource release.
        2. **Bus Detection (`src/detector.py`):** Runs **Ultralytics YOLOv8n** (COCO class `5` = `bus`) on CPU to isolate bus regions and ignore unrelated vehicles.
        3. **Number Plate Localization (`src/plate_detector.py`):** Runs **YOLOv9-Tiny ONNX** (`onnxruntime` CPU) strictly inside detected bus bounding boxes.
        4. **OCR & Indian Format Validation (`src/ocr_engine.py`, `src/validator.py`):** Upscales and CLAHE-enhances plate crops, extracts text via **RapidOCR (PP-OCRv4 ONNX)**, normalizes without guessing characters, validates Indian state/UT & BH patterns, and confirms across multiple video frames.
        5. **Duplicate Cooldown & Offline / Browser Audio (`src/duplicate_filter.py`, `src/audio.py`, `src/cloud_utils.py`):** Suppresses duplicate alerts within a configurable cooldown window and speaks confirmed plates individually (`"Bus K A 0 1 F A 1 7 6 2"`) via a background **pyttsx3** SAPI5 worker on Windows or the browser **Web Speech API** in cloud mode.
        6. **SQLite History & Cloud Isolation (`src/database.py`, `src/cloud_utils.py`):** Stores confirmed metadata locally in `data/transit_detect.db` (or in an isolated, ephemeral per-visitor session DB on Streamlit Community Cloud) using parameterized SQL without saving raw frames or plate crops by default.

        ### Privacy & Licensing Notes
        - **Privacy:** No facial recognition, no cloud uploads, and no raw video frame saving by default.
        - **Licensing:** Ultralytics `yolov8n.pt` is **AGPL-3.0**; `onnxruntime` and `yolo-v9-t-384-license-plates-end2end.onnx` are **MIT**; `rapidocr-onnxruntime` is **Apache-2.0**.
        """
    )


def main() -> None:
    """Render the Transit Detect AI Streamlit dashboard."""
    configure_cloud_runtime_env()
    _init_session_state()
    _inject_custom_styles()
    cfg = load_config()
    cloud_mode = is_cloud_environment()
    db_path = get_visitor_db_path(
        session_id=str(st.session_state["visitor_session_id"]),
        configured_db_path=cfg.db_path,
        cloud_mode=cloud_mode,
    )
    try:
        db = DetectionDatabase(db_path)
        db.initialize()
    except DatabaseError as exc:
        st.error(f"Database initialization failed ({db_path}): {exc}")
        return

    st.markdown(
        """
        <div class="td-hero">
            <p class="td-hero-title">Transit Detect <span class="td-accent">AI</span></p>
            <p class="td-hero-sub">Real-Time Bus Detection, Indian Number Plate OCR, Offline/Browser Audio &amp; SQLite Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## Navigation")
        if cloud_mode:
            st.caption("🌐 **Cloud Demo Mode** (isolated visitor session & browser TTS)")
        page = st.radio(
            "Select View",
            options=[
                "Overview",
                "Live Detection",
                "Upload Media",
                "Detection History",
                "Analytics & Performance",
                "About & Workflow",
            ],
            label_visibility="collapsed",
        )

        # Release webcam automatically if user navigates away from Live Detection.
        if page != "Live Detection" and st.session_state.get("live_running", False):
            _stop_live_callback()

        st.divider()
        st.markdown("### Audio & Cooldown")
        audio_enabled = st.toggle("Enable Audio Announcements", value=cfg.audio_enabled)
        audio_muted = st.toggle("Mute Audio", value=cfg.audio_muted, disabled=not audio_enabled)
        voice_rate = st.slider("Speech Rate (WPM)", 110, 240, int(cfg.audio_rate), 5)
        voice_volume = st.slider("Voice Volume", 0.0, 1.0, float(cfg.audio_volume), 0.1)
        cooldown_sec = st.slider(
            "Duplicate Cooldown (s)",
            0.0,
            120.0,
            float(cfg.duplicate_cooldown_seconds),
            5.0,
        )

        st.divider()
        st.markdown("### Inference Thresholds")
        bus_conf = st.slider("Bus Confidence", 0.15, 0.95, float(cfg.bus_confidence_threshold), 0.05)
        plate_conf = st.slider("Plate Confidence", 0.10, 0.90, float(cfg.plate_confidence_threshold), 0.05)
        ocr_conf = st.slider("OCR Confidence Floor", 0.30, 0.95, float(cfg.ocr_confidence_threshold), 0.05)
        confirm_frames = st.slider("Video Confirm Frames", 1, 6, int(cfg.ocr_confirmation_frames), 1)
        frame_skip = st.slider("Frame Skip (every N)", 1, 5, int(cfg.frame_skip), 1)

    if page == "Overview":
        _render_overview_page(db, cloud_mode=cloud_mode)
    elif page == "Live Detection":
        _render_live_page(
            db=db,
            bus_conf=bus_conf,
            plate_conf=plate_conf,
            ocr_conf=ocr_conf,
            confirm_frames=confirm_frames,
            cooldown_sec=cooldown_sec,
            frame_skip=frame_skip,
            audio_enabled=audio_enabled,
            audio_muted=audio_muted,
            voice_rate=voice_rate,
            voice_volume=voice_volume,
            cloud_mode=cloud_mode,
        )
    elif page == "Upload Media":
        _render_upload_page(
            db=db,
            bus_conf=bus_conf,
            plate_conf=plate_conf,
            ocr_conf=ocr_conf,
            confirm_frames=confirm_frames,
            cooldown_sec=cooldown_sec,
            frame_skip=frame_skip,
            audio_enabled=audio_enabled,
            audio_muted=audio_muted,
            voice_rate=voice_rate,
            voice_volume=voice_volume,
            cloud_mode=cloud_mode,
        )
    elif page == "Detection History":
        _render_history_page(db, cloud_mode=cloud_mode)
    elif page == "Analytics & Performance":
        _render_analytics_page(db)
    else:
        _render_about_page()


if __name__ == "__main__":
    main()
