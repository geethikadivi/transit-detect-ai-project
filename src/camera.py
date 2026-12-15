"""OpenCV camera capture and live preview utilities for Transit Detect AI."""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path
import sys
from typing import Callable, Union
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_TITLE = "Transit Detect AI - Camera Test"
ALLOWED_STREAM_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https"})


class CameraError(RuntimeError):
    """Raised when a video source cannot be opened or stops delivering frames."""


def parse_camera_source(raw_source: Union[int, str]) -> Union[int, str]:
    """Convert numeric camera strings (e.g., '0') to integer device indices."""
    if isinstance(raw_source, int):
        return raw_source
    stripped = str(raw_source).strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def redact_source_credentials(raw_source: Union[int, str]) -> str:
    """Mask embedded URL credentials before logging, displaying, or saving to SQLite."""
    if isinstance(raw_source, int):
        return str(raw_source)
    text = str(raw_source).strip()
    if "://" not in text:
        return text
    try:
        parsed = urlsplit(text)
        if parsed.username is None and parsed.password is None:
            return text
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        masked_netloc = f"***:***@{host}{port}"
        return urlunsplit((parsed.scheme, masked_netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return "<redacted-stream-url>"


def validate_camera_source(raw_source: Union[int, str]) -> Union[int, str]:
    """Validate a webcam/USB index, local video file path, or authorized IP stream URL."""
    parsed = parse_camera_source(raw_source)
    if isinstance(parsed, int):
        if parsed < 0:
            raise CameraError(f"Camera device index must be non-negative (got {parsed}).")
        return parsed

    if not parsed:
        raise CameraError("Camera source cannot be empty.")

    if "://" in parsed:
        parts = urlsplit(parsed)
        scheme = parts.scheme.lower()
        if scheme not in ALLOWED_STREAM_SCHEMES:
            raise CameraError(
                f"Unsupported stream scheme {scheme!r}. Allowed schemes: rtsp, rtsps, http, https."
            )
        if not parts.hostname:
            raise CameraError(
                f"Invalid IP stream URL {redact_source_credentials(parsed)!r}: missing hostname."
            )
        return parsed

    if not Path(parsed).is_file():
        raise CameraError(
            f"Video file not found: {parsed!r}. "
            "Verify the path or provide a numeric camera index (e.g., 0)."
        )
    return parsed


def probe_available_cameras(max_index: int = 3) -> list[int]:
    """Safely probe local/USB camera indices 0..max_index and release immediately."""
    if max_index < 0:
        raise ValueError("max_index must be non-negative.")
    available: list[int] = []
    for idx in range(max_index + 1):
        cap = None
        try:
            cap = cv2.VideoCapture(idx)
            if cap is not None and cap.isOpened():
                available.append(idx)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return available


class CameraCapture:
    """Managed wrapper around ``cv2.VideoCapture`` for safe resource cleanup."""

    def __init__(self, source: Union[int, str] = 0) -> None:
        self.source = parse_camera_source(source)
        self.display_source = redact_source_credentials(self.source)
        self._capture: cv2.VideoCapture | None = None
        self._is_stream_source = isinstance(self.source, str) and "://" in self.source
        self._is_file_source = (
            isinstance(self.source, str)
            and not self._is_stream_source
            and Path(self.source).is_file()
        )

    @property
    def is_file_source(self) -> bool:
        """Return True when the video source is a local recorded video file."""
        return self._is_file_source

    @property
    def is_stream_source(self) -> bool:
        """Return True when the video source is an authorized network stream URL."""
        return self._is_stream_source

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying OpenCV capture is open."""
        return self._capture is not None and bool(self._capture.isOpened())

    def open(self) -> None:
        """Open the configured video capture source or raise ``CameraError``."""
        if self.is_opened:
            return

        validated = validate_camera_source(self.source)
        self.source = validated
        self.display_source = redact_source_credentials(validated)
        self._is_stream_source = isinstance(self.source, str) and "://" in self.source
        self._is_file_source = (
            isinstance(self.source, str)
            and not self._is_stream_source
            and Path(self.source).is_file()
        )

        logger.info("Opening video source: %r", self.display_source)
        capture = cv2.VideoCapture(self.source)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            if self._is_stream_source:
                raise CameraError(
                    f"Unable to open camera source {self.display_source!r}. "
                    "Verify the IP stream URL, credentials, network reachability, and authorization."
                )
            raise CameraError(
                f"Unable to open camera source {self.display_source!r}. "
                "Check that your webcam or USB camera is connected, Windows Camera privacy "
                "permissions are enabled, and no other application is currently using it."
            )

        if not self._is_file_source:
            try:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

        self._capture = capture
        logger.info("Video source %r opened successfully.", self.display_source)

    def read_frame(self, allow_eof: bool = False) -> np.ndarray | None:
        """Read a single frame from the video source.

        When ``allow_eof`` is True on a recorded video file, returns ``None``
        at end-of-stream instead of raising ``CameraError``.
        """
        if not self.is_opened or self._capture is None:
            raise CameraError("Camera is not open. Call open() before reading frames.")

        ok, frame = self._capture.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            if allow_eof and self._is_file_source:
                return None
            raise CameraError(
                f"Failed to read frame from camera source {self.display_source!r}. "
                "The camera or stream may have been disconnected."
            )
        return frame

    def release(self) -> None:
        """Release the underlying ``cv2.VideoCapture`` safely."""
        if self._capture is not None:
            try:
                self._capture.release()
                logger.info("Camera source %r released.", self.display_source)
            finally:
                self._capture = None

    def __enter__(self) -> CameraCapture:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def get_max_preview_size(
    default_size: tuple[int, int] = (1152, 648),
) -> tuple[int, int]:
    """Return safe maximum (width, height) pixels for an OpenCV preview window.

    Queries the Windows desktop work area (excluding taskbar) and reserves margin
    for window title bar and borders so previews never clip off-screen.
    """
    if sys.platform == "win32":
        try:
            import ctypes.wintypes as wt

            rect = wt.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
                work_w = rect.right - rect.left
                work_h = rect.bottom - rect.top
                if work_w > 0 and work_h > 0:
                    max_w = max(320, int(work_w * 0.92))
                    max_h = max(240, int((work_h - 48) * 0.92))
                    return max_w, max_h
        except Exception:
            pass
    return default_size


def resize_frame_to_fit(
    frame: np.ndarray,
    max_width: int,
    max_height: int,
) -> np.ndarray:
    """Proportionally downscale a frame for display only when larger than screen bounds."""
    frame_h, frame_w = frame.shape[:2]
    if frame_w <= max_width and frame_h <= max_height:
        return frame

    scale = min(max_width / frame_w, max_height / frame_h)
    target_w = max(1, int(round(frame_w * scale)))
    target_h = max(1, int(round(frame_h * scale)))
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _is_window_closed(window_title: str) -> bool:
    """Detect if the user closed the preview window via the title-bar button."""
    try:
        return cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return False


def run_camera_preview(
    source: Union[int, str] = 0,
    window_title: str = DEFAULT_WINDOW_TITLE,
    max_frames: int | None = None,
    frame_processor: Callable[[np.ndarray], np.ndarray] | None = None,
) -> int:
    """Display a live webcam or recorded video preview until Q or EOF.

    Returns:
        0 on clean exit, 1 when a camera access or frame capture error occurs.
    """
    frames_displayed = 0
    max_disp_w, max_disp_h = get_max_preview_size()
    window_sized = False
    try:
        with CameraCapture(source=source) as camera:
            cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
            logger.info("Live preview started. Press 'Q' in the video window to quit.")

            while True:
                frame = camera.read_frame(allow_eof=camera.is_file_source)
                if frame is None:
                    if frames_displayed == 0:
                        logger.error("Video file %r contained no readable frames.", camera.display_source)
                        return 1
                    logger.info("Reached end of video file %r.", camera.display_source)
                    break

                processed = (
                    frame_processor(frame) if frame_processor is not None else frame
                )
                display_frame = resize_frame_to_fit(processed, max_disp_w, max_disp_h)
                cv2.imshow(window_title, display_frame)
                if not window_sized:
                    disp_h, disp_w = display_frame.shape[:2]
                    if processed.shape[:2] != display_frame.shape[:2]:
                        cv2.resizeWindow(window_title, disp_w, disp_h)
                    window_sized = True
                frames_displayed += 1

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    logger.info("Quit key pressed. Closing camera preview.")
                    break

                if _is_window_closed(window_title):
                    logger.info("Preview window closed by user.")
                    break

                if max_frames is not None and frames_displayed >= max_frames:
                    logger.info("Reached max_frames=%d. Exiting preview.", max_frames)
                    break
        return 0
    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:  # pragma: no cover - defensive guard for unexpected GUI/OS errors
        logger.exception("Unexpected error during camera preview: %s", exc)
        return 1
    finally:
        # Always clean up OpenCV windows even if an error occurred mid-stream.
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
