"""Automated unit tests for Phase 1 camera integration (hardware mocked)."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.camera import (
    DEFAULT_WINDOW_TITLE,
    CameraCapture,
    CameraError,
    get_max_preview_size,
    parse_camera_source,
    probe_available_cameras,
    redact_source_credentials,
    resize_frame_to_fit,
    run_camera_preview,
    validate_camera_source,
)


def test_parse_camera_source_numeric_string():
    """Numeric string sources like '0' should convert to integer indices."""
    assert parse_camera_source("0") == 0
    assert parse_camera_source(" 1 ") == 1
    assert parse_camera_source(2) == 2


def test_parse_camera_source_path_or_url():
    """Non-numeric sources such as file paths or RTSP URLs remain strings."""
    assert parse_camera_source("samples/bus.mp4") == "samples/bus.mp4"


def test_camera_open_unavailable_raises_and_releases():
    """Unavailable camera raises CameraError and releases any failed capture object."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = CameraCapture(source=0)
        with pytest.raises(CameraError, match="Unable to open camera source"):
            cam.open()

    mock_cap.release.assert_called_once()
    assert not cam.is_opened


def test_camera_read_before_open_raises():
    """Reading frames before opening the camera raises CameraError."""
    cam = CameraCapture(source=0)
    with pytest.raises(CameraError, match="not open"):
        cam.read_frame()


def test_camera_read_failure_raises_and_context_manager_releases():
    """Failed frame read raises CameraError and context manager releases capture."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (False, None)

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        with pytest.raises(CameraError, match="Failed to read frame"):
            with CameraCapture(source=0) as cam:
                cam.read_frame()

    mock_cap.release.assert_called_once()


def test_run_camera_preview_quits_on_q_and_cleans_up():
    """Pressing 'q' exits cleanly (code 0), releases camera, and destroys windows."""
    fake_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)

    with (
        patch("src.camera.cv2.VideoCapture", return_value=mock_cap),
        patch("src.camera.cv2.namedWindow") as mock_named_window,
        patch("src.camera.cv2.imshow") as mock_imshow,
        patch("src.camera.cv2.waitKey", return_value=ord("q")),
        patch("src.camera.cv2.destroyAllWindows") as mock_destroy,
    ):
        exit_code = run_camera_preview(source=0)

    assert exit_code == 0
    mock_named_window.assert_called_once()
    mock_imshow.assert_called_once_with(DEFAULT_WINDOW_TITLE, fake_frame)
    mock_cap.release.assert_called_once()
    mock_destroy.assert_called_once()


def test_run_camera_preview_returns_error_when_camera_unavailable():
    """Unavailable camera returns non-zero exit code 1 and still cleans up windows."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False

    with (
        patch("src.camera.cv2.VideoCapture", return_value=mock_cap),
        patch("src.camera.cv2.destroyAllWindows") as mock_destroy,
    ):
        exit_code = run_camera_preview(source=0)

    assert exit_code == 1
    mock_cap.release.assert_called_once()
    mock_destroy.assert_called_once()


def test_missing_video_file_raises_camera_error(tmp_path):
    """Non-existent video file path raises clear CameraError."""
    missing = tmp_path / "does_not_exist.mp4"
    cam = CameraCapture(source=str(missing))
    with pytest.raises(CameraError, match="Video file not found"):
        cam.open()


def test_recorded_video_eof_exits_cleanly(tmp_path):
    """Recorded video source exits with code 0 when reaching end-of-stream."""
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake")

    fake_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = [(True, fake_frame), (False, None)]

    with (
        patch("src.camera.cv2.VideoCapture", return_value=mock_cap),
        patch("src.camera.cv2.namedWindow"),
        patch("src.camera.cv2.imshow"),
        patch("src.camera.cv2.waitKey", return_value=255),
        patch("src.camera.cv2.destroyAllWindows"),
    ):
        exit_code = run_camera_preview(source=str(video_file))

    assert exit_code == 0
    mock_cap.release.assert_called_once()


def test_resize_frame_to_fit_preserves_aspect_ratio_and_small_frames():
    """Display resizing shrinks oversized frames proportionally without altering small ones."""
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert resize_frame_to_fit(small, 1152, 648) is small

    large = np.zeros((3000, 4000, 3), dtype=np.uint8)
    fitted = resize_frame_to_fit(large, 1152, 648)
    assert fitted.shape[1] <= 1152
    assert fitted.shape[0] <= 648
    assert fitted.shape[1] / fitted.shape[0] == pytest.approx(4000 / 3000, rel=0.01)

    max_w, max_h = get_max_preview_size()
    assert max_w >= 320 and max_h >= 240


def test_redact_and_validate_multi_source_inputs(tmp_path):
    """Stream credentials are masked and invalid indices/schemes/URLs fail clearly."""
    masked = redact_source_credentials("rtsp://admin:secret123@192.168.1.50:554/stream1")
    assert "secret123" not in masked
    assert "admin" not in masked
    assert masked == "rtsp://***:***@192.168.1.50:554/stream1"
    assert redact_source_credentials("0") == "0"

    assert validate_camera_source("1") == 1
    assert validate_camera_source("rtsp://192.168.1.50/live") == "rtsp://192.168.1.50/live"

    vid = tmp_path / "bus.mp4"
    vid.write_bytes(b"ok")
    assert validate_camera_source(str(vid)) == str(vid)

    with pytest.raises(CameraError, match="non-negative"):
        validate_camera_source(-1)
    with pytest.raises(CameraError, match="cannot be empty"):
        validate_camera_source("   ")
    with pytest.raises(CameraError, match="Unsupported stream scheme"):
        validate_camera_source("ftp://example.com/feed")
    with pytest.raises(CameraError, match="missing hostname"):
        validate_camera_source("rtsp:///stream")


def test_probe_available_cameras_releases_all_handles():
    """Probing local/USB indices returns openable indices and releases every capture."""
    cap0 = MagicMock()
    cap0.isOpened.return_value = True
    cap1 = MagicMock()
    cap1.isOpened.return_value = False
    cap2 = MagicMock()
    cap2.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", side_effect=[cap0, cap1, cap2]):
        found = probe_available_cameras(max_index=2)

    assert found == [0, 2]
    cap0.release.assert_called_once()
    cap1.release.assert_called_once()
    cap2.release.assert_called_once()


def test_ip_stream_capture_masks_credentials_and_handles_disconnect():
    """Authorized IP streams mark is_stream_source and release cleanly on drop."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (False, None)

    raw_url = "rtsp://operator:topsecret@10.0.0.25:554/cam"
    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = CameraCapture(source=raw_url)
        assert cam.is_stream_source is True
        assert "topsecret" not in cam.display_source
        with cam:
            with pytest.raises(CameraError, match="Failed to read frame") as exc_info:
                cam.read_frame(allow_eof=True)
            assert "topsecret" not in str(exc_info.value)

    mock_cap.release.assert_called_once()
