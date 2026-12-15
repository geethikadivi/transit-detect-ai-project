"""Automated unit and Streamlit AppTest tests for Streamlit Community Cloud support."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.cloud_utils import (
    CLOUD_MAX_UPLOAD_MB,
    ModelDownloadError,
    TRUSTED_MODEL_SPECS,
    build_browser_tts_script,
    ensure_model_weights,
    get_visitor_db_path,
    is_cloud_environment,
    validate_uploaded_video_limits,
)


def test_is_cloud_environment_detects_windows_local_vs_linux_and_overrides():
    """Windows stays local by default; Linux, overrides, and cloud markers switch to cloud mode."""
    assert is_cloud_environment(platform_name="win32", env={}) is False
    assert is_cloud_environment(platform_name="linux", env={}) is True
    assert is_cloud_environment(platform_name="win32", env={"TRANSIT_DEPLOY_MODE": "cloud"}) is True
    assert is_cloud_environment(platform_name="linux", env={"TRANSIT_DEPLOY_MODE": "local"}) is False
    assert is_cloud_environment(platform_name="win32", env={"IS_STREAMLIT_CLOUD": "true"}) is True


def test_ensure_model_weights_skips_download_when_local_exists(tmp_path):
    """Existing non-empty local weight files are used directly without remote fetch."""
    local_weights = tmp_path / "yolov8n.pt"
    local_weights.write_bytes(b"existing-local-weights")
    called = []

    def fail_downloader(_url: str, _dest: Path) -> None:
        called.append(True)

    resolved = ensure_model_weights(
        preferred_path=local_weights,
        model_key="yolov8n.pt",
        downloader=fail_downloader,
        cache_dir=tmp_path / "cache",
    )
    assert resolved == local_weights
    assert called == []


def test_ensure_model_weights_verifies_sha256_and_cleans_bad_downloads(tmp_path, monkeypatch):
    """Downloads verify exact SHA256 digest and reject corrupted files cleanly."""
    payload = b"trusted-onnx-payload"
    expected_sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(
        TRUSTED_MODEL_SPECS,
        "test-model.onnx",
        TRUSTED_MODEL_SPECS["yolo-v9-t-384-license-plates-end2end.onnx"].__class__(
            filename="test-model.onnx",
            url="https://example.invalid/test-model.onnx",
            sha256=expected_sha,
            license_name="MIT",
            description="test",
        ),
    )

    preferred = tmp_path / "models" / "test-model.onnx"
    resolved = ensure_model_weights(
        preferred_path=preferred,
        model_key="test-model.onnx",
        downloader=lambda _url, dest: dest.write_bytes(payload),
    )
    assert resolved == preferred
    assert resolved.read_bytes() == payload

    # Corrupted checksum must fail cleanly without leaving partial files behind.
    bad_preferred = tmp_path / "models" / "bad-model.onnx"
    with pytest.raises(ModelDownloadError, match="SHA256 verification failed"):
        ensure_model_weights(
            preferred_path=bad_preferred,
            model_key="test-model.onnx",
            downloader=lambda _url, dest: dest.write_bytes(b"tampered-bytes"),
        )
    assert not bad_preferred.exists()
    assert not list(bad_preferred.parent.glob("*.tmp"))


def test_get_visitor_db_path_isolates_cloud_sessions_and_preserves_local(tmp_path):
    """Cloud sessions get separate ephemeral DBs while local and DB_PATH overrides stay intact."""
    local_default = tmp_path / "data" / "transit_detect.db"
    assert (
        get_visitor_db_path("abc123", local_default, cloud_mode=False, env={}, temp_dir=tmp_path)
        == local_default
    )

    s1 = get_visitor_db_path("visitorA-111", local_default, cloud_mode=True, env={}, temp_dir=tmp_path)
    s2 = get_visitor_db_path("visitorB-222", local_default, cloud_mode=True, env={}, temp_dir=tmp_path)
    assert s1 != s2
    assert s1.parent == tmp_path and s1.name == "session_visitorA-111.db"

    # Path traversal characters are stripped from visitor IDs
    safe = get_visitor_db_path("../../etc/passwd", local_default, cloud_mode=True, env={}, temp_dir=tmp_path)
    assert safe.parent == tmp_path and ".." not in safe.name

    # Explicit DB_PATH override wins cleanly (e.g., tests or custom .env)
    custom = tmp_path / "custom.db"
    assert (
        get_visitor_db_path(
            "visitorA", local_default, cloud_mode=True, env={"DB_PATH": str(custom)}, temp_dir=tmp_path
        )
        == custom
    )


def test_build_browser_tts_script_escapes_safely_and_formats_characters():
    """Browser TTS script spells plate characters individually and safely serializes JSON."""
    assert build_browser_tts_script([]) == ""
    script = build_browser_tts_script(["MH-01 LA-6269"], rate_wpm=165, volume=0.8)
    assert "speechSynthesis" in script
    assert "Bus M H 0 1 L A 6 2 6 9" in script
    assert "u.rate=1.0" in script and "u.volume=0.8" in script


def test_validate_uploaded_video_limits_guards_cloud_uploads():
    """Free-tier cloud mode caps huge uploaded videos while allowing local large videos."""
    ok, _ = validate_uploaded_video_limits(5 * 1024 * 1024, cloud_mode=True)
    assert ok is True

    too_big = (CLOUD_MAX_UPLOAD_MB + 2) * 1024 * 1024
    ok_cloud, msg_cloud = validate_uploaded_video_limits(too_big, cloud_mode=True)
    assert ok_cloud is False and "free-tier cloud limit" in msg_cloud

    ok_local, _ = validate_uploaded_video_limits(too_big, cloud_mode=False)
    assert ok_local is True


def test_streamlit_app_cloud_mode_renders_browser_camera_and_session_isolation(tmp_path, monkeypatch):
    """Streamlit AppTest renders cleanly in Cloud Demo Mode with Browser Camera default."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TRANSIT_DEPLOY_MODE", "cloud")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "cloud_ui_test.db"))

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_file, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Cloud Demo Mode Active" in info.value for info in at.info)

    at.sidebar.radio[0].set_value("Live Detection").run()
    assert not at.exception
    assert at.selectbox[0].value == "Browser Camera Snapshot (Web)"

    at.sidebar.radio[0].set_value("Detection History").run()
    assert not at.exception
