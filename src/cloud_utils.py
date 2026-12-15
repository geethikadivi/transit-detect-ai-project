"""Cloud deployment, trusted model caching, visitor isolation, and browser TTS helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Callable, Mapping, Sequence
import urllib.request

from src.audio import format_plate_for_speech

logger = logging.getLogger(__name__)

CLOUD_MAX_UPLOAD_MB = 35
CLOUD_MAX_VIDEO_FRAMES = 300


class ModelDownloadError(RuntimeError):
    """Raised when downloading or verifying trusted model weights fails."""


@dataclass(frozen=True)
class ModelSpec:
    """Trusted remote release source and SHA256 verification metadata."""

    filename: str
    url: str
    sha256: str
    license_name: str
    description: str


TRUSTED_MODEL_SPECS: dict[str, ModelSpec] = {
    "yolov8n.pt": ModelSpec(
        filename="yolov8n.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        sha256="f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
        license_name="AGPL-3.0",
        description="Ultralytics YOLOv8n COCO pretrained weights (bus detection)",
    ),
    "yolo-v9-t-384-license-plates-end2end.onnx": ModelSpec(
        filename="yolo-v9-t-384-license-plates-end2end.onnx",
        url="https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx",
        sha256="888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
        license_name="MIT",
        description="open-image-models YOLOv9-Tiny end-to-end ONNX plate detector",
    ),
}


def is_cloud_environment(
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when running on Streamlit Community Cloud or headless Linux hosting.

    Local Windows execution stays in local mode unless ``TRANSIT_DEPLOY_MODE=cloud``
    or Streamlit Cloud environment markers are set.
    """
    env_map = os.environ if env is None else env
    override = str(env_map.get("TRANSIT_DEPLOY_MODE", "")).strip().lower()
    if override == "cloud":
        return True
    if override == "local":
        return False

    for marker in ("IS_STREAMLIT_CLOUD", "STREAMLIT_CLOUD", "STREAMLIT_SHARING_MODE"):
        val = str(env_map.get(marker, "")).strip().lower()
        if val in {"1", "true", "yes", "on", "streamlit"} or (marker == "STREAMLIT_SHARING_MODE" and bool(val)):
            return True

    if Path("/mount/src").exists():
        return True

    plat = sys.platform if platform_name is None else platform_name
    return plat != "win32"


def configure_cloud_runtime_env() -> None:
    """Ensure writable config/cache directories and conservative CPU thread caps."""
    if not os.environ.get("YOLO_CONFIG_DIR"):
        config_dir = Path(tempfile.gettempdir()) / "transit_detect_ultralytics"
        try:
            config_dir.mkdir(parents=True, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
        except OSError:
            pass

    os.environ.setdefault("YOLO_VERBOSE", "false")
    if is_cloud_environment():
        cpu_threads = str(min(2, max(1, os.cpu_count() or 2)))
        os.environ.setdefault("OMP_NUM_THREADS", cpu_threads)
        os.environ.setdefault("OPENBLAS_NUM_THREADS", cpu_threads)


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _is_dir_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".write_probe.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def resolve_writable_model_path(
    preferred_path: Path | str,
    cache_dir: Path | str | None = None,
) -> Path:
    """Return an existing local weight path or a writable destination path for caching."""
    preferred = Path(preferred_path)
    if preferred.is_file() and preferred.stat().st_size > 0:
        return preferred

    fallback_root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(tempfile.gettempdir()) / "transit_detect_models"
    )
    fallback_path = fallback_root / preferred.name
    if fallback_path.is_file() and fallback_path.stat().st_size > 0:
        return fallback_path

    if _is_dir_writable(preferred.parent):
        return preferred
    fallback_root.mkdir(parents=True, exist_ok=True)
    return fallback_path


def _default_stream_download(url: str, dest_path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Transit-Detect-AI/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response, dest_path.open("wb") as out:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            out.write(chunk)


def ensure_model_weights(
    preferred_path: Path | str,
    model_key: str,
    downloader: Callable[[str, Path], None] | None = None,
    cache_dir: Path | str | None = None,
) -> Path:
    """Ensure local model weights exist, downloading and SHA256-verifying if absent."""
    preferred = Path(preferred_path)
    target = resolve_writable_model_path(preferred, cache_dir=cache_dir)
    if target.is_file() and target.stat().st_size > 0:
        return target

    spec = TRUSTED_MODEL_SPECS.get(model_key)
    if spec is None:
        raise ModelDownloadError(
            f"Model weights {preferred} are missing and no trusted remote source is configured for {model_key!r}."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".download.tmp")
    fetch = downloader or _default_stream_download

    logger.info(
        "Downloading %s (%s) from %s to %s",
        spec.filename,
        spec.license_name,
        spec.url,
        target,
    )
    try:
        fetch(spec.url, tmp_path)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ModelDownloadError(f"Downloaded file for {spec.filename} was empty.")

        actual_sha = _compute_sha256(tmp_path)
        if actual_sha != spec.sha256.lower():
            raise ModelDownloadError(
                f"SHA256 verification failed for {spec.filename}: "
                f"expected {spec.sha256}, got {actual_sha}."
            )
        tmp_path.replace(target)
        return target
    except ModelDownloadError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Unable to download trusted model weights '{spec.filename}' from {spec.url}: {exc}"
        ) from exc


def get_visitor_db_path(
    session_id: str,
    configured_db_path: Path | str,
    cloud_mode: bool,
    env: Mapping[str, str] | None = None,
    temp_dir: Path | str | None = None,
) -> Path:
    """Return an isolated per-visitor ephemeral SQLite path in cloud mode.

    When running locally on Windows (or when ``DB_PATH`` is explicitly overridden by
    tests or deployment environment configuration), the configured path is preserved.
    """
    env_map = os.environ if env is None else env
    explicit_db = str(env_map.get("DB_PATH", "")).strip()
    if explicit_db:
        return Path(explicit_db)
    if not cloud_mode:
        return Path(configured_db_path)

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(session_id))[:32] or "visitor"
    session_root = (
        Path(temp_dir)
        if temp_dir is not None
        else Path(tempfile.gettempdir()) / "transit_detect_sessions"
    )
    session_root.mkdir(parents=True, exist_ok=True)
    return session_root / f"session_{safe_id}.db"


def validate_uploaded_video_limits(
    byte_count: int,
    cloud_mode: bool,
    max_cloud_mb: int = CLOUD_MAX_UPLOAD_MB,
) -> tuple[bool, str]:
    """Guard free-tier cloud containers against oversized uploaded video payloads."""
    if byte_count <= 0:
        return False, "Uploaded video file is empty."
    if cloud_mode:
        limit_bytes = max(1, int(max_cloud_mb)) * 1024 * 1024
        if byte_count > limit_bytes:
            size_mb = byte_count / (1024 * 1024)
            return (
                False,
                f"Uploaded video ({size_mb:.1f} MB) exceeds the {max_cloud_mb} MB "
                "free-tier cloud limit. Upload a shorter clip or run locally for larger videos.",
            )
    return True, ""


def build_browser_tts_script(
    plates: Sequence[str],
    rate_wpm: int = 165,
    volume: float = 1.0,
) -> str:
    """Build a safe Web Speech API snippet to speak validated plates in the visitor browser."""
    phrases = [format_plate_for_speech(p) for p in plates]
    phrases = [p for p in phrases if p]
    if not phrases:
        return ""

    speech_rate = round(max(0.6, min(1.8, float(rate_wpm) / 165.0)), 2)
    speech_volume = round(max(0.0, min(1.0, float(volume))), 2)
    payload = json.dumps(phrases)

    return (
        "<script>(function(){"
        "try{"
        "var synth=(window.parent&&window.parent.speechSynthesis)||window.speechSynthesis;"
        "var Utterance=(window.parent&&window.parent.SpeechSynthesisUtterance)||window.SpeechSynthesisUtterance;"
        "if(!synth||!Utterance){return;}"
        f"var phrases={payload};"
        "for(var i=0;i<phrases.length;i++){"
        "var u=new Utterance(phrases[i]);"
        "u.lang='en-IN';"
        f"u.rate={speech_rate};"
        f"u.volume={speech_volume};"
        "synth.speak(u);"
        "}"
        "}catch(e){}"
        "})();</script>"
    )
