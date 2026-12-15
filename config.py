"""Centralized configuration for Transit Detect AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# COCO dataset class index 5 corresponds to 'bus'.
COCO_BUS_CLASS_ID = 5


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables with safe defaults."""

    camera_source: str = os.getenv("CAMERA_SOURCE", "0")
    bus_model_path: Path = Path(
        os.getenv("BUS_MODEL_PATH", str(MODELS_DIR / "yolov8n.pt"))
    )
    bus_confidence_threshold: float = _env_float("BUS_CONFIDENCE_THRESHOLD", 0.45)
    bus_class_id: int = _env_int("BUS_CLASS_ID", COCO_BUS_CLASS_ID)
    plate_model_path: Path = Path(
        os.getenv(
            "PLATE_MODEL_PATH",
            str(MODELS_DIR / "yolo-v9-t-384-license-plates-end2end.onnx"),
        )
    )
    plate_confidence_threshold: float = _env_float("PLATE_CONFIDENCE_THRESHOLD", 0.25)
    plate_input_size: int = _env_int("PLATE_INPUT_SIZE", 384)
    ocr_confidence_threshold: float = _env_float("OCR_CONFIDENCE_THRESHOLD", 0.70)
    ocr_min_plate_width: int = _env_int("OCR_MIN_PLATE_WIDTH", 220)
    ocr_confirmation_frames: int = max(1, _env_int("OCR_CONFIRMATION_FRAMES", 3))
    ocr_confirmation_window: int = max(1, _env_int("OCR_CONFIRMATION_WINDOW", 5))
    duplicate_cooldown_seconds: float = max(0.0, _env_float("DUPLICATE_COOLDOWN_SECONDS", 30.0))
    audio_enabled: bool = _env_bool("AUDIO_ENABLED", True)
    audio_muted: bool = _env_bool("AUDIO_MUTED", False)
    audio_rate: int = _env_int("AUDIO_RATE", 165)
    audio_volume: float = _env_float("AUDIO_VOLUME", 1.0)
    db_path: Path = Path(os.getenv("DB_PATH", str(DATA_DIR / "transit_detect.db")))
    db_retention_days: int = max(0, _env_int("DB_RETENTION_DAYS", 30))
    inference_device: str = os.getenv("INFERENCE_DEVICE", "cpu")
    inference_imgsz: int = _env_int("INFERENCE_IMGSZ", 640)
    frame_skip: int = max(1, _env_int("FRAME_SKIP", 1))


def load_config() -> AppConfig:
    """Return a fresh ``AppConfig`` instance."""
    return AppConfig(
        camera_source=os.getenv("CAMERA_SOURCE", "0"),
        bus_model_path=Path(
            os.getenv("BUS_MODEL_PATH", str(MODELS_DIR / "yolov8n.pt"))
        ),
        bus_confidence_threshold=_env_float("BUS_CONFIDENCE_THRESHOLD", 0.45),
        bus_class_id=_env_int("BUS_CLASS_ID", COCO_BUS_CLASS_ID),
        plate_model_path=Path(
            os.getenv(
                "PLATE_MODEL_PATH",
                str(MODELS_DIR / "yolo-v9-t-384-license-plates-end2end.onnx"),
            )
        ),
        plate_confidence_threshold=_env_float("PLATE_CONFIDENCE_THRESHOLD", 0.25),
        plate_input_size=_env_int("PLATE_INPUT_SIZE", 384),
        ocr_confidence_threshold=_env_float("OCR_CONFIDENCE_THRESHOLD", 0.70),
        ocr_min_plate_width=_env_int("OCR_MIN_PLATE_WIDTH", 220),
        ocr_confirmation_frames=max(1, _env_int("OCR_CONFIRMATION_FRAMES", 3)),
        ocr_confirmation_window=max(1, _env_int("OCR_CONFIRMATION_WINDOW", 5)),
        duplicate_cooldown_seconds=max(0.0, _env_float("DUPLICATE_COOLDOWN_SECONDS", 30.0)),
        audio_enabled=_env_bool("AUDIO_ENABLED", True),
        audio_muted=_env_bool("AUDIO_MUTED", False),
        audio_rate=_env_int("AUDIO_RATE", 165),
        audio_volume=_env_float("AUDIO_VOLUME", 1.0),
        db_path=Path(os.getenv("DB_PATH", str(DATA_DIR / "transit_detect.db"))),
        db_retention_days=max(0, _env_int("DB_RETENTION_DAYS", 30)),
        inference_device=os.getenv("INFERENCE_DEVICE", "cpu"),
        inference_imgsz=_env_int("INFERENCE_IMGSZ", 640),
        frame_skip=max(1, _env_int("FRAME_SKIP", 1)),
    )
