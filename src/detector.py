"""YOLOv8n bus object detection module for Transit Detect AI."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import COCO_BUS_CLASS_ID

logger = logging.getLogger(__name__)


class BusDetectorError(RuntimeError):
    """Base error raised for bus detection initialization or inference failures."""


class ModelNotFoundError(BusDetectorError, FileNotFoundError):
    """Raised when the required local model weights file does not exist."""


@dataclass(frozen=True)
class BusDetection:
    """Single detected bus bounding box and metadata."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates
    confidence: float
    class_id: int
    class_name: str = "bus"


class BusDetector:
    """Detects buses in video frames using Ultralytics YOLOv8n on CPU."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.45,
        bus_class_id: int = COCO_BUS_CLASS_ID,
        device: str = "cpu",
        imgsz: int = 640,
        model: Any = None,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.bus_class_id = bus_class_id
        self.device = device
        self.imgsz = imgsz
        self._model = model

    @property
    def is_loaded(self) -> bool:
        """Return True if the YOLO model instance has been loaded."""
        return self._model is not None

    def load(self) -> None:
        """Load the YOLOv8n model from local disk without triggering silent downloads."""
        if self._model is not None:
            return

        if not self.model_path.is_file():
            raise ModelNotFoundError(
                f"Bus detection weights not found at {self.model_path}. "
                "Download official yolov8n.pt into models/yolov8n.pt before running detection."
            )

        try:
            import torch
            from ultralytics import YOLO

            # Limit PyTorch intra-op threads to match container / hybrid CPU cores safely.
            cpu_total = os.cpu_count() or 2
            target_threads = min(6, max(1, cpu_total // 2))
            if torch.get_num_threads() > target_threads:
                torch.set_num_threads(target_threads)

            logger.info("Loading YOLOv8n bus detector from %s on device=%s", self.model_path, self.device)
            self._model = YOLO(str(self.model_path))
        except Exception as exc:
            raise BusDetectorError(f"Failed to load YOLOv8n model: {exc}") from exc

    def detect(self, frame: np.ndarray) -> list[BusDetection]:
        """Run bus-only object detection on a single BGR frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")

        if self._model is None:
            self.load()

        orig_h, orig_w = frame.shape[:2]
        infer_frame = frame
        scale_back = 1.0
        # Pre-downscale very large frames only for bus detection; plate/OCR still use full-res ROI.
        if orig_w > 1280:
            scale = 1280.0 / orig_w
            target_h = max(1, int(round(orig_h * scale)))
            infer_frame = cv2.resize(frame, (1280, target_h), interpolation=cv2.INTER_AREA)
            scale_back = orig_w / 1280.0

        try:
            results = self._model.predict(
                source=infer_frame,
                conf=self.confidence_threshold,
                classes=[self.bus_class_id],
                device=self.device,
                imgsz=self.imgsz,
                verbose=False,
            )
        except Exception as exc:
            raise BusDetectorError(f"Bus detection inference failed: {exc}") from exc

        detections = self._parse_results(results, infer_frame.shape[:2])
        if scale_back == 1.0:
            return detections

        scaled: list[BusDetection] = []
        for det in detections:
            x1 = max(0, min(orig_w - 1, int(round(det.bbox[0] * scale_back))))
            y1 = max(0, min(orig_h - 1, int(round(det.bbox[1] * scale_back))))
            x2 = max(0, min(orig_w - 1, int(round(det.bbox[2] * scale_back))))
            y2 = max(0, min(orig_h - 1, int(round(det.bbox[3] * scale_back))))
            if x2 > x1 and y2 > y1:
                scaled.append(
                    BusDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=det.confidence,
                        class_id=det.class_id,
                        class_name=det.class_name,
                    )
                )
        return scaled

    def _parse_results(
        self,
        results: Sequence[Any],
        frame_shape: tuple[int, int],
    ) -> list[BusDetection]:
        """Convert Ultralytics prediction results into clamped ``BusDetection`` objects."""
        if not results:
            return []

        height, width = frame_shape
        detections: list[BusDetection] = []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        names = getattr(result, "names", None) or {self.bus_class_id: "bus"}

        for box in boxes:
            xyxy = box.xyxy[0].tolist()
            conf = float(box.conf[0].item() if hasattr(box.conf[0], "item") else box.conf[0])
            cls_id = int(box.cls[0].item() if hasattr(box.cls[0], "item") else box.cls[0])

            if cls_id != self.bus_class_id or conf < self.confidence_threshold:
                continue

            x1 = max(0, min(width - 1, int(round(xyxy[0]))))
            y1 = max(0, min(height - 1, int(round(xyxy[1]))))
            x2 = max(0, min(width - 1, int(round(xyxy[2]))))
            y2 = max(0, min(height - 1, int(round(xyxy[3]))))

            if x2 <= x1 or y2 <= y1:
                continue

            label = str(names.get(cls_id, "bus"))
            detections.append(
                BusDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=label,
                )
            )

        return detections


def draw_bus_detections(
    frame: np.ndarray,
    detections: Sequence[BusDetection],
) -> np.ndarray:
    """Return a copy of ``frame`` with bounding boxes and confidence labels drawn."""
    annotated = frame.copy()
    frame_w = annotated.shape[1]
    scale = max(1.0, frame_w / 1280.0)
    thickness = max(2, int(round(2 * scale)))
    font_scale = 0.6 * scale
    font_thickness = max(2, int(round(2 * scale)))
    pad = max(4, int(round(4 * scale)))
    box_color = (230, 180, 0)  # Cyan-blue in BGR
    text_bg = (60, 30, 10)     # Deep navy in BGR
    text_color = (255, 255, 255)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

        label = f"{det.class_name.capitalize()} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        label_top = max(0, y1 - text_h - baseline - pad - 2)
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (x1 + text_w + (pad * 2), y1),
            text_bg,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + pad, max(text_h + 2, y1 - pad)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated
