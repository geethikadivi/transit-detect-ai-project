"""ONNX Runtime CPU number plate detection inside detected bus regions."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from src.detector import BusDetection

logger = logging.getLogger(__name__)


class PlateDetectorError(RuntimeError):
    """Base error raised for plate detection initialization or inference failures."""


class PlateModelNotFoundError(PlateDetectorError, FileNotFoundError):
    """Raised when the required local ONNX plate model file does not exist."""


@dataclass(frozen=True)
class PlateDetection:
    """Single detected number plate bounding box mapped to original frame coordinates."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original frame pixels
    confidence: float
    bus_index: int = 0
    class_id: int = 0
    class_name: str = "plate"


def letterbox_image(
    image: np.ndarray,
    new_shape: tuple[int, int] | int = 384,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Resize and pad an image to ``new_shape`` while preserving aspect ratio."""
    height, width = image.shape[:2]
    if isinstance(new_shape, int):
        target_h, target_w = new_shape, new_shape
    else:
        target_h, target_w = new_shape

    ratio = min(target_h / height, target_w / width)
    new_unpad = (max(1, int(round(width * ratio))), max(1, int(round(height * ratio))))
    dw = (target_w - new_unpad[0]) / 2.0
    dh = (target_h - new_unpad[1]) / 2.0

    resized = (
        cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        if (width, height) != new_unpad
        else image
    )

    top = max(0, int(round(dh - 0.1)))
    bottom = max(0, int(round(dh + 0.1)))
    left = max(0, int(round(dw - 0.1)))
    right = max(0, int(round(dw + 0.1)))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    # Guard against 1-pixel rounding drift so output matches exact ONNX input dimensions.
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    return padded, (ratio, ratio), (dw, dh)


def preprocess_plate_roi(
    roi: np.ndarray,
    input_size: int = 384,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Convert a BGR bus crop into an NCHW float32 RGB tensor for YOLOv9 ONNX."""
    if roi is None or not isinstance(roi, np.ndarray) or roi.size == 0:
        raise ValueError("Input ROI must be a non-empty numpy ndarray.")

    letterboxed, ratio, padding = letterbox_image(roi, new_shape=(input_size, input_size))
    batched = cv2.dnn.blobFromImage(
        letterboxed,
        scalefactor=1.0 / 255.0,
        swapRB=True,
        crop=False,
    )
    return np.ascontiguousarray(batched, dtype=np.float32), ratio, padding


def _normalize_prediction_rows(predictions: np.ndarray) -> np.ndarray:
    """Normalize 2D or 3D end-to-end YOLOv9 ONNX output into a 2D array."""
    if predictions is None:
        return np.empty((0, 7), dtype=np.float32)

    arr = np.asarray(predictions)
    if arr.size == 0:
        return np.empty((0, 7), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 7:
        raise PlateDetectorError(
            f"Unexpected ONNX plate output shape {arr.shape}; expected (*, 7)."
        )
    return arr


def parse_plate_predictions(
    predictions: np.ndarray,
    roi_shape: tuple[int, int],
    ratio: tuple[float, float],
    padding: tuple[float, float],
    confidence_threshold: float,
    frame_offset: tuple[int, int] = (0, 0),
    frame_shape: tuple[int, int] | None = None,
    bus_index: int = 0,
) -> list[PlateDetection]:
    """Map letterboxed ONNX predictions from bus ROI back to original frame pixels."""
    rows = _normalize_prediction_rows(predictions)
    if rows.shape[0] == 0:
        return []

    roi_h, roi_w = roi_shape
    offset_x, offset_y = frame_offset
    rx, ry = ratio
    pad_x, pad_y = padding
    if rx <= 0 or ry <= 0:
        return []

    detections: list[PlateDetection] = []
    for row in rows:
        if not np.all(np.isfinite(row[:7])):
            continue

        batch_idx = int(round(float(row[0])))
        if batch_idx != 0:
            continue

        score = float(row[6])
        if score < confidence_threshold:
            continue

        cls_id = int(round(float(row[5])))
        x1_roi = max(0.0, min(float(roi_w), (float(row[1]) - pad_x) / rx))
        y1_roi = max(0.0, min(float(roi_h), (float(row[2]) - pad_y) / ry))
        x2_roi = max(0.0, min(float(roi_w), (float(row[3]) - pad_x) / rx))
        y2_roi = max(0.0, min(float(roi_h), (float(row[4]) - pad_y) / ry))

        fx1 = int(round(x1_roi)) + offset_x
        fy1 = int(round(y1_roi)) + offset_y
        fx2 = int(round(x2_roi)) + offset_x
        fy2 = int(round(y2_roi)) + offset_y

        if frame_shape is not None:
            frame_h, frame_w = frame_shape
            fx1 = max(0, min(frame_w - 1, fx1))
            fy1 = max(0, min(frame_h - 1, fy1))
            fx2 = max(0, min(frame_w - 1, fx2))
            fy2 = max(0, min(frame_h - 1, fy2))

        if fx2 <= fx1 or fy2 <= fy1:
            continue

        detections.append(
            PlateDetection(
                bbox=(fx1, fy1, fx2, fy2),
                confidence=score,
                bus_index=bus_index,
                class_id=cls_id,
                class_name="plate",
            )
        )

    return detections


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def nms_plate_detections(
    detections: Sequence[PlateDetection],
    iou_threshold: float = 0.40,
) -> list[PlateDetection]:
    """Deduplicate overlapping multi-scale plate detections by confidence score."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda det: det.confidence, reverse=True)
    kept: list[PlateDetection] = []
    for candidate in ordered:
        if all(_bbox_iou(candidate.bbox, prev.bbox) < iou_threshold for prev in kept):
            kept.append(candidate)
    return kept


class PlateDetector:
    """Detects vehicle registration plates inside cropped bus ROIs on CPU via ONNX Runtime."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.25,
        input_size: int = 384,
        enable_fallback: bool = True,
        session: Any = None,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        if input_size <= 0:
            raise ValueError("input_size must be positive.")

        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.input_size = input_size
        self.enable_fallback = enable_fallback
        self._session = session
        self._input_name: str = "images"
        self._output_name: str = "output0"

        if session is not None:
            self._configure_io_names(session)

    @property
    def is_loaded(self) -> bool:
        """Return True if the ONNX Runtime session is initialized."""
        return self._session is not None

    def _configure_io_names(self, session: Any) -> None:
        """Read input/output tensor metadata from an ONNX Runtime session."""
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or not outputs:
            raise PlateDetectorError("ONNX model must expose at least one input and output.")

        self._input_name = inputs[0].name
        self._output_name = outputs[0].name

        shape = getattr(inputs[0], "shape", None)
        if shape and len(shape) == 4:
            height, width = shape[2], shape[3]
            if isinstance(height, int) and isinstance(width, int) and height == width:
                self.input_size = height

    def load(self) -> None:
        """Load the local ONNX plate detector using CPUExecutionProvider only."""
        if self._session is not None:
            return

        if not self.model_path.is_file():
            raise PlateModelNotFoundError(
                f"Plate detection ONNX weights not found at {self.model_path}. "
                "Download the approved open-image-models ONNX file before running plate detection."
            )

        try:
            import onnxruntime as ort

            logger.info(
                "Loading ONNX plate detector from %s (provider=CPUExecutionProvider)",
                self.model_path,
            )
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
            sess_options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._configure_io_names(session)
            self._session = session
        except PlateDetectorError:
            raise
        except Exception as exc:
            raise PlateDetectorError(f"Failed to load ONNX plate detector: {exc}") from exc

    def _detect_with_threshold(
        self,
        roi: np.ndarray,
        confidence_threshold: float,
        frame_offset: tuple[int, int] = (0, 0),
        frame_shape: tuple[int, int] | None = None,
        bus_index: int = 0,
    ) -> list[PlateDetection]:
        """Run ONNX plate inference on ``roi`` with a caller-specified threshold."""
        if roi is None or not isinstance(roi, np.ndarray) or roi.size == 0:
            return []

        roi_h, roi_w = roi.shape[:2]
        if roi_h < 2 or roi_w < 2:
            return []

        if self._session is None:
            self.load()

        try:
            tensor, ratio, padding = preprocess_plate_roi(roi, input_size=self.input_size)
            raw_outputs = self._session.run([self._output_name], {self._input_name: tensor})
            predictions = raw_outputs[0] if raw_outputs else np.empty((0, 7), dtype=np.float32)
        except PlateDetectorError:
            raise
        except Exception as exc:
            raise PlateDetectorError(f"Plate detection inference failed: {exc}") from exc

        return parse_plate_predictions(
            predictions=predictions,
            roi_shape=(roi_h, roi_w),
            ratio=ratio,
            padding=padding,
            confidence_threshold=confidence_threshold,
            frame_offset=frame_offset,
            frame_shape=frame_shape,
            bus_index=bus_index,
        )

    def detect_in_roi(
        self,
        roi: np.ndarray,
        frame_offset: tuple[int, int] = (0, 0),
        frame_shape: tuple[int, int] | None = None,
        bus_index: int = 0,
    ) -> list[PlateDetection]:
        """Run number plate detection on a single cropped BGR bus ROI."""
        return self._detect_with_threshold(
            roi=roi,
            confidence_threshold=self.confidence_threshold,
            frame_offset=frame_offset,
            frame_shape=frame_shape,
            bus_index=bus_index,
        )

    @staticmethod
    def _generate_multiscale_tiles(
        bus_bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
    ) -> list[tuple[int, int, int, int]]:
        """Build overlapping horizontal sub-ROIs across the lower 60% of a large bus crop."""
        frame_h, frame_w = frame_shape
        bx1, by1, bx2, by2 = bus_bbox
        bw = bx2 - bx1
        bh = by2 - by1
        y_start = by1 + int(bh * 0.40)
        if by2 - y_start < 96:
            return []

        # Include a small horizontal context margin so plates painted near bus corners stay intact.
        pad_x = int(bw * 0.02)
        ex1 = max(0, bx1 - pad_x)
        ex2 = min(frame_w, bx2 + pad_x)
        ew = ex2 - ex1
        if ew < 96:
            return []

        cols = 4 if bw >= 1200 else (3 if bw >= 700 else 2)
        overlap = 0.35
        tile_w = ew / (cols - (cols - 1) * overlap)
        step_x = tile_w * (1.0 - overlap)

        tiles: list[tuple[int, int, int, int]] = []
        for col in range(cols):
            tx1 = max(ex1, int(round(ex1 + col * step_x)))
            tx2 = min(ex2, int(round(tx1 + tile_w)))
            if tx2 - tx1 >= 96 and tx2 <= frame_w and by2 <= frame_h:
                tiles.append((tx1, y_start, tx2, by2))
        return tiles

    def _propose_yellow_plate_crops(
        self,
        frame: np.ndarray,
        bus_bbox: tuple[int, int, int, int],
        max_crops: int = 4,
    ) -> list[tuple[int, int, int, int]]:
        """Propose compact ``input_size`` square crops around yellow commercial/painted patches."""
        frame_h, frame_w = frame.shape[:2]
        bx1, by1, bx2, by2 = bus_bbox
        bh = by2 - by1
        y_off = by1 + int(bh * 0.35)
        sub = frame[y_off:by2, bx1:bx2]
        if sub.size == 0 or sub.shape[0] < 20 or sub.shape[1] < 30:
            return []

        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([14, 90, 85]), np.array([38, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions: list[tuple[int, int, int, int, int]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 30 and h >= 20 and (w * h) >= 1200:
                regions.append((w * h, x + bx1, y + y_off, w, h))
        regions.sort(reverse=True)

        side = max(256, self.input_size)
        crops: list[tuple[int, int, int, int]] = []
        for _, gx, gy, w, h in regions[:4]:
            centers_x = (
                [gx + w // 2]
                if w <= 220
                else [gx + min(w - 60, 120), gx + max(60, w - 120)]
            )
            cy = gy + h // 2
            for cx in centers_x:
                rx1 = max(0, cx - side // 2)
                ry1 = max(0, cy - side // 2)
                rx2 = min(frame_w, rx1 + side)
                ry2 = min(frame_h, ry1 + side)
                if rx2 - rx1 >= 96 and ry2 - ry1 >= 96:
                    crops.append((rx1, ry1, rx2, ry2))
                if len(crops) >= max_crops:
                    return crops
        return crops

    @staticmethod
    def _enhance_low_contrast_roi(roi: np.ndarray) -> np.ndarray:
        """Apply mild LAB CLAHE contrast enhancement for shadowed/faded bus ROIs."""
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        enhanced_l = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((enhanced_l, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    def _detect_fallback_for_bus(
        self,
        frame: np.ndarray,
        bus_bbox: tuple[int, int, int, int],
        bus_index: int,
    ) -> list[PlateDetection]:
        """Recover small, yellow-painted, or angled plates missed by full-ROI downscaling."""
        frame_h, frame_w = frame.shape[:2]
        bx1, by1, bx2, by2 = bus_bbox
        bw = bx2 - bx1
        bh = by2 - by1

        # Skip fallback on small/clipped edge crops that already fit natively inside input_size.
        if max(bw, bh) < max(400, self.input_size + 16) or bw < 240:
            return []

        hits: list[PlateDetection] = []
        for tx1, ty1, tx2, ty2 in self._generate_multiscale_tiles(bus_bbox, (frame_h, frame_w)):
            hits.extend(
                self.detect_in_roi(
                    roi=frame[ty1:ty2, tx1:tx2],
                    frame_offset=(tx1, ty1),
                    frame_shape=(frame_h, frame_w),
                    bus_index=bus_index,
                )
            )

        for rx1, ry1, rx2, ry2 in self._propose_yellow_plate_crops(frame, bus_bbox, max_crops=4):
            hits.extend(
                self.detect_in_roi(
                    roi=frame[ry1:ry2, rx1:rx2],
                    frame_offset=(rx1, ry1),
                    frame_shape=(frame_h, frame_w),
                    bus_index=bus_index,
                )
            )

        if not hits:
            y_start = by1 + int(bh * 0.35)
            lower_roi = frame[y_start:by2, bx1:bx2]
            if lower_roi.shape[0] >= 64 and lower_roi.shape[1] >= 64:
                enhanced = self._enhance_low_contrast_roi(lower_roi)
                hits.extend(
                    self.detect_in_roi(
                        roi=enhanced,
                        frame_offset=(bx1, y_start),
                        frame_shape=(frame_h, frame_w),
                        bus_index=bus_index,
                    )
                )

        return nms_plate_detections(hits, iou_threshold=0.40)

    def detect_in_buses(
        self,
        frame: np.ndarray,
        bus_detections: Sequence[BusDetection],
        enable_fallback: bool | None = None,
    ) -> list[PlateDetection]:
        """Detect number plates strictly inside every detected bus bounding box."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")

        if not bus_detections:
            return []

        use_fallback = self.enable_fallback if enable_fallback is None else bool(enable_fallback)
        frame_h, frame_w = frame.shape[:2]
        all_plates: list[PlateDetection] = []

        for bus_idx, bus in enumerate(bus_detections):
            bx1, by1, bx2, by2 = bus.bbox
            x1 = max(0, min(frame_w - 1, int(bx1)))
            y1 = max(0, min(frame_h - 1, int(by1)))
            x2 = max(0, min(frame_w, int(bx2)))
            y2 = max(0, min(frame_h, int(by2)))

            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            bus_roi = frame[y1:y2, x1:x2]
            plates = self.detect_in_roi(
                roi=bus_roi,
                frame_offset=(x1, y1),
                frame_shape=(frame_h, frame_w),
                bus_index=bus_idx,
            )
            if not plates and use_fallback:
                plates = self._detect_fallback_for_bus(
                    frame=frame,
                    bus_bbox=(x1, y1, x2, y2),
                    bus_index=bus_idx,
                )
            else:
                plates = nms_plate_detections(plates, iou_threshold=0.40)

            all_plates.extend(plates)

        return all_plates


def draw_plate_detections(
    frame: np.ndarray,
    detections: Sequence[PlateDetection],
) -> np.ndarray:
    """Return a copy of ``frame`` with number plate boxes and confidence labels drawn."""
    annotated = frame.copy()
    frame_w = annotated.shape[1]
    scale = max(1.0, frame_w / 1280.0)
    thickness = max(2, int(round(2 * scale)))
    font_scale = 0.55 * scale
    font_thickness = max(2, int(round(2 * scale)))
    pad = max(4, int(round(4 * scale)))
    box_color = (40, 210, 60)   # Bright green in BGR (distinct from cyan bus boxes)
    text_bg = (15, 75, 25)      # Deep green in BGR
    text_color = (255, 255, 255)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

        label = f"Plate {det.confidence:.2f}"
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
