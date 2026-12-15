"""CPU OCR engine and plate crop preprocessing for Transit Detect AI (Phase 4)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from src.plate_detector import PlateDetection
from src.validator import (
    PlateValidationResult,
    _match_with_ambiguity,
    normalize_plate_text,
    resolve_indian_plate_with_evidence,
    validate_indian_plate,
)

logger = logging.getLogger(__name__)


class OcrEngineError(RuntimeError):
    """Raised when OCR initialization or inference fails."""


@dataclass(frozen=True)
class OcrResult:
    """OCR recognition and Indian plate validation outcome for one detected plate."""

    bbox: tuple[int, int, int, int]
    bus_index: int
    detection_confidence: float
    raw_text: str
    normalized_text: str
    ocr_confidence: float
    is_valid_plate: bool
    status: str  # "valid", "rejected_low_confidence", "rejected_invalid_format", "unreadable"
    reason: str
    line_texts: tuple[str, ...] = ()
    line_confidences: tuple[float, ...] = ()
    initial_raw_text: str = ""


def preprocess_plate_for_ocr(
    plate_crop: np.ndarray,
    min_width: int = 220,
    padding: int = 16,
) -> np.ndarray:
    """Prepare a cropped BGR plate region for OCR without distorting characters.

    Upscales small crops proportionally, applies mild LAB-space CLAHE contrast
    enhancement, and pads borders so edge characters remain readable by text detection.
    """
    if plate_crop is None or not isinstance(plate_crop, np.ndarray) or plate_crop.size == 0:
        raise ValueError("plate_crop must be a non-empty numpy ndarray.")
    if min_width < 1:
        raise ValueError("min_width must be positive.")
    if padding < 0:
        raise ValueError("padding must be non-negative.")

    working = plate_crop
    if working.ndim == 2:
        working = cv2.cvtColor(working, cv2.COLOR_GRAY2BGR)

    height, width = working.shape[:2]
    if width < min_width:
        scale = min_width / max(1, width)
        target_w = max(1, int(round(width * scale)))
        target_h = max(1, int(round(height * scale)))
        working = cv2.resize(working, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

    if padding > 0:
        enhanced = cv2.copyMakeBorder(
            enhanced, padding, padding, padding, padding, cv2.BORDER_REPLICATE
        )
    return enhanced


def _deskew_crop(crop: np.ndarray, gray_ref: np.ndarray) -> np.ndarray:
    """Apply bounded affine deskew to slanted two-line or angled commercial plates."""
    _, otsu = cv2.threshold(gray_ref, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    moments = cv2.moments(255 - otsu)
    mu02 = moments.get("mu02", 0.0)
    if abs(mu02) <= 1e-2:
        return crop

    skew = max(-0.25, min(0.25, moments.get("mu11", 0.0) / mu02))
    h, w = crop.shape[:2]
    matrix = np.float32([[1.0, skew, -0.5 * skew * h], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(
        crop,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def build_alternative_ocr_preprocesses(
    plate_crop: np.ndarray,
    min_width: int = 220,
    padding: int = 16,
) -> list[tuple[str, np.ndarray]]:
    """Build ordered fallback preprocessing variants for difficult/two-line bus plates.

    Variants target foreshortened painted plates, slanted angles, blur, and low contrast:
    1. ``aspect_deskew``: Horizontal de-squeezing + affine deskew + unsharp sharpening.
    2. ``sharpened_up``: High-res LANCZOS upscaling + unsharp sharpening + mild CLAHE.
    3. ``gray_contrast``: Grayscale bilateral denoise + stronger CLAHE on de-squeezed crop.
    """
    if plate_crop is None or not isinstance(plate_crop, np.ndarray) or plate_crop.size == 0:
        raise ValueError("plate_crop must be a non-empty numpy ndarray.")

    working = plate_crop
    if working.ndim == 2:
        working = cv2.cvtColor(working, cv2.COLOR_GRAY2BGR)

    h, w = working.shape[:2]
    scale = max(1.0, float(max(min_width, 260)) / max(1, w))
    up_w = max(1, int(round(w * scale)))
    up_h = max(1, int(round(h * scale)))
    upscaled = cv2.resize(working, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)

    # Compact/square 2-line painted commercial plates often suffer horizontal foreshortening.
    aspect_ratio = w / max(1, h)
    stretch_x = 1.45 if aspect_ratio < 1.85 else 1.12
    unsqueezed_w = max(1, int(round(up_w * stretch_x)))
    unsqueezed = cv2.resize(upscaled, (unsqueezed_w, up_h), interpolation=cv2.INTER_LANCZOS4)

    gray_unsqueezed = cv2.cvtColor(unsqueezed, cv2.COLOR_BGR2GRAY)
    deskewed_color = _deskew_crop(unsqueezed, gray_unsqueezed)

    blur_ds = cv2.GaussianBlur(deskewed_color, (0, 0), 1.8)
    aspect_deskew = cv2.addWeighted(deskewed_color, 1.5, blur_ds, -0.5, 0)

    blur_up = cv2.GaussianBlur(upscaled, (0, 0), 1.8)
    sharpened = cv2.addWeighted(upscaled, 1.6, blur_up, -0.6, 0)
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    sharpened_clahe = cv2.cvtColor(
        cv2.merge((cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_ch), a_ch, b_ch)),
        cv2.COLOR_LAB2BGR,
    )

    denoised_gray = cv2.bilateralFilter(gray_unsqueezed, 5, 45, 45)
    clahe_gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(denoised_gray)
    gray_contrast = cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2BGR)

    variants: list[tuple[str, np.ndarray]] = []
    for name, img in (
        ("aspect_deskew", aspect_deskew),
        ("sharpened_up", sharpened_clahe),
        ("gray_contrast", gray_contrast),
    ):
        padded = (
            cv2.copyMakeBorder(img, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
            if padding > 0
            else img
        )
        variants.append((name, padded))
    return variants


def _box_sort_key(box: Any) -> tuple[float, float]:
    """Sort OCR polygon boxes top-to-bottom (row bands), then left-to-right."""
    try:
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        center_y = sum(ys) / len(ys)
        min_x = min(xs)
        # Quantize y slightly so slightly tilted single-line boxes stay on one line.
        return (round(center_y / 12.0), min_x)
    except Exception:
        return (0.0, 0.0)


def parse_rapidocr_output(
    raw_items: Sequence[Any] | None,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Extract ordered text lines and confidence scores from RapidOCR results."""
    if not raw_items:
        return (), ()

    valid_entries: list[tuple[tuple[float, float], str, float]] = []
    for item in raw_items:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        box, text, score = item[0], item[1], item[2]
        text_str = str(text).strip()
        try:
            conf = float(score)
        except (TypeError, ValueError):
            continue
        if not text_str or not np.isfinite(conf):
            continue
        valid_entries.append((_box_sort_key(box), text_str, max(0.0, min(1.0, conf))))

    valid_entries.sort(key=lambda entry: entry[0])
    texts = tuple(entry[1] for entry in valid_entries)
    confidences = tuple(entry[2] for entry in valid_entries)
    return texts, confidences


class PlateOcrEngine:
    """CPU-friendly OCR engine using RapidOCR (PaddleOCR PP-OCRv4 ONNX models)."""

    def __init__(
        self,
        confidence_threshold: float = 0.70,
        min_plate_width: int = 220,
        padding: int = 16,
        enable_retry: bool = True,
        ocr_runner: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        if min_plate_width < 1:
            raise ValueError("min_plate_width must be positive.")

        self.confidence_threshold = confidence_threshold
        self.min_plate_width = min_plate_width
        self.padding = padding
        self.enable_retry = enable_retry
        self._ocr_runner = ocr_runner

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying OCR engine is initialized."""
        return self._ocr_runner is not None

    def load(self) -> None:
        """Initialize RapidOCR ONNX Runtime engine on CPU."""
        if self._ocr_runner is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR

            logger.info(
                "Loading RapidOCR engine (PaddleOCR PP-OCRv4 ONNX, CPU, use_cls=False, det_limit=320/min)"
            )
            engine = RapidOCR(
                use_cls=False,
                det_limit_side_len=320,
                det_limit_type="min",
                intra_op_num_threads=min(4, max(1, os.cpu_count() or 2)),
                inter_op_num_threads=1,
            )
            self._ocr_runner = lambda img: engine(img, use_cls=False)
        except Exception as exc:
            raise OcrEngineError(f"Failed to initialize RapidOCR engine: {exc}") from exc

    def _run_ocr_on_image(self, prepared_img: np.ndarray) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """Execute underlying OCR runner safely and extract ordered lines & confidences."""
        try:
            output = self._ocr_runner(prepared_img)
            raw_items = output[0] if isinstance(output, tuple) else output
        except OcrEngineError:
            raise
        except Exception as exc:
            raise OcrEngineError(f"OCR inference failed: {exc}") from exc
        return parse_rapidocr_output(raw_items)

    def _build_failed_result(
        self,
        plate_detection: PlateDetection,
        line_texts: tuple[str, ...],
        line_confidences: tuple[float, ...],
        validator: Callable[[str], PlateValidationResult],
        initial_raw_text: str = "",
    ) -> OcrResult:
        """Construct a uniform rejected/unreadable ``OcrResult`` without guessing."""
        if not line_texts:
            return OcrResult(
                bbox=plate_detection.bbox,
                bus_index=plate_detection.bus_index,
                detection_confidence=plate_detection.confidence,
                raw_text="",
                normalized_text="",
                ocr_confidence=0.0,
                is_valid_plate=False,
                status="unreadable",
                reason="No readable text detected in plate region.",
                initial_raw_text=initial_raw_text,
            )

        raw_combined = " ".join(line_texts)
        normalized = normalize_plate_text(raw_combined)
        min_conf = min(line_confidences)
        mean_conf = sum(line_confidences) / len(line_confidences)
        first_raw = initial_raw_text or raw_combined

        if min_conf < self.confidence_threshold:
            return OcrResult(
                bbox=plate_detection.bbox,
                bus_index=plate_detection.bus_index,
                detection_confidence=plate_detection.confidence,
                raw_text=first_raw,
                normalized_text=normalized,
                ocr_confidence=mean_conf,
                is_valid_plate=False,
                status="rejected_low_confidence",
                reason=(
                    f"OCR confidence {min_conf:.2f} below threshold "
                    f"{self.confidence_threshold:.2f}."
                ),
                line_texts=line_texts,
                line_confidences=line_confidences,
                initial_raw_text=first_raw,
            )

        validation = validator(raw_combined)
        return OcrResult(
            bbox=plate_detection.bbox,
            bus_index=plate_detection.bus_index,
            detection_confidence=plate_detection.confidence,
            raw_text=first_raw,
            normalized_text=validation.normalized_text,
            ocr_confidence=mean_conf,
            is_valid_plate=False,
            status="rejected_invalid_format",
            reason=validation.reason,
            line_texts=line_texts,
            line_confidences=line_confidences,
            initial_raw_text=first_raw,
        )

    def recognize_plate(
        self,
        frame: np.ndarray,
        plate_detection: PlateDetection,
        validator: Callable[[str], PlateValidationResult] = validate_indian_plate,
    ) -> OcrResult:
        """Crop a detected plate, run primary OCR, and retry adaptively if needed."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")

        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = plate_detection.bbox
        cx1 = max(0, min(frame_w - 1, int(x1)))
        cy1 = max(0, min(frame_h - 1, int(y1)))
        cx2 = max(0, min(frame_w, int(x2)))
        cy2 = max(0, min(frame_h, int(y2)))

        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            return OcrResult(
                bbox=plate_detection.bbox,
                bus_index=plate_detection.bus_index,
                detection_confidence=plate_detection.confidence,
                raw_text="",
                normalized_text="",
                ocr_confidence=0.0,
                is_valid_plate=False,
                status="unreadable",
                reason="Plate bounding box too small to run OCR.",
            )

        if self._ocr_runner is None:
            self.load()

        # Expand crop slightly within frame bounds so tight plate boxes do not slice edge glyphs.
        box_w = cx2 - cx1
        box_h = cy2 - cy1
        margin_x = min(8, max(2, int(round(box_w * 0.04))))
        margin_y = min(8, max(2, int(round(box_h * 0.05))))
        pad_x1 = max(0, cx1 - margin_x)
        pad_y1 = max(0, cy1 - margin_y)
        pad_x2 = min(frame_w, cx2 + margin_x)
        pad_y2 = min(frame_h, cy2 + margin_y)

        crop = frame[pad_y1:pad_y2, pad_x1:pad_x2]
        prepared = preprocess_plate_for_ocr(
            crop, min_width=self.min_plate_width, padding=self.padding
        )
        line_texts, line_confidences = self._run_ocr_on_image(prepared)

        primary_raw = " ".join(line_texts)
        primary_norm = normalize_plate_text(primary_raw)
        if line_texts:
            min_conf = min(line_confidences)
            mean_conf = sum(line_confidences) / len(line_confidences)
            if min_conf >= self.confidence_threshold:
                validation = validator(primary_raw)
                if validation.is_valid:
                    return OcrResult(
                        bbox=plate_detection.bbox,
                        bus_index=plate_detection.bus_index,
                        detection_confidence=plate_detection.confidence,
                        raw_text=primary_raw,
                        normalized_text=validation.normalized_text,
                        ocr_confidence=mean_conf,
                        is_valid_plate=True,
                        status="valid",
                        reason=validation.reason,
                        line_texts=line_texts,
                        line_confidences=line_confidences,
                        initial_raw_text=primary_raw,
                    )

        # Skip heavy retries on high-confidence clearly non-plate short words, banners, or
        # unambiguous foreign plates (preserves live video FPS without dropping confusable Indian plates).
        skip_short_or_banner = bool(line_texts) and (
            (min(line_confidences) >= 0.85 and (len(primary_norm) <= 5 or len(primary_norm) >= 13))
            or (
                min(line_confidences) >= 0.90
                and 7 <= len(primary_norm) <= 11
                and not _match_with_ambiguity(primary_norm, max_edits=2)
            )
        )
        if not self.enable_retry or skip_short_or_banner:
            return self._build_failed_result(
                plate_detection,
                line_texts,
                line_confidences,
                validator,
                initial_raw_text=primary_raw,
            )

        # Run ordered alternative preprocessing passes and accumulate independent evidence.
        observations: list[tuple[str, float]] = []
        pass_details: list[tuple[str, str, tuple[str, ...], tuple[float, ...]]] = []
        if line_texts:
            observations.append((primary_raw, min(line_confidences)))
            pass_details.append(("default", primary_raw, line_texts, line_confidences))

        for method_name, alt_img in build_alternative_ocr_preprocesses(
            crop, min_width=self.min_plate_width, padding=self.padding
        ):
            alt_texts, alt_confs = self._run_ocr_on_image(alt_img)
            if not alt_texts:
                # If both initial and first alternative pass see zero text, avoid extra CPU work.
                if not observations and method_name == "aspect_deskew":
                    break
                continue

            alt_raw = " ".join(alt_texts)
            alt_min = min(alt_confs)
            alt_mean = sum(alt_confs) / len(alt_confs)
            observations.append((alt_raw, alt_min))
            pass_details.append((method_name, alt_raw, alt_texts, alt_confs))

            # Evaluate direct validator first (supports custom/injected validators cleanly).
            if alt_min >= self.confidence_threshold:
                direct_val = validator(alt_raw)
                if direct_val.is_valid:
                    transparent_raw = primary_raw or alt_raw
                    return OcrResult(
                        bbox=plate_detection.bbox,
                        bus_index=plate_detection.bus_index,
                        detection_confidence=plate_detection.confidence,
                        raw_text=transparent_raw,
                        normalized_text=direct_val.normalized_text,
                        ocr_confidence=alt_mean,
                        is_valid_plate=True,
                        status="valid",
                        reason=(
                            f"{direct_val.reason} "
                            f"[initial_ocr={primary_raw!r}; method={method_name}; "
                            f"pass_ocr={alt_raw!r}]"
                        ),
                        line_texts=alt_texts,
                        line_confidences=alt_confs,
                        initial_raw_text=transparent_raw,
                    )

            # Evaluate evidence-gated Indian character disambiguation across passes.
            if validator is validate_indian_plate and len(observations) >= 2:
                resolved = resolve_indian_plate_with_evidence(
                    observations,
                    min_confidence=self.confidence_threshold,
                    min_corroborating_passes=2,
                )
                if resolved.is_valid:
                    transparent_raw = primary_raw or resolved.raw_text
                    high_means = [
                        sum(confs) / len(confs)
                        for _m, _r, _t, confs in pass_details
                        if min(confs) >= self.confidence_threshold
                    ]
                    best_mean = max(high_means) if high_means else alt_mean
                    return OcrResult(
                        bbox=plate_detection.bbox,
                        bus_index=plate_detection.bus_index,
                        detection_confidence=plate_detection.confidence,
                        raw_text=transparent_raw,
                        normalized_text=resolved.normalized_text,
                        ocr_confidence=best_mean,
                        is_valid_plate=True,
                        status="valid",
                        reason=(
                            f"{resolved.reason} "
                            f"[initial_ocr={primary_raw!r}; method={method_name}]"
                        ),
                        line_texts=alt_texts,
                        line_confidences=alt_confs,
                        initial_raw_text=transparent_raw,
                    )

        return self._build_failed_result(
            plate_detection,
            line_texts,
            line_confidences,
            validator,
            initial_raw_text=primary_raw,
        )

    def recognize_plates(
        self,
        frame: np.ndarray,
        plate_detections: Sequence[PlateDetection],
        validator: Callable[[str], PlateValidationResult] = validate_indian_plate,
    ) -> list[OcrResult]:
        """Run OCR and Indian plate validation across all detected plate boxes."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty numpy ndarray.")
        if not plate_detections:
            return []

        return [
            self.recognize_plate(frame, detection, validator=validator)
            for detection in plate_detections
        ]


def bbox_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter_area
    return (inter_area / union) if union > 0.0 else 0.0


@dataclass
class _CachedPlateEntry:
    result: OcrResult
    timestamp: float
    skips_remaining: int


class PlateOcrCache:
    """Skips redundant CPU OCR on stationary, already-confirmed or repeated non-plate ROIs."""

    def __init__(
        self,
        ttl_seconds: float = 2.0,
        iou_threshold: float = 0.55,
        max_skips: int = 8,
        cache_rejected: bool = False,
        rejected_ttl_seconds: float = 1.0,
        max_rejected_skips: int = 4,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds < 0.0:
            raise ValueError("ttl_seconds must be non-negative.")
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0.0 and 1.0.")
        if max_skips < 0:
            raise ValueError("max_skips must be non-negative.")

        self.ttl_seconds = float(ttl_seconds)
        self.iou_threshold = float(iou_threshold)
        self.max_skips = int(max_skips)
        self.cache_rejected = bool(cache_rejected)
        self.rejected_ttl_seconds = float(rejected_ttl_seconds)
        self.max_rejected_skips = int(max_rejected_skips)
        self._clock = clock
        self._entries: dict[str, _CachedPlateEntry] = {}
        self._rejected_entries: list[_CachedPlateEntry] = []

    def lookup(
        self,
        detection: PlateDetection,
        confirmed_plates: set[str],
        now: float | None = None,
    ) -> OcrResult | None:
        """Return a cached ``OcrResult`` when ROI matches a confirmed or throttled region."""
        current = self._clock() if now is None else float(now)

        if confirmed_plates and self.max_skips > 0 and self.ttl_seconds > 0.0:
            best_key: str | None = None
            best_iou = 0.0
            expired_keys: list[str] = []

            for plate_key, entry in self._entries.items():
                if (current - entry.timestamp) >= self.ttl_seconds or entry.skips_remaining <= 0:
                    expired_keys.append(plate_key)
                    continue
                if plate_key not in confirmed_plates:
                    continue
                iou = bbox_iou(detection.bbox, entry.result.bbox)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_key = plate_key

            for k in expired_keys:
                del self._entries[k]

            if best_key is not None:
                entry = self._entries[best_key]
                entry.skips_remaining -= 1
                return replace(
                    entry.result,
                    bbox=detection.bbox,
                    bus_index=detection.bus_index,
                    detection_confidence=detection.confidence,
                )

        if self.cache_rejected and self.max_rejected_skips > 0 and self.rejected_ttl_seconds > 0.0:
            active: list[_CachedPlateEntry] = []
            matched_rejected: _CachedPlateEntry | None = None
            best_rej_iou = 0.0
            for entry in self._rejected_entries:
                if (current - entry.timestamp) >= self.rejected_ttl_seconds or entry.skips_remaining <= 0:
                    continue
                active.append(entry)
                iou = bbox_iou(detection.bbox, entry.result.bbox)
                if iou >= self.iou_threshold and iou > best_rej_iou:
                    best_rej_iou = iou
                    matched_rejected = entry
            self._rejected_entries = active

            if matched_rejected is not None:
                matched_rejected.skips_remaining -= 1
                return replace(
                    matched_rejected.result,
                    bbox=detection.bbox,
                    bus_index=detection.bus_index,
                    detection_confidence=detection.confidence,
                )

        return None

    def store(self, result: OcrResult, now: float | None = None) -> None:
        """Store a validated OCR result (or throttled invalid ROI) for spatial caching."""
        current = self._clock() if now is None else float(now)
        if result.is_valid_plate and result.normalized_text:
            self._entries[result.normalized_text] = _CachedPlateEntry(
                result=result,
                timestamp=current,
                skips_remaining=self.max_skips,
            )
            return

        if self.cache_rejected:
            self._rejected_entries = [
                e for e in self._rejected_entries
                if bbox_iou(e.result.bbox, result.bbox) < self.iou_threshold
            ]
            self._rejected_entries.append(
                _CachedPlateEntry(
                    result=result,
                    timestamp=current,
                    skips_remaining=self.max_rejected_skips,
                )
            )

    def clear(self) -> None:
        """Clear all cached plate entries."""
        self._entries.clear()
        self._rejected_entries.clear()


def draw_ocr_results(
    frame: np.ndarray,
    ocr_results: Sequence[OcrResult],
    confirmed_plates: set[str] | None = None,
) -> np.ndarray:
    """Draw validated registration strings below plate bounding boxes."""
    annotated = frame.copy()
    frame_w = annotated.shape[1]
    scale = max(1.0, frame_w / 1280.0)
    font_scale = 0.55 * scale
    font_thickness = max(2, int(round(2 * scale)))
    pad = max(4, int(round(4 * scale)))

    for res in ocr_results:
        x1, y1, x2, y2 = res.bbox
        if res.is_valid_plate:
            is_confirmed = (
                confirmed_plates is None or res.normalized_text in confirmed_plates
            )
            tag = res.normalized_text if is_confirmed else f"{res.normalized_text}?"
            label = f"{tag} ({res.ocr_confidence:.2f})"
            bg_color = (15, 95, 25) if is_confirmed else (130, 85, 10)
        elif res.status == "rejected_invalid_format":
            label = "Rejected (invalid format)"
            bg_color = (30, 35, 140)
        elif res.status == "rejected_low_confidence":
            label = "Uncertain (low conf)"
            bg_color = (20, 75, 145)
        else:
            label = "Unreadable"
            bg_color = (50, 50, 50)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        top = min(annotated.shape[0] - text_h - baseline - pad * 2, y2 + 2)
        top = max(0, top)
        bottom = min(annotated.shape[0] - 1, top + text_h + baseline + pad * 2)
        right = min(annotated.shape[1] - 1, x1 + text_w + pad * 2)
        cv2.rectangle(annotated, (x1, top), (right, bottom), bg_color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + pad, min(annotated.shape[0] - baseline - 1, top + text_h + pad)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated
