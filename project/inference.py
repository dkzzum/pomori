"""Инференс каскада: детектор соединений и бинарный ансамбль дефектов."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BINARY_DEFECTS, BINARY_THRESHOLDS
from src.test_cascade import (
    _classify_crop_multilabel,
    _register_custom_classes,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_image(value: Any) -> Image.Image:
    """Convert uploaded bytes/PIL/numpy input to RGB PIL image."""
    if isinstance(value, Image.Image):
        return ImageOps.exif_transpose(value).convert("RGB")
    return ImageOps.exif_transpose(Image.fromarray(np.asarray(value))).convert("RGB")


def discover_classifier_weights(root: Path | None = None) -> dict[str, Path]:
    """Находит комплект бинарных классификаторов в известных каталогах."""
    candidates = [
        root,
        ROOT / "models " / "classifications" / "binary_classif_weights",
        ROOT / "datasets" / "классификация" / "результаты" / "binary_classif_weights",
        ROOT / "colab_weights",
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        weights = {d: candidate / f"{d}.pt" for d in BINARY_DEFECTS}
        if all(path.is_file() for path in weights.values()):
            return weights
    fallback = root or candidates[1]
    return {d: fallback / f"{d}.pt" for d in BINARY_DEFECTS}


def default_detector_path() -> Path:
    """Возвращает первый найденный вес детектора."""
    candidates = (
        ROOT / "models " / "detection" / "yolo11s(169 эпох)" / "weights" / "best.pt",
        ROOT / "datasets" / "Для детекции" / "результаты" / "detection_best.pt",
        ROOT / "colab_weights" / "best.pt",
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def load_detector(path: str | Path) -> YOLO:
    return YOLO(str(path))


def load_classifiers(paths: dict[str, str | Path]) -> dict[str, YOLO]:
    _register_custom_classes()
    return {defect: YOLO(str(path)) for defect, path in paths.items()}


def _box_rows(image: Image.Image, detector: YOLO, classifiers: dict[str, YOLO],
              det_conf: float, thresholds: dict[str, float]) -> list[dict[str, Any]]:
    result = detector.predict(source=image, conf=det_conf, verbose=False)[0]
    boxes = result.boxes
    if boxes is None:
        return []
    width, height = image.size
    rows = []
    for index, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        coords = (max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2)))
        cx1, cy1, cx2, cy2 = coords
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        crop = image.crop(coords)
        fired, probabilities = _classify_crop_multilabel(classifiers, crop, thresholds)
        row: dict[str, Any] = {
            "connection": index,
            "det_conf": round(float(box.conf[0]), 4),
            "x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2,
            "defects": ", ".join(d for d, _ in fired) if fired else "normal",
        }
        row.update({f"p_{d}": round(float(probabilities.get(d, 0.0)), 4) for d in BINARY_DEFECTS})
        rows.append(row)
    return rows


def analyze_frame(frame: Any, detector: YOLO, classifiers: dict[str, YOLO],
                  det_conf: float = 0.25,
                  thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    image = normalize_image(frame)
    return _box_rows(image, detector, classifiers, det_conf, thresholds or BINARY_THRESHOLDS)


def analyze_frame_with_image(frame: Any, detector: YOLO, classifiers: dict[str, YOLO],
                              det_conf: float = 0.25,
                              thresholds: dict[str, float] | None = None):
    image = normalize_image(frame)
    return image, _box_rows(image, detector, classifiers, det_conf, thresholds or BINARY_THRESHOLDS)


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    result = {d: 0 for d in BINARY_DEFECTS}
    result["normal"] = 0
    for row in rows:
        if row["defects"] == "normal":
            result["normal"] += 1
        else:
            for defect in row["defects"].split(", "):
                result[defect] += 1
    return result
