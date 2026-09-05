"""Каскад: детекция болтовых соединений → кроп → бинарные классификаторы дефектов."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

from config import (
    BINARY_DEFECTS,
    BINARY_THRESHOLDS,
    CLASSIFIER_DIR,
    CLS_IMGSZ,
    DEFECT_LABELS_RU,
    DET_CLASS_CONNECTION,
    DET_CLASS_MISSING_BOLT,
    DET_CONF,
    DET_IMGSZ,
    DET_IOU,
    DETECTOR_WEIGHTS,
    select_device,
)
from compat import AlbumentationsTransform, register_custom_classes

COLOR_NORMAL = (56, 200, 96)
COLOR_DEFECT = (255, 56, 56)
COLOR_MISSING_BOLT = (255, 170, 0)


@dataclass
class Connection:
    """Одно детектированное соединение и вердикт по нему."""

    index: int
    box: tuple[int, int, int, int]
    det_conf: float
    det_class: int
    fired: list[tuple[str, float]] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)
    crop: Image.Image | None = None

    @property
    def is_missing_bolt(self) -> bool:
        return self.det_class == DET_CLASS_MISSING_BOLT

    @property
    def verdict(self) -> str:
        if self.is_missing_bolt:
            return "missing_bolt"
        return ", ".join(defect for defect, _ in self.fired) if self.fired else "normal"

    @property
    def verdict_ru(self) -> str:
        if self.is_missing_bolt:
            return "Отсутствие болта"
        if not self.fired:
            return "Норма"
        return ", ".join(DEFECT_LABELS_RU.get(d, d) for d, _ in self.fired)


@dataclass
class FrameResult:
    """Результат по одному кадру."""

    image: Image.Image
    connections: list[Connection]
    source: str = ""
    frame_number: int | None = None
    time_sec: float | None = None

    @property
    def defective(self) -> list[Connection]:
        return [c for c in self.connections if c.verdict != "normal"]


def load_image(value: Any) -> Image.Image:
    """Приводит путь / файловый объект / PIL / ndarray к RGB с учётом EXIF."""
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, np.ndarray):
        image = Image.fromarray(value)
    else:
        # Streamlit переиспользует UploadedFile между ранами, курсор остаётся на EOF.
        if hasattr(value, "seek"):
            value.seek(0)
        image = Image.open(value)
    return ImageOps.exif_transpose(image).convert("RGB")


def load_detector(path: str | Path | None = None, device: str | None = None) -> YOLO:
    weights = Path(path) if path else DETECTOR_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"Веса детектора не найдены: {weights}")
    model = YOLO(str(weights))
    model.to(device or select_device())
    return model


def classifier_paths(root: str | Path | None = None) -> dict[str, Path]:
    directory = Path(root) if root else CLASSIFIER_DIR
    return {defect: directory / f"{defect}.pt" for defect in BINARY_DEFECTS}


def load_classifiers(paths: dict[str, str | Path] | None = None,
                     device: str | None = None) -> dict[str, YOLO]:
    register_custom_classes()
    resolved = paths or classifier_paths()
    missing = [d for d, p in resolved.items() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError("Не найдены веса классификаторов: " + ", ".join(missing))
    target = device or select_device()
    models = {}
    for defect, path in resolved.items():
        model = YOLO(str(path))
        model.to(target)
        models[defect] = model
    return models


def positive_index(model: YOLO, defect: str) -> int:
    """Индекс позитивного класса: у части весов порядок классов инвертирован."""
    names = dict(getattr(model, "names", None) or {})
    for index, name in names.items():
        if name == defect:
            return int(index)
    for index, name in names.items():
        if name != "normal":
            return int(index)
    return 0


def _forward_probs(model: YOLO, crop: Image.Image) -> torch.Tensor:
    transform = getattr(getattr(model, "model", None), "transforms", None)
    if not callable(transform):
        transform = AlbumentationsTransform(train=False, imgsz=CLS_IMGSZ)
    tensor = transform(crop)
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(np.asarray(tensor))
    tensor = tensor.unsqueeze(0).float()
    net = model.model
    net.eval()
    device = next(net.parameters()).device
    with torch.inference_mode():
        output = net(tensor.to(device))
    logits = output[0] if isinstance(output, (list, tuple)) else output
    return logits.softmax(dim=1)[0]


def classify_crop(classifiers: dict[str, YOLO], crop: Image.Image,
                  thresholds: dict[str, float] | None = None
                  ) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Прогоняет кроп через все бинарные модели и возвращает сработавшие дефекты."""
    limits = thresholds or BINARY_THRESHOLDS
    probabilities = {
        defect: float(_forward_probs(model, crop)[positive_index(model, defect)])
        for defect, model in classifiers.items()
    }
    fired = sorted(
        ((d, p) for d, p in probabilities.items() if p >= limits.get(d, 0.5)),
        key=lambda item: item[1],
        reverse=True,
    )
    return fired, probabilities


def analyze_image(image: Any, detector: YOLO, classifiers: dict[str, YOLO],
                  det_conf: float = DET_CONF,
                  thresholds: dict[str, float] | None = None,
                  source: str = "",
                  keep_crops: bool = True) -> FrameResult:
    """Детекция на полном кадре и классификация каждого найденного соединения."""
    frame = load_image(image)
    result = detector.predict(source=frame, conf=det_conf, iou=DET_IOU,
                              imgsz=DET_IMGSZ, verbose=False)[0]
    boxes = result.boxes
    connections: list[Connection] = []
    if boxes is None or len(boxes) == 0:
        return FrameResult(image=frame, connections=connections, source=source)

    width, height = frame.size
    for index, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        coords = (
            max(0, int(x1)),
            max(0, int(y1)),
            min(width, int(x2)),
            min(height, int(y2)),
        )
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        det_class = int(box.cls[0])
        crop = frame.crop(coords)
        connection = Connection(
            index=index,
            box=coords,
            det_conf=float(box.conf[0]),
            det_class=det_class,
            crop=crop if keep_crops else None,
        )
        # Класс 1 — уже готовый вердикт «болт отсутствует», кроп на дефектоскопию не идёт.
        if det_class == DET_CLASS_CONNECTION:
            connection.fired, connection.probabilities = classify_crop(
                classifiers, crop, thresholds)
        connections.append(connection)
    return FrameResult(image=frame, connections=connections, source=source)


def analyze_batch(images: Iterable[Any], detector: YOLO, classifiers: dict[str, YOLO],
                  det_conf: float = DET_CONF,
                  thresholds: dict[str, float] | None = None,
                  keep_crops: bool = True,
                  progress=None) -> list[FrameResult]:
    """Последовательная обработка пачки изображений."""
    items = list(images)
    results = []
    for position, item in enumerate(items, start=1):
        name = getattr(item, "name", None) or (str(item) if isinstance(item, (str, Path)) else "")
        results.append(analyze_image(item, detector, classifiers, det_conf,
                                     thresholds, source=Path(name).name if name else "",
                                     keep_crops=keep_crops))
        if progress is not None:
            progress(position / len(items))
    return results


def rows_from_results(results: Iterable[FrameResult]) -> list[dict[str, Any]]:
    """Плоская таблица по соединениям для выгрузки и отображения."""
    rows = []
    for result in results:
        for connection in result.connections:
            row: dict[str, Any] = {"файл": result.source, "соединение": connection.index}
            if result.frame_number is not None:
                row["кадр"] = result.frame_number
                row["время, с"] = result.time_sec
            row["вердикт"] = connection.verdict_ru
            row["conf детекции"] = round(connection.det_conf, 3)
            x1, y1, x2, y2 = connection.box
            row |= {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
            row |= {
                f"p_{defect}": round(connection.probabilities.get(defect, float("nan")), 3)
                for defect in BINARY_DEFECTS
            }
            rows.append(row)
    return rows


def summarize(results: Iterable[FrameResult]) -> dict[str, int]:
    """Сводка по дефектам: соединение с двумя дефектами попадает в оба счётчика."""
    summary = {defect: 0 for defect in BINARY_DEFECTS}
    summary["missing_bolt"] = 0
    summary["normal"] = 0
    for result in results:
        for connection in result.connections:
            if connection.is_missing_bolt:
                summary["missing_bolt"] += 1
            elif not connection.fired:
                summary["normal"] += 1
            else:
                for defect, _ in connection.fired:
                    summary[defect] += 1
    return summary


def _font(size: int) -> ImageFont.ImageFont:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(result: FrameResult) -> Image.Image:
    """Рисует боксы: зелёный — норма, красный — дефект, оранжевый — нет болта."""
    image = result.image.copy()
    draw = ImageDraw.Draw(image)
    width = max(image.size)
    line = max(2, round(width / 500))
    font = _font(max(14, round(width / 60)))
    for connection in result.connections:
        if connection.is_missing_bolt:
            color = COLOR_MISSING_BOLT
        elif connection.fired:
            color = COLOR_DEFECT
        else:
            color = COLOR_NORMAL
        x1, y1, x2, y2 = connection.box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        label = f"#{connection.index} {connection.verdict_ru}"
        box = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = box[2] - box[0], box[3] - box[1]
        tx = min(x1, image.size[0] - text_w - 6)
        ty = max(0, y1 - text_h - 6)
        draw.rectangle([tx, ty, tx + text_w + 6, ty + text_h + 6], fill=color)
        draw.text((tx + 3, ty + 2), label, fill=(255, 255, 255), font=font)
    return image
