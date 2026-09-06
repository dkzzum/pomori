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
    SEG_CANVAS_SIDE,
    SEG_CONF,
    SEG_BOLT_MARGIN_PX,
    SEG_IMGSZ,
    SEG_IOU,
    SEGMENTER_WEIGHTS,
    select_device,
)
from compat import AlbumentationsTransform, register_custom_classes

COLOR_NORMAL = (56, 200, 96)
COLOR_DEFECT = (255, 56, 56)
COLOR_MISSING_BOLT = (255, 170, 0)
COLOR_COATING = (0, 140, 255)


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
class CoatingArea:
    """Один очаг повреждения ЛКП, найденный сегментацией."""

    index: int
    box: tuple[int, int, int, int]
    conf: float
    area_share: float
    mask: np.ndarray | None = None


@dataclass
class FrameResult:
    """Результат по одному кадру."""

    image: Image.Image
    connections: list[Connection]
    source: str = ""
    frame_number: int | None = None
    time_sec: float | None = None
    coating: list[CoatingArea] = field(default_factory=list)
    coating_share: float = 0.0
    excluded_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)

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


def load_segmenter(path: str | Path | None = None, device: str | None = None) -> YOLO:
    weights = Path(path) if path else SEGMENTER_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"Веса сегментации не найдены: {weights}")
    model = YOLO(str(weights))
    model.to(device or select_device())
    return model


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


def _polygon_shares(polygons: list[np.ndarray], size: tuple[int, int],
                    exclude: list[tuple[int, int, int, int]] | None = None,
                    canvas_side: int = SEG_CANVAS_SIDE) -> tuple[list[float], float]:
    """Доли площади кадра для каждого полигона и для их объединения.

    Растеризуем на уменьшенном холсте: маски в полном разрешении 24 Мп
    занимают сотни МБ на инстанс и не нужны для оценки площади.
    Прямоугольники `exclude` вычитаются из масок.
    """
    width, height = size
    scale = canvas_side / max(width, height, 1)
    canvas_w, canvas_h = max(1, round(width * scale)), max(1, round(height * scale))

    blocked = None
    if exclude:
        blocked = Image.new("L", (canvas_w, canvas_h), 0)
        blocked_draw = ImageDraw.Draw(blocked)
        for x1, y1, x2, y2 in exclude:
            blocked_draw.rectangle([x1 * scale, y1 * scale, x2 * scale, y2 * scale], fill=1)
        blocked = np.asarray(blocked, dtype=bool)

    union = np.zeros((canvas_h, canvas_w), dtype=bool)
    shares = []
    for polygon in polygons:
        points = [(float(x) * scale, float(y) * scale) for x, y in polygon]
        if len(points) < 3:
            shares.append(0.0)
            continue
        single = Image.new("L", (canvas_w, canvas_h), 0)
        ImageDraw.Draw(single).polygon(points, fill=1)
        raster = np.asarray(single, dtype=bool)
        if blocked is not None:
            raster = raster & ~blocked
        shares.append(float(raster.mean()))
        union |= raster
    return shares, float(union.mean())


def bolt_exclusion_boxes(connections: Iterable[Connection], size: tuple[int, int],
                         margin: int = SEG_BOLT_MARGIN_PX) -> list[tuple[int, int, int, int]]:
    """Боксы соединений, расширенные на отступ, — зоны, где ЛКП не оценивается."""
    width, height = size
    boxes = []
    for connection in connections:
        x1, y1, x2, y2 = connection.box
        boxes.append((
            max(0, x1 - margin),
            max(0, y1 - margin),
            min(width, x2 + margin),
            min(height, y2 + margin),
        ))
    return boxes


def segment_coating(image: Any, segmenter: YOLO, conf: float = SEG_CONF,
                    keep_masks: bool = True,
                    exclude: list[tuple[int, int, int, int]] | None = None
                    ) -> tuple[list[CoatingArea], float]:
    """Сегментация повреждений ЛКП и коррозии на полном кадре."""
    frame = load_image(image)
    result = segmenter.predict(source=frame, conf=conf, iou=SEG_IOU,
                               imgsz=SEG_IMGSZ, verbose=False)[0]
    if result.masks is None or len(result.masks) == 0:
        return [], 0.0
    polygons = [np.asarray(p, dtype=np.float32) for p in result.masks.xy]
    shares, union_share = _polygon_shares(polygons, frame.size, exclude)
    areas = []
    for index, (polygon, share) in enumerate(zip(polygons, shares), start=1):
        # Очаг целиком лёг в зону крепежа — это коррозия болта, её оценивают
        # классификаторы, а не эта ветка.
        if len(polygon) < 3 or share <= 0.0:
            continue
        x1, y1 = polygon.min(axis=0)
        x2, y2 = polygon.max(axis=0)
        confidence = (float(result.boxes.conf[index - 1])
                      if result.boxes is not None and len(result.boxes) >= index else 0.0)
        areas.append(CoatingArea(
            index=index,
            box=(int(x1), int(y1), int(x2), int(y2)),
            conf=confidence,
            area_share=share,
            mask=polygon if keep_masks else None,
        ))
    areas.sort(key=lambda area: area.area_share, reverse=True)
    for position, area in enumerate(areas, start=1):
        area.index = position
    return areas, union_share


def analyze_image(image: Any, detector: YOLO, classifiers: dict[str, YOLO],
                  det_conf: float = DET_CONF,
                  thresholds: dict[str, float] | None = None,
                  source: str = "",
                  keep_crops: bool = True,
                  segmenter: YOLO | None = None,
                  seg_conf: float = SEG_CONF,
                  bolt_margin: int = SEG_BOLT_MARGIN_PX) -> FrameResult:
    """Детекция на полном кадре, классификация соединений и сегментация ЛКП."""
    frame = load_image(image)
    result = detector.predict(source=frame, conf=det_conf, iou=DET_IOU,
                              imgsz=DET_IMGSZ, verbose=False)[0]
    boxes = result.boxes
    connections: list[Connection] = []
    if boxes is not None and len(boxes) > 0:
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

    frame_result = FrameResult(image=frame, connections=connections, source=source)
    # Ветка ЛКП независима от детекции: очаги коррозии есть и без соединений в кадре.
    # Но зоны самих соединений вычитаются — коррозию крепежа оценивают
    # классификаторы, иначе один дефект попал бы в отчёт дважды.
    if segmenter is not None:
        exclude = bolt_exclusion_boxes(connections, frame.size, bolt_margin)
        frame_result.excluded_boxes = exclude
        frame_result.coating, frame_result.coating_share = segment_coating(
            frame, segmenter, seg_conf, keep_masks=keep_crops, exclude=exclude)
    return frame_result


def analyze_batch(images: Iterable[Any], detector: YOLO, classifiers: dict[str, YOLO],
                  det_conf: float = DET_CONF,
                  thresholds: dict[str, float] | None = None,
                  keep_crops: bool = True,
                  progress=None,
                  segmenter: YOLO | None = None,
                  seg_conf: float = SEG_CONF,
                  bolt_margin: int = SEG_BOLT_MARGIN_PX) -> list[FrameResult]:
    """Последовательная обработка пачки изображений."""
    items = list(images)
    results = []
    for position, item in enumerate(items, start=1):
        name = getattr(item, "name", None) or (str(item) if isinstance(item, (str, Path)) else "")
        results.append(analyze_image(item, detector, classifiers, det_conf,
                                     thresholds, source=Path(name).name if name else "",
                                     keep_crops=keep_crops, segmenter=segmenter,
                                     seg_conf=seg_conf, bolt_margin=bolt_margin))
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


def coating_rows(results: Iterable[FrameResult]) -> list[dict[str, Any]]:
    """Ведомость по очагам повреждения ЛКП."""
    rows = []
    for result in results:
        for area in result.coating:
            row: dict[str, Any] = {"файл": result.source, "очаг": area.index}
            if result.frame_number is not None:
                row["кадр"] = result.frame_number
                row["время, с"] = result.time_sec
            x1, y1, x2, y2 = area.box
            row |= {
                "conf": round(area.conf, 3),
                "площадь, % кадра": round(area.area_share * 100, 3),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            }
            rows.append(row)
    return rows


def summarize(results: Iterable[FrameResult]) -> dict[str, int]:
    """Сводка по дефектам: соединение с двумя дефектами попадает в оба счётчика."""
    summary = {defect: 0 for defect in BINARY_DEFECTS}
    summary["missing_bolt"] = 0
    summary["normal"] = 0
    summary["coating"] = 0
    for result in results:
        summary["coating"] += len(result.coating)
        for connection in result.connections:
            if connection.is_missing_bolt:
                summary["missing_bolt"] += 1
            elif not connection.fired:
                summary["normal"] += 1
            else:
                for defect, _ in connection.fired:
                    summary[defect] += 1
    return summary


def coating_share_overall(results: Iterable[FrameResult]) -> float:
    """Средняя по кадрам доля площади, занятая повреждениями ЛКП."""
    frames = list(results)
    if not frames:
        return 0.0
    return sum(frame.coating_share for frame in frames) / len(frames)


def _font(size: int) -> ImageFont.ImageFont:
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(result: FrameResult, show_connections: bool = True,
             show_coating: bool = True, coating_labels: int = 5) -> Image.Image:
    """Боксы соединений (зелёный/красный/оранжевый) и заливка очагов ЛКП.

    Подписываются только `coating_labels` крупнейших очагов: мелких срабатываний
    бывают десятки и их подписи перекрывают кадр.
    """
    image = result.image.copy()
    width = max(image.size)
    line = max(2, round(width / 500))
    font = _font(max(14, round(width / 60)))

    if show_coating and result.coating:
        # Полупрозрачная заливка отдельным слоем: рисовать по RGB нельзя, нужен альфа-канал.
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        for area in result.coating:
            if area.mask is None or len(area.mask) < 3:
                continue
            points = [(float(x), float(y)) for x, y in area.mask]
            overlay_draw.polygon(points, fill=COLOR_COATING + (90,),
                                 outline=COLOR_COATING + (255,), width=line)
        # Заливка стирается в зонах крепежа, чтобы картинка совпадала с площадью
        # в ведомости: там ЛКП не оценивается.
        for box in result.excluded_boxes:
            overlay_draw.rectangle(list(box), fill=(0, 0, 0, 0))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(image)
    occupied: list[tuple[int, int, int, int]] = []
    if show_coating:
        for area in result.coating[:max(0, coating_labels)]:
            label = f"ЛКП #{area.index} {area.area_share * 100:.2f}%"
            _draw_label(draw, area.box, label, COLOR_COATING, font, image.size[0], occupied)

    if show_connections:
        for connection in result.connections:
            if connection.is_missing_bolt:
                color = COLOR_MISSING_BOLT
            elif connection.fired:
                color = COLOR_DEFECT
            else:
                color = COLOR_NORMAL
            x1, y1, x2, y2 = connection.box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
            _draw_label(draw, connection.box, f"#{connection.index} {connection.verdict_ru}",
                        color, font, image.size[0], occupied)
    return image


def _draw_label(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str,
                color: tuple[int, int, int], font, image_width: int,
                occupied: list[tuple[int, int, int, int]] | None = None) -> None:
    x1, y1, _, y2 = box
    bounds = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    tx = min(x1, max(0, image_width - text_w - 6))
    # Над боксом места нет — уводим подпись внутрь, иначе подписи объектов
    # у верхней кромки кадра склеиваются в одну строку.
    ty = y1 - text_h - 6 if y1 - text_h - 6 >= 0 else y1 + 2
    if occupied is not None:
        step = text_h + 8
        # Сдвигаем вниз, пока подпись перекрывает уже нарисованную; в плотных
        # кадрах очаги ЛКП стоят вплотную и подписи иначе накладываются.
        for _ in range(6):
            rect = (tx, ty, tx + text_w + 6, ty + text_h + 6)
            if not any(rect[0] < o[2] and o[0] < rect[2]
                       and rect[1] < o[3] and o[1] < rect[3] for o in occupied):
                break
            ty += step
        occupied.append((tx, ty, tx + text_w + 6, ty + text_h + 6))
    draw.rectangle([tx, ty, tx + text_w + 6, ty + text_h + 6], fill=color)
    draw.text((tx + 3, ty + 2), text, fill=(255, 255, 255), font=font)
