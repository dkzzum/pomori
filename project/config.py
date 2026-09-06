"""Пути к весам, список дефектов и пороги каскада."""
from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

DETECTOR_WEIGHTS = ROOT / "models" / "detection" / "yolo11s(169 эпох)" / "weights" / "best.pt"
CLASSIFIER_DIR = ROOT / "models" / "classifications" / "binary_classif_weights"
SEGMENTER_WEIGHTS = ROOT / "models" / "segmentation" / "yolo26s-seg(128 эпох)" / "weights" / "best.pt"
REPORT_TEMPLATE_DIR = ROOT / "Отчеты" / "Шаблоны"

BINARY_DEFECTS = [
    "bolt_corrosion",
    "insufficient_threads",
    "loose_bolt",
    "missing_lock_nut",
    "nut_corrosion",
]

DEFECT_LABELS_RU = {
    "bolt_corrosion": "Коррозия болта",
    "insufficient_threads": "Недостаточно витков",
    "loose_bolt": "Незатянутый болт",
    "missing_lock_nut": "Отсутствие контргайки",
    "nut_corrosion": "Коррозия гайки",
}

# Класс детектора 0 — болтовое соединение (идёт на классификацию),
# класс 1 — уже готовый дефект, классификаторы к нему не применяются.
DET_CLASS_CONNECTION = 0
DET_CLASS_MISSING_BOLT = 1

# Подобраны в train_binary_colab.ipynb; F1-оптимум детектора — 0.366.
BINARY_THRESHOLDS = {
    "bolt_corrosion": 0.5,
    "insufficient_threads": 0.5,
    "loose_bolt": 0.6,
    "missing_lock_nut": 0.5,
    "nut_corrosion": 0.5,
}

DET_CONF = 0.35
DET_IOU = 0.7
DET_IMGSZ = 640
CLS_IMGSZ = 640

# Сегментация ЛКП: один класс «повреждение лкп», обучалась на imgsz=960.
# F1-оптимум маски на валидации — 0.35 при conf 0.233.
SEG_CONF = 0.25
SEG_IOU = 0.7
SEG_IMGSZ = 960
SEG_CLASS_LABEL_RU = "Повреждение ЛКП"

# Зона болтового соединения вырезается из масок ЛКП: коррозию самого крепежа
# оценивают bolt_corrosion и nut_corrosion, и без выреза один и тот же очаг
# попадал бы в отчёт дважды. Бокс расширяется на этот отступ в пикселях
# исходного кадра — сегментатор подтекает за границы крепежа.
SEG_BOLT_MARGIN_PX = 20
# Сторона холста, на котором маски растеризуются для выреза и подсчёта площади.
# Полные маски кадра 24 Мп занимают сотни МБ на инстанс.
SEG_CANVAS_SIDE = 1600

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
