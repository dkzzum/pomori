"""Каскад для веб-панели: детекция болтовых соединений -> вырезки -> классификация дефектов, по желанию сегментация ЛКП.

Модели и пороги берутся из bolts/, cls/ и autolabel/ без изменений; здесь только их связка для одного кадра.
"""
import io
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("bolts", "cls", "autolabel"):
    sys.path.append(os.path.join(ROOT, _d))

import detectors  # noqa: E402
from classify import RU, Classifier  # noqa: E402
from predict import MAX_SIDE, Detector  # noqa: E402  (bolts/predict.py)

BOLTS_CFG = os.path.join(ROOT, "bolts", "models", "bolts.json")
CLS_CFG = os.path.join(ROOT, "cls", "models", "cls.json")
SEG_MODEL = os.path.join(ROOT, "models", "defect_mitb2_1536.pt")
VIEW_SIDE, CROP_SIDE = 1600, 224
BOLT_MASK_MARGIN = 10
COLORS = {"normal": (56, 200, 96), "defect": (255, 56, 56), "missing": (255, 170, 0), "coating": (255, 0, 255)}


@dataclass
class Connection:
    index: int
    box: tuple  # x0, y0, x1, y1 в исходном кадре
    score: float
    missing: bool = False
    probs: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    crop: bytes | None = None

    @property
    def defects(self):
        return [RU[h] for h, on in self.flags.items() if on and h != "any_defect"]

    @property
    def defective(self):
        return self.missing or any(self.flags.values())

    @property
    def verdict(self):
        if self.missing:
            return "отсутствие болта"
        return ", ".join(self.defects) or ("дефект без уточнения" if self.flags.get("any_defect") else "норма")


@dataclass
class FrameResult:
    name: str
    source: str
    width: int
    height: int
    connections: list
    preview: bytes
    det_mode: str
    cls_mode: str | None
    time: float | None = None
    sharpness: float | None = None
    coating_pct: float | None = None
    coating_blobs: int | None = None


def load_detector(mode):
    return Detector(detectors.read_config(BOLTS_CFG), mode, root=os.path.dirname(BOLTS_CFG))


def load_classifier(mode):
    import json

    with open(CLS_CFG, encoding="utf-8") as f:
        return Classifier(json.load(f), mode, root=os.path.dirname(CLS_CFG))


def load_segmenter():
    import common
    from scene import load_background

    dev = common.device()
    model, ck = common.load_model(SEG_MODEL, dev)
    if dev.type == "mps" and ck["cfg"]["encoder"].startswith("mit_"):
        common.enable_mps_attention(model)
    return model, ck, dev, load_background(dev if dev.type == "mps" else "cpu")


def _jpeg(img, quality=85):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def segment(img, segmenter, min_area=40):
    """Маска дефектов ЛКП в рабочем разрешении модели; повторяет постобработку autolabel/predict.py."""
    import common
    from scene import background_prob

    model, ck, dev, background = segmenter
    work = common.resize_max(np.asarray(img), ck["cfg"]["max_side"])
    k = max(work.shape[:2]) / min(max(img.size), common.MAX_SIDE)
    mask = common.drop_small(common.predict_prob(model, work, dev) >= ck["thr"], round(min_area * max(1.0, k) ** 2))
    if mask.any():
        mask = common.drop_background_blobs(mask, background_prob(work, background) >= 0.9)
    return mask


def exclude_bolt_regions(mask, bolts, image_size):
    """Вычищает из маски рамки болтов с отступом 10 px в исходном кадре."""
    width, height = image_size
    mh, mw = mask.shape
    for bolt in bolts:
        x0, y0, x1, y1 = bolt.box
        left = max(0, x0 - BOLT_MASK_MARGIN) * mw // width
        top = max(0, y0 - BOLT_MASK_MARGIN) * mh // height
        right = (min(width, x1 + BOLT_MASK_MARGIN) * mw + width - 1) // width
        bottom = (min(height, y1 + BOLT_MASK_MARGIN) * mh + height - 1) // height
        mask[top:bottom, left:right] = 0


def analyze(img, name, detector, classifier, segmenter=None, source=None, time=None, sharpness=None, batch=16):
    """Один кадр (PIL RGB, уже с учётом EXIF-поворота) через весь каскад."""
    k = min(1.0, MAX_SIDE / max(img.size))
    work = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS) if k < 1 else img
    sx, sy = img.width / work.width, img.height / work.height
    connections = []
    for p in sorted(detector(work), key=lambda p: (p["bbox"][1], p["bbox"][0])):
        x, y, w, h = p["bbox"]
        box = (max(0, int(x * sx)), max(0, int(y * sy)), min(img.width, int((x + w) * sx) + 1), min(img.height, int((y + h) * sy) + 1))
        if box[2] > box[0] and box[3] > box[1]:
            connections.append(Connection(len(connections) + 1, box, float(p["score"]), missing=p["category_id"] == 1))
    bolts = [c for c in connections if not c.missing]
    crops = [img.crop(c.box) for c in bolts]
    heads = classifier.cfg["heads"]
    for i in range(0, len(bolts), batch):
        probs, flags = classifier(crops[i:i + batch])
        for c, crop, p, d in zip(bolts[i:i + batch], crops[i:i + batch], probs, flags):
            c.probs = {h: float(v) for h, v in zip(heads, p)}
            c.flags = {h: bool(v) for h, v in zip(heads, d)}
            crop.thumbnail((CROP_SIDE, CROP_SIDE))
            c.crop = _jpeg(crop, 90)
    mask = segment(img, segmenter) if segmenter else None
    result = FrameResult(name, source or name, img.width, img.height, connections, b"", detector.mode,
                         classifier.mode if bolts else None, time, sharpness)
    if mask is not None:
        exclude_bolt_regions(mask, bolts, img.size)
        result.coating_pct = 100 * float(mask.mean())
        result.coating_blobs = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
    result.preview = _jpeg(annotate(img, connections, mask))
    return result


def annotate(img, connections, mask=None):
    """Уменьшенный кадр с рамками и номерами соединений; цвет рамки — вердикт."""
    k = min(1.0, VIEW_SIDE / max(img.size))
    view = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS) if k < 1 else img.copy()
    if mask is not None and mask.any():
        m = cv2.resize(mask.astype(np.uint8), view.size, interpolation=cv2.INTER_NEAREST) > 0
        a = np.array(view)
        a[m] = (0.55 * a[m] + 0.45 * np.array(COLORS["coating"])).astype(np.uint8)
        view = Image.fromarray(a)
    draw = ImageDraw.Draw(view)
    t = max(2, round(max(view.size) / 500))
    font = ImageFont.load_default(size=max(14, round(max(view.size) / 70)))
    for c in connections:
        color = COLORS["missing" if c.missing else "defect" if c.defective else "normal"]
        x0, y0, x1, y1 = (round(v * k) for v in c.box)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=t)
        text = str(c.index)
        tb = draw.textbbox((0, 0), text, font=font)
        ty = y0 - tb[3] - 4 if y0 - tb[3] - 4 >= 0 else y1
        draw.rectangle((x0, ty, x0 + tb[2] + 6, ty + tb[3] + 4), fill=color)
        draw.text((x0 + 3, ty + 1), text, fill=(0, 0, 0), font=font)
    return view


def rows(results):
    """Строки итоговой таблицы: одна на каждое найденное соединение."""
    out = []
    for r in results:
        for c in r.connections:
            row = {"кадр": r.name, "время, с": None if r.time is None else round(r.time, 2), "№": c.index, "вердикт": c.verdict,
                   "уверенность детектора": round(c.score, 3), "x0": c.box[0], "y0": c.box[1], "x1": c.box[2], "y1": c.box[3]}
            row.update({RU[h]: round(p, 3) for h, p in c.probs.items()})
            out.append(row)
    return out
