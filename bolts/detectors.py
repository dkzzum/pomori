"""Загрузка моделей детекции и единый вызов: detector(img: PIL.Image) -> список рамок в формате COCO results."""
import json
import os

import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


class RFDetr:
    def __init__(self, path, size, resolution):
        import rfdetr

        cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[size]
        self.model = cls(pretrain_weights=path, resolution=resolution)

    def __call__(self, img, floor=0.02):
        d = self.model.predict(img, threshold=floor)
        return [{"image_id": 0, "category_id": int(c), "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)}
                for (x0, y0, x1, y1), s, c in zip(d.xyxy.tolist(), d.confidence.tolist(), d.class_id.tolist())]


class DFine:
    """D-FINE из папки save_pretrained (config.json, model.safetensors, preprocessor_config.json) — без обращения к сети."""

    def __init__(self, path, resolution):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModelForObjectDetection.from_pretrained(path).to(self.dev).eval()
        self.res = resolution

    @torch.no_grad()
    def __call__(self, img, floor=0.02):
        import numpy as np

        x = torch.from_numpy(np.asarray(img.resize((self.res, self.res), Image.BILINEAR), dtype=np.float32) / 255).permute(2, 0, 1)[None].to(self.dev)
        out = self.model(pixel_values=x)
        r = self.processor.post_process_object_detection(out, threshold=floor, target_sizes=torch.tensor([[img.height, img.width]], device=self.dev))[0]
        return [{"image_id": 0, "category_id": int(c), "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)}
                for (x0, y0, x1, y1), s, c in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())]


def load(spec, root=None):
    root = root or os.path.join(HERE, "models")
    path = os.path.join(root, spec["file"])
    if spec["kind"] == "rfdetr":
        return RFDetr(path, spec["size"], spec["resolution"])
    return DFine(path, spec["resolution"])


def flipped(detector, img, floor=0.02):
    out = detector(img.transpose(Image.FLIP_LEFT_RIGHT), floor)
    for p in out:
        p["bbox"][0] = img.width - p["bbox"][0] - p["bbox"][2]
    return out


def read_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
