"""Классификация дефектов болтовых соединений по вырезкам: по каждому дефекту ответ «есть / нет» и вероятность.

    .venv/bin/python classify.py "/папка/с/вырезками" [--mode ensemble|single] [--profile balanced|precision|recall]
    .venv/bin/python classify.py "/папка/с/фото" --boxes "/папка/labels от bolts/predict.py"   # вырезать болты по рамкам детектора

По умолчанию работает одна DINOv2 Base. Ансамбль Large + Base можно включить вручную;
при его сбое используется одиночная Base со своими порогами.
Здесь только распознавание; обучение — modal_cls.py (в Modal).
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from train_cls import build, square

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".jpg", ".jpeg", ".png")
RU = {"bolt_corrosion": "коррозия болта", "nut_corrosion": "коррозия гайки", "missing_lock_nut": "нет контргайки",
      "loose_bolt": "ослаблен", "insufficient_threads": "мало резьбы", "any_defect": "любой дефект"}


class Net:
    def __init__(self, path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.model, self.size, _, _ = build(ck["model"], pretrained=False, img_size=ck.get("size", 224))
        self.model.load_state_dict(ck["state_dict"])
        self.model = self.model.to(dev).eval()
        self.mean = torch.tensor(ck["mean"], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(ck["std"], device=dev).view(1, 3, 1, 1)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, images):
        x = np.stack([np.asarray(square(im, self.size), dtype=np.float32) / 255 for im in images])
        x = (torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev) - self.mean) / self.std
        p = (torch.sigmoid(self.model(x)) + torch.sigmoid(self.model(x.flip(-1)))) / 2
        return p.float().cpu().numpy()


class Classifier:
    """Ансамбль с запасным вариантом: при любой ошибке ансамбля дальше работает одна сеть со своими порогами."""

    def __init__(self, cfg, mode="ensemble", profile="balanced", root=None):
        self.cfg, self.profile, self.mode = cfg, profile, mode
        self.root = root or os.path.join(HERE, "models")
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.single, self.members = None, None
        if mode == "ensemble":
            try:
                self.members = [Net(os.path.join(self.root, f), self.dev) for f in cfg["ensemble"]]
            except Exception as e:
                self._fallback(f"ансамбль не загрузился ({type(e).__name__}: {e})")
        if self.mode == "single":
            self._load_single()

    def _load_single(self):
        if self.single is None:
            self.single = Net(os.path.join(self.root, self.cfg["single"][0]), self.dev)

    def _fallback(self, why):
        print(f"ВНИМАНИЕ: {why}; дальше работает одна сеть", flush=True)
        self.mode, self.members = "single", None
        self._load_single()

    @property
    def thresholds(self):
        return np.array([self.cfg["thresholds"][self.mode][h][self.profile] for h in self.cfg["heads"]])

    def __call__(self, images):
        """Возвращает вероятности (N × 6) и решения «есть дефект» (N × 6) в порядке cfg['heads']."""
        if self.mode == "ensemble":
            try:
                p = np.mean([m(images) for m in self.members], 0)
                return p, p >= self.thresholds
            except Exception as e:
                self._fallback(f"ансамбль упал ({type(e).__name__}: {e})")
        p = self.single(images)
        return p, p >= self.thresholds


def crops_from_boxes(photo_dir, label_dir):
    """Вырезки по рамкам YOLO (класс 0 — болтовое соединение) из папки labels, которую пишет bolts/predict.py."""
    for f in sorted(os.listdir(photo_dir)):
        lab = os.path.join(label_dir, os.path.splitext(f)[0] + ".txt")
        if f.startswith(".") or not f.lower().endswith(IMG_EXT) or not os.path.exists(lab):
            continue
        img = ImageOps.exif_transpose(Image.open(os.path.join(photo_dir, f))).convert("RGB")
        with open(lab, encoding="utf-8") as fh:
            for k, line in enumerate(fh):
                c, x, y, w, h = line.split()[:5]
                if c != "0":
                    continue
                x, y, w, h = float(x) * img.width, float(y) * img.height, float(w) * img.width, float(h) * img.height
                box = (max(0, int(x - w / 2)), max(0, int(y - h / 2)), min(img.width, int(x + w / 2) + 1), min(img.height, int(y + h / 2) + 1))
                yield f"{os.path.splitext(f)[0]}_bolt{k + 1}", img.crop(box)


def crops_from_folder(folder):
    for f in sorted(os.listdir(folder)):
        if not f.startswith(".") and f.lower().endswith(IMG_EXT):
            yield f, ImageOps.exif_transpose(Image.open(os.path.join(folder, f))).convert("RGB")


def main():
    ap = argparse.ArgumentParser(description="Классификация дефектов болтовых соединений (DINOv2, Apache-2.0)")
    ap.add_argument("images", help="папка с вырезками болтов либо с полными фото (тогда нужен --boxes)")
    ap.add_argument("--boxes", default=None, help="папка labels из bolts/predict.py: вырезать болты по рамкам детектора")
    ap.add_argument("--out", default=None, help="файл CSV с результатом")
    ap.add_argument("--config", default=os.path.join(HERE, "models", "cls.json"))
    ap.add_argument("--mode", default="single", choices=["ensemble", "single"], help="среднее двух сетей или одна сеть")
    ap.add_argument("--profile", default="balanced", choices=["balanced", "precision", "recall"])
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    clf = Classifier(cfg, args.mode, args.profile, os.path.dirname(args.config))
    source = crops_from_boxes(args.images, args.boxes) if args.boxes else crops_from_folder(args.images)
    out = args.out or os.path.join(HERE, "predictions", os.path.basename(os.path.normpath(args.images)) + ".csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    heads, n, n_def = cfg["heads"], 0, 0
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh, delimiter=";")
        wr.writerow(["file", "width", "height", "defects"] + heads + [h + "_prob" for h in heads] + ["mode"])
        batch = []

        def flush():
            nonlocal n, n_def
            if not batch:
                return
            p, d = clf([im for _, im in batch])
            for (name, im), pi, di in zip(batch, p, d):
                found = [RU[h] for h, flag in zip(heads[:5], di[:5]) if flag]
                wr.writerow([name, im.width, im.height, ", ".join(found) or ("дефект без уточнения" if di[5] else "норма")] +
                            [int(v) for v in di] + [f"{v:.3f}" for v in pi] + [clf.mode])
                n, n_def = n + 1, n_def + int(di[5] or any(di[:5]))
            batch.clear()

        for item in source:
            batch.append(item)
            if len(batch) >= args.batch:
                flush()
        flush()
    print(f"готово: {out} — вырезок {n}, с дефектом {n_def} (режим {clf.mode}, профиль {args.profile})")


if __name__ == "__main__":
    main()
