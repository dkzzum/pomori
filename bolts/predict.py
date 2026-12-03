"""Детекция болтовых соединений на папке фото: рамки в формате YOLO, превью и архив для CVAT.

    .venv/bin/python predict.py "/путь/к/фото" [--mode ensemble|single] [--profile balanced|precision|recall] [--thr 0.5]

По умолчанию работает ансамбль из трёх моделей; если он не загрузился или упал, используется одна лучшая модель.
"""
import argparse
import csv
import os
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps

import detectors
from fuse import wbf

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES_RU = ["Болтовое соединение", "Отсутствие болта"]
MAX_SIDE = 2048
IMG_EXT = (".jpg", ".jpeg", ".png")


class Detector:
    """Ансамбль с запасным вариантом: при любой ошибке ансамбля дальше работает одна модель со своим порогом."""

    def __init__(self, cfg, mode="ensemble", profile="balanced", thr=None, root=None):
        self.cfg, self.profile, self.user_thr, self.root = cfg, profile, thr, root
        self.single, self.members, self.mode = None, None, mode
        if mode == "ensemble":
            try:
                self.members = [detectors.load(s, root) for s in cfg["ensemble"]]
            except Exception as e:  # нет файла весов, не установлена библиотека и т.п.
                self._fallback(f"ансамбль не загрузился ({type(e).__name__}: {e})")
        if self.mode == "single":
            self._load_single()

    def _load_single(self):
        if self.single is None:
            self.single = detectors.load(self.cfg["single"], self.root)

    def _fallback(self, why):
        print(f"ВНИМАНИЕ: {why}; дальше работает одна модель", flush=True)
        self.mode, self.members = "single", None
        self._load_single()

    @property
    def thr(self):
        return self.user_thr if self.user_thr is not None else self.cfg["thresholds"][self.mode][self.profile]

    def __call__(self, img):
        if self.mode == "ensemble":
            try:
                preds = wbf([m(img) for m in self.members], iou=self.cfg["wbf_iou"])
                return [p for p in preds if p["score"] >= self.thr]
            except Exception as e:
                self._fallback(f"ансамбль упал на кадре ({type(e).__name__}: {e})")
        return [p for p in self.single(img) if p["score"] >= self.thr]


def prepare(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = min(1.0, MAX_SIDE / max(img.size))
    return img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS) if k < 1 else img


def main():
    ap = argparse.ArgumentParser(description="Детекция болтовых соединений (RF-DETR и D-FINE, Apache-2.0)")
    ap.add_argument("images")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=os.path.join(HERE, "models", "bolts.json"))
    ap.add_argument("--mode", default="ensemble", choices=["ensemble", "single"], help="ансамбль из трёх моделей или одна лучшая модель")
    ap.add_argument("--profile", default="balanced", choices=["balanced", "precision", "recall"],
                    help="порог: balanced — баланс, precision — точность около 0,95, recall — полнота около 0,85–0,88")
    ap.add_argument("--thr", type=float, default=None, help="свой порог уверенности вместо профиля")
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, "predictions", os.path.basename(os.path.normpath(args.images)))
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    os.makedirs(os.path.join(out, "preview"), exist_ok=True)
    det = Detector(detectors.read_config(args.config), args.mode, args.profile, args.thr, os.path.dirname(args.config))
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(IMG_EXT) and not f.startswith("."))
    rows = []
    with zipfile.ZipFile(os.path.join(out, "cvat_yolo_det.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n, f in enumerate(files, 1):
            stem = os.path.splitext(f)[0]
            work = prepare(os.path.join(args.images, f))
            preds = det(work)
            w, h = work.size
            text = "".join(f"{p['category_id']} {(p['bbox'][0] + p['bbox'][2] / 2) / w:.6f} {(p['bbox'][1] + p['bbox'][3] / 2) / h:.6f} "
                           f"{p['bbox'][2] / w:.6f} {p['bbox'][3] / h:.6f}\n" for p in preds)
            with open(os.path.join(out, "labels", stem + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(text)
            z.writestr(f"labels/train/{stem}.txt", text)
            vis = np.array(work)[..., ::-1].copy()
            t = max(2, round(max(w, h) / 500))
            for p in preds:
                x, y, bw, bh = p["bbox"]
                color = (0, 255, 0) if p["category_id"] == 0 else (0, 0, 255)
                cv2.rectangle(vis, (round(x), round(y)), (round(x + bw), round(y + bh)), color, t)
                cv2.putText(vis, f"{p['score']:.2f}", (round(x), max(12, round(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, color, max(1, t // 2))
            s = min(1.0, 1280 / max(w, h))
            cv2.imwrite(os.path.join(out, "preview", stem + ".jpg"), cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
            rows.append([f, sum(p["category_id"] == 0 for p in preds), sum(p["category_id"] == 1 for p in preds), det.mode])
            print(f"[{n}/{len(files)}] {f}: болтов {rows[-1][1]}, отсутствий {rows[-1][2]}", flush=True)
        z.writestr("data.yaml", "path: ./\ntrain: train.txt\nnames:\n" + "".join(f'  {i}: "{n}"\n' for i, n in enumerate(NAMES_RU)))
        z.writestr("train.txt", "".join(f"images/train/{f}\n" for f in files))
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh, delimiter=";")
        wr.writerow(["file", "bolts", "missing_bolts", "mode"])
        wr.writerows(rows)
    print(f"готово: {out} (режим {det.mode}, порог {det.thr})")


if __name__ == "__main__":
    main()
