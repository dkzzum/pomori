"""Доразметка моделью фото без разметки (для обучения): только площадки, которых нет в valid/test.

    .venv/bin/python pseudo.py --thr 0.6   ->  data_pl/train/*.jpg + _annotations.coco.json
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

import detectors
from fuse import wbf
from predict import MAX_SIDE
from prep import SRC, nfc, site_of

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--models", nargs="+", default=["m1280:medium:1280", "l1280:large:1280"])
    ap.add_argument("--out", default=os.path.join(HERE, "data_pl"))
    args = ap.parse_args()
    models = [detectors.load({"kind": "rfdetr", "file": n + ".pth", "size": s, "resolution": int(r)}) for n, s, r in (m.split(":") for m in args.models)]
    with open(os.path.join(HERE, "data", "index.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    held = {r["site"] for r in rows if r["split"] in ("valid", "test", "excluded")}
    img_dir, lbl_dir = os.path.join(SRC, "images", "train"), os.path.join(SRC, "labels", "train")
    files = [f for f in sorted(os.listdir(img_dir)) if not f.startswith(".") and "_aug_" not in f and f.lower().endswith((".jpg", ".jpeg"))
             and not os.path.exists(os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt"))]
    keep = [f for f in files if site_of(nfc(os.path.splitext(f)[0])) not in held]
    print(f"без разметки: {len(files)}, из них на площадках вне valid/test: {len(keep)}", flush=True)
    os.makedirs(os.path.join(args.out, "train"), exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "bolt", "supercategory": "none"}, {"id": 1, "name": "missing_bolt", "supercategory": "none"}]}
    for k, f in enumerate(keep):
        img = ImageOps.exif_transpose(Image.open(os.path.join(img_dir, f))).convert("RGB")
        s = min(1.0, MAX_SIDE / max(img.size))
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS) if s < 1 else img
        preds = wbf([p for m in models for p in (m(img), detectors.flipped(m, img))])
        name, iid = f"pl_{k:05d}.jpg", 100000 + k
        img.save(os.path.join(args.out, "train", name), quality=92)
        coco["images"].append({"id": iid, "file_name": name, "width": img.width, "height": img.height, "source": f})
        for p in preds:
            if p["category_id"] == 0 and p["score"] >= args.thr:
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid, "category_id": 0, "bbox": [round(v, 1) for v in p["bbox"]],
                                            "area": round(p["bbox"][2] * p["bbox"][3], 1), "iscrowd": 0, "score": round(p["score"], 3)})
        if k % 25 == 0:
            print(k, len(coco["annotations"]), flush=True)
    with open(os.path.join(args.out, "train", "_annotations.coco.json"), "w", encoding="utf-8") as f:
        json.dump(coco, f)
    n = collections_counter(coco)
    print(f"фото {len(coco['images'])}, рамок {len(coco['annotations'])}, фото без рамок {n}")


def collections_counter(coco):
    with_boxes = {a["image_id"] for a in coco["annotations"]}
    return sum(im["id"] not in with_boxes for im in coco["images"])


if __name__ == "__main__":
    main()
