"""Проверка приёмов на этапе распознавания (отражение, фрагменты) на valid без переобучения."""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from evalutil import best_f1, coco_metrics
from fuse import wbf

HERE = os.path.dirname(os.path.abspath(__file__))


def dets_to_preds(d, image_id, dx=0, dy=0, flip_w=None, thr=0.02):
    out = []
    for (x0, y0, x1, y1), sc, c in zip(d.xyxy.tolist(), d.confidence.tolist(), d.class_id.tolist()):
        if flip_w is not None:
            x0, x1 = flip_w - x1, flip_w - x0
        out.append({"image_id": image_id, "category_id": int(c), "bbox": [round(x0 + dx, 1), round(y0 + dy, 1), round(x1 - x0, 1), round(y1 - y0, 1)], "score": round(float(sc), 4)})
    return out


def tiles(w, h, n=2, overlap=0.25):
    tw, th = int(w / (n - (n - 1) * overlap)), int(h / (n - (n - 1) * overlap))
    xs = [round(i * (w - tw) / (n - 1)) for i in range(n)]
    ys = [round(i * (h - th) / (n - 1)) for i in range(n)]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--size", default="medium")
    ap.add_argument("--resolution", type=int, default=1280)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import rfdetr

    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[args.size]
    model = cls(pretrain_weights=args.weights, resolution=args.resolution)
    data = os.path.join(HERE, "data")
    gt_path = os.path.join(data, args.split, "_annotations.coco.json")
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)
    images = gt["images"][:args.limit] if args.limit else gt["images"]
    full, flip, tile = [], [], []
    t0 = time.time()
    for k, im in enumerate(images):
        img = Image.open(os.path.join(data, args.split, im["file_name"])).convert("RGB")
        full += dets_to_preds(model.predict(img, threshold=0.02), im["id"])
        flip += dets_to_preds(model.predict(img.transpose(Image.FLIP_LEFT_RIGHT), threshold=0.02), im["id"], flip_w=img.width)
        if max(img.size) > 1000:
            for x0, y0, x1, y1 in tiles(*img.size):
                tile += dets_to_preds(model.predict(img.crop((x0, y0, x1, y1)), threshold=0.02), im["id"], dx=x0, dy=y0)
        if k % 20 == 0:
            print(k, f"{time.time() - t0:.0f}s", flush=True)
    if args.limit:
        ids = {im["id"] for im in images}
        gt["images"], gt["annotations"] = images, [a for a in gt["annotations"] if a["image_id"] in ids]
        gt_path = "/tmp/bolts/gt_limit.json"
        json.dump(gt, open(gt_path, "w"))
    variants = {"full": full, "full+flip": wbf([full, flip]), "full+tiles": wbf([full, wbf([tile])]), "full+flip+tiles": wbf([full, flip, wbf([tile])]),
                "tiles only": wbf([tile])}
    for name, p in variants.items():
        m, f = coco_metrics(gt_path, p), best_f1(gt_path, p)
        print(f"{name:<18} mAP {m['bolt_mAP']:.3f} mAP50 {m['bolt_mAP50']:.3f} small {m['bolt_AP_small']:.3f} med {m['bolt_AP_medium']:.3f} large {m['bolt_AP_large']:.3f} | F1 {f['f1']:.3f} P {f['precision']:.3f} R {f['recall']:.3f} thr {f['thr']:.2f}")
    if args.out:
        json.dump({"full": full, "flip": flip, "tile": tile}, open(args.out, "w"))


if __name__ == "__main__":
    main()
