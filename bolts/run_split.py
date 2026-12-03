"""Предсказания одной модели на части набора (обычный кадр и отражённый): python run_split.py <spec.json|inline json> <split> <out.json>"""
import json
import os
import sys
import time

from PIL import Image

import detectors

HERE = os.path.dirname(os.path.abspath(__file__))
spec, split, out = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
det = detectors.load(spec)
gt = json.load(open(os.path.join(HERE, "data", split, "_annotations.coco.json")))
full, flip, t0 = [], [], time.time()
for im in gt["images"]:
    img = Image.open(os.path.join(HERE, "data", split, im["file_name"])).convert("RGB")
    for acc, preds in ((full, det(img)), (flip, detectors.flipped(det, img))):
        acc += [{**p, "image_id": im["id"], "bbox": [round(v, 1) for v in p["bbox"]], "score": round(p["score"], 4)} for p in preds]
json.dump({"full": full, "flip": flip}, open(out, "w"))
print(split, len(gt["images"]), "фото,", f"{(time.time() - t0) / len(gt['images']) / 2:.2f} с на проход")
