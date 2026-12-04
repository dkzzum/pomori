"""Проверка итогового кода распознавания на тесте: python check_test.py [ensemble|single] [profile]"""
import json
import os
import sys
import time

from PIL import Image

import detectors
from evalutil import at_threshold
from predict import Detector

HERE = os.path.dirname(os.path.abspath(__file__))
mode, profile = (sys.argv + ["ensemble", "balanced"])[1:3]
det = Detector(detectors.read_config(os.path.join(HERE, "models", "bolts.json")), mode, profile)
gt_path = os.path.join(HERE, "data", "test", "_annotations.coco.json")
preds, t0 = [], time.time()
images = json.load(open(gt_path))["images"]
for im in images:
    preds += [{**p, "image_id": im["id"]} for p in det(Image.open(os.path.join(HERE, "data", "test", im["file_name"])).convert("RGB"))]
print(mode, profile, "порог", det.thr, at_threshold(gt_path, preds, 0.0), f"{(time.time() - t0) / len(images):.2f} с на фото")
