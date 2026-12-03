"""Точность и полнота (IoU 0,5, класс «болт») для моделей и ансамблей: выбор порога на valid, проверка на test."""
import json
import os

import numpy as np

from evalutil import pr_curve
from fuse import wbf

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, split, key="full"):
    tta = os.path.join(HERE, "runs", name, f"tta_{split}.json")
    if os.path.exists(tta):
        return json.load(open(tta))[key]
    if key != "full":
        raise FileNotFoundError(tta)
    ids = {i["id"] for i in json.load(open(os.path.join(HERE, "data", split, "_annotations.coco.json")))["images"]}
    return [p for p in json.load(open(os.path.join(HERE, "runs", name, f"preds_{split}.json"))) if p["image_id"] in ids]


def combine(names, split, flip=False, iou=0.6):
    lists = [load(n, split, k) for n in names for k in (("full", "flip") if flip else ("full",))]
    return lists[0] if len(lists) == 1 else wbf(lists, iou=iou)


def summary(preds, split, thr=None):
    gt = os.path.join(HERE, "data", split, "_annotations.coco.json")
    s, prec, rec, n = pr_curve(gt, preds)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    k = int(np.argmax(f1)) if thr is None else max(0, int((s >= thr).sum()) - 1)
    r_at_p90 = float(rec[prec >= 0.90].max()) if (prec >= 0.90).any() else 0.0
    p_at_r85 = float(prec[rec >= 0.85].max()) if (rec >= 0.85).any() else 0.0
    return {"thr": float(s[k]) if thr is None else thr, "P": float(prec[k]), "R": float(rec[k]), "F1": float(f1[k]), "R@P90": r_at_p90, "P@R85": p_at_r85}
