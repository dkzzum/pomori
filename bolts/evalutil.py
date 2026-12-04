"""Оценка детекции: COCO mAP и точность/полнота/F1 при IoU 0,5 для класса «болт»."""
import contextlib
import io
import json

import numpy as np


def coco_metrics(gt_path, preds, max_dets=100):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(gt_path)
        if not preds:
            return {"mAP": 0.0, "mAP50": 0.0}
        dt = gt.loadRes(preds)
        out = {}
        for name, cats in (("", None), ("bolt_", [0]), ("missing_", [1])):
            ev = COCOeval(gt, dt, "bbox")
            ev.params.maxDets = [1, 10, max_dets]
            if cats is not None:
                ev.params.catIds = cats
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            s = ev.stats
            out.update({f"{name}mAP": s[0], f"{name}mAP50": s[1], f"{name}AP_small": s[3], f"{name}AP_medium": s[4], f"{name}AP_large": s[5], f"{name}AR": s[8]})
    return {k: round(float(v), 4) for k, v in out.items()}


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    y1 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter + 1e-9)


def pr_curve(gt_path, preds, cat=0, iou=0.5):
    """Жадное сопоставление по убыванию уверенности; возвращает пороги, точность, полноту."""
    with open(gt_path, encoding="utf-8") as f:
        gt = json.load(f)
    g = {}
    for a in gt["annotations"]:
        if a["category_id"] == cat:
            g.setdefault(a["image_id"], []).append(a["bbox"])
    p = {}
    for d in preds:
        if d["category_id"] == cat:
            p.setdefault(d["image_id"], []).append(d)
    scores, hits = [], []
    for img, dets in p.items():
        dets = sorted(dets, key=lambda d: -d["score"])
        m = iou_matrix([d["bbox"] for d in dets], g.get(img, []))
        used = set()
        for k, d in enumerate(dets):
            j = max((j for j in range(m.shape[1]) if j not in used and m[k, j] >= iou), key=lambda j: m[k, j], default=None)
            if j is not None:
                used.add(j)
            scores.append(d["score"])
            hits.append(j is not None)
    n_gt = sum(len(v) for v in g.values())
    order = np.argsort(-np.array(scores))
    tp = np.cumsum(np.array(hits)[order])
    s = np.array(scores)[order]
    prec, rec = tp / (np.arange(len(tp)) + 1), tp / max(1, n_gt)
    return s, prec, rec, n_gt


def best_f1(gt_path, preds, cat=0, iou=0.5):
    s, prec, rec, n_gt = pr_curve(gt_path, preds, cat, iou)
    if not len(s):
        return {"f1": 0.0, "thr": 0.5, "precision": 0.0, "recall": 0.0, "n_gt": n_gt}
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    k = int(np.argmax(f1))
    return {"f1": round(float(f1[k]), 4), "thr": round(float(s[k]), 3), "precision": round(float(prec[k]), 4), "recall": round(float(rec[k]), 4), "n_gt": n_gt}


def at_threshold(gt_path, preds, thr, cat=0, iou=0.5):
    s, prec, rec, n_gt = pr_curve(gt_path, preds, cat, iou)
    k = int((s >= thr).sum()) - 1
    if k < 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {"precision": round(float(prec[k]), 4), "recall": round(float(rec[k]), 4), "f1": round(float(2 * prec[k] * rec[k] / (prec[k] + rec[k] + 1e-9)), 4)}


def predict_split(model, data_dir, split, threshold=0.02, batch=8):
    """Предсказания модели RF-DETR для части набора в формате COCO results (координаты уменьшенных кадров)."""
    import os

    from PIL import Image

    with open(os.path.join(data_dir, split, "_annotations.coco.json"), encoding="utf-8") as f:
        images = json.load(f)["images"]
    preds = []
    for k in range(0, len(images), batch):
        chunk = images[k:k + batch]
        dets = model.predict([Image.open(os.path.join(data_dir, split, im["file_name"])).convert("RGB") for im in chunk], threshold=threshold)
        dets = dets if isinstance(dets, list) else [dets]
        for im, d in zip(chunk, dets):
            for (x0, y0, x1, y1), sc, c in zip(d.xyxy.tolist(), d.confidence.tolist(), d.class_id.tolist()):
                preds.append({"image_id": im["id"], "category_id": int(c), "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)], "score": round(float(sc), 4)})
    return preds
