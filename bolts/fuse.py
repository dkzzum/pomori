"""Объединение предсказаний нескольких моделей или проходов (weighted boxes fusion) и подавление дублей."""
import collections

import numpy as np

from evalutil import iou_matrix


def wbf(pred_lists, iou=0.6, weights=None):
    """pred_lists — список списков COCO results; возвращает объединённый список."""
    n = len(pred_lists)
    weights = weights or [1.0] * n
    by = collections.defaultdict(list)
    for k, preds in enumerate(pred_lists):
        for p in preds:
            by[(p["image_id"], p["category_id"])].append((p["score"] * weights[k], p["bbox"], k))
    out = []
    for (img, cat), items in by.items():
        items.sort(key=lambda t: -t[0])
        clusters = []  # [fused_box, [(score, box, model)]]
        for s, b, k in items:
            best, best_iou = None, iou
            if clusters:
                m = iou_matrix([b], [c[0] for c in clusters])[0]
                j = int(np.argmax(m))
                if m[j] >= best_iou:
                    best = j
            if best is None:
                clusters.append([list(b), [(s, b, k)]])
            else:
                c = clusters[best]
                c[1].append((s, b, k))
                w = np.array([t[0] for t in c[1]])
                c[0] = (np.array([t[1] for t in c[1]]) * w[:, None]).sum(0) / w.sum()
        for box, members in clusters:
            per_model = {}
            for s, _, k in members:
                per_model[k] = max(per_model.get(k, 0), s)
            out.append({"image_id": img, "category_id": cat, "bbox": [round(float(v), 1) for v in box], "score": round(sum(per_model.values()) / sum(weights), 4)})
    return out
