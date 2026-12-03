import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch

from common import make_folds, metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def hsv_rule(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (5, 70, 40), (25, 255, 230))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def tile(a, cell):
    k = cell / max(a.shape[:2])
    a = cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
    c = np.full((cell, cell, 3), 255, np.uint8)
    h, w = a.shape[:2]
    c[(cell - h) // 2:(cell - h) // 2 + h, (cell - w) // 2:(cell - w) // 2 + w] = a
    return c


def diff_view(img, y, p):
    out = (img * 0.45).astype(np.uint8)
    for m, color in ((y & p, (255, 255, 0)), (y & ~p, (0, 110, 255)), (~y & p, (255, 0, 0))):
        out[m] = (0.4 * img[m] + 0.6 * np.array(color)).astype(np.uint8)
    out[~(y | p)] = img[~(y | p)]
    return out


def main():
    ap = argparse.ArgumentParser(description="Оценка по предсказаниям на невиденных объектах (runs/oof)")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--top", type=int, default=36, help="сколько фото с наибольшим расхождением вынести на листы")
    ap.add_argument("--tag", default="clean", choices=["clean", "asis"], help="какая модель: на очищенной разметке или на исходной")
    ap.add_argument("--truth", default=None, choices=["clean", "asis"], help="с какой разметкой сравнивать (по умолчанию как --tag)")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    suffix = {"clean": "mc", "asis": "m"}[args.truth or args.tag]
    name = args.tag if (args.truth or args.tag) == args.tag else f"{args.tag}_vs_{args.truth}"
    oof = os.path.join(args.run, f"oof_{args.tag}")
    model_path = args.model or os.path.join(ROOT, "models", f"defect_unet_{args.tag}_all.pt")
    cache = os.path.join(args.run, "cache")
    with open(os.path.join(cache, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    meta = [m for m in meta if os.path.exists(os.path.join(oof, f"{m['i']}.png"))]
    fold_of = make_folds(json.load(open(os.path.join(cache, "meta.json"), encoding="utf-8")), args.folds)
    R = [np.load(os.path.join(cache, f"{m['i']}_{suffix}.npy")) for m in meta]
    Y, V = [r == 1 for r in R], [r != 255 for r in R]
    P = [cv2.imread(os.path.join(oof, f"{m['i']}.png"), cv2.IMREAD_GRAYSCALE) for m in meta]

    sweep = {}
    for t in np.arange(0.05, 0.81, 0.05):
        c = np.zeros(3, np.int64)
        for y, v, p in zip(Y, V, P):
            q = (p >= round(t * 255)) & v
            c += [(y & q).sum(), (~y & q).sum(), (y & ~q).sum()]
        sweep[round(float(t), 2)] = metrics(*c.tolist())
    thr = max(sweep, key=lambda t: sweep[t]["dice"])

    rows, tot, hsv_tot, per_fold = [], np.zeros(3, np.int64), np.zeros(3, np.int64), {}
    for m, y, v, p in zip(meta, Y, V, P):
        q = (p >= round(thr * 255)) & v
        c = np.array([(y & q).sum(), (~y & q).sum(), (y & ~q).sum()], np.int64)
        tot += c
        per_fold[fold_of[m["site"]]] = per_fold.get(fold_of[m["site"]], np.zeros(3, np.int64)) + c
        hq = hsv_rule(np.load(os.path.join(cache, f"{m['i']}.npy"))) & v
        hsv_tot += [(y & hq).sum(), (~y & hq).sum(), (y & ~hq).sum()]
        n = y.size
        rows.append({"file": m["file"], "site": m["site"], "fold": fold_of[m["site"]], "label_pct": 100 * y.sum() / n,
                     "pred_pct": 100 * q.sum() / n, "iou": metrics(*c.tolist())["iou"], "model_only_pct": 100 * c[1] / n,
                     "label_only_pct": 100 * c[2] / n, "i": m["i"]})
    lab = np.array([r["label_pct"] for r in rows]); pred = np.array([r["pred_pct"] for r in rows])
    res = {
        "images": len(rows), "threshold": thr,
        "model": {k: round(v, 3) for k, v in metrics(*tot.tolist()).items()},
        "hsv_rule": {k: round(v, 3) for k, v in metrics(*hsv_tot.tolist()).items()},
        "per_fold_iou": {str(k): round(metrics(*v.tolist())["iou"], 3) for k, v in sorted(per_fold.items())},
        "median_image_iou": round(float(np.median([r["iou"] for r in rows if r["label_pct"] > 0])), 3),
        "area_pct_mean_abs_error": round(float(np.abs(lab - pred).mean()), 2),
        "area_pct_median_abs_error": round(float(np.median(np.abs(lab - pred))), 2),
        "area_pct_correlation": round(float(np.corrcoef(lab, pred)[0, 1]), 3),
        "threshold_sweep_dice": {str(t): round(v["dice"], 3) for t, v in sweep.items()},
    }
    with open(os.path.join(args.run, f"metrics_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

    rows.sort(key=lambda r: -(r["model_only_pct"] + r["label_only_pct"]))
    with open(os.path.join(args.run, f"review_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        cols = ["file", "site", "label_pct", "pred_pct", "iou", "model_only_pct", "label_only_pct"]
        wr.writerow(cols)
        wr.writerows([[round(r[c], 2) if isinstance(r[c], float) else r[c] for c in cols] for r in rows])
    rev = os.path.join(args.run, f"review_{name}")
    os.makedirs(rev, exist_ok=True)
    cell = 520
    for s in range(0, min(args.top, len(rows)), 6):
        tiles = []
        for r in rows[s:s + 6]:
            img = np.load(os.path.join(cache, f"{r['i']}.npy"))
            raw = np.load(os.path.join(cache, f"{r['i']}_{suffix}.npy"))
            y = raw == 1
            p = (cv2.imread(os.path.join(oof, f"{r['i']}.png"), cv2.IMREAD_GRAYSCALE) >= round(thr * 255)) & (raw != 255)
            tiles += [tile(img, cell), tile(diff_view(img, y, p), cell)]
        tiles += [np.full((cell, cell, 3), 255, np.uint8)] * (12 - len(tiles))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
        cv2.imwrite(os.path.join(rev, f"sheet_{s // 6 + 1:02d}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    if name == args.tag and len(per_fold) == args.folds and os.path.exists(model_path):
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
        ck["thr"] = thr
        torch.save(ck, model_path)
        print("порог", thr, "записан в", model_path)


if __name__ == "__main__":
    main()
