import argparse
import json
import os

import cv2
import numpy as np

from common import drop_background_blobs, drop_small, make_folds, metrics, site_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRS = [round(0.05 * k, 2) for k in range(2, 17)]


def oof_dir(run, name):
    return os.path.join(run, "oof_clean") if name == "local" else os.path.join(run, "exp", name, "oof")


def counts(run, name, ref="mc", scene="scene", min_area=40):
    """По каждому фото и порогу: tp/fp/fn без постобработки и с ней (как в predict.py)."""
    cache = os.path.join(run, "cache")
    with open(os.path.join(cache, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    raw, post = np.zeros((len(meta), len(THRS), 3), np.int64), np.zeros((len(meta), len(THRS), 3), np.int64)
    for k, m in enumerate(meta):
        path = os.path.join(oof_dir(run, name), f"{m['i']}.png")
        if not os.path.exists(path):
            raise SystemExit(f"нет предсказания для {m['file']} в {name}")
        p = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        truth = np.load(os.path.join(cache, f"{m['i']}_{ref}.npy"))
        y, v = truth == 1, truth != 255
        bg = cv2.imread(os.path.join(run, scene, f"{m['i']}.png"), cv2.IMREAD_GRAYSCALE) >= round(0.9 * 255)
        for j, t in enumerate(THRS):
            q = p >= round(t * 255)
            for acc, z in ((raw, q & v), (post, (drop_background_blobs(drop_small(q, min_area), bg) > 0) & v)):
                acc[k, j] = [(y & z).sum(), (~y & z).sum(), (y & ~z).sum()]
    return meta, raw, post


def summarize(meta, raw, post):
    fold_of = make_folds(meta, 4)
    folds = np.array([fold_of[m["site"]] for m in meta])
    dice = [metrics(*post[:, j].sum(0).tolist())["dice"] for j in range(len(THRS))]
    j = int(np.argmax(dice))
    res = {"threshold": THRS[j], "post": {k: round(v, 4) for k, v in metrics(*post[:, j].sum(0).tolist()).items()},
           "raw": {k: round(v, 4) for k, v in metrics(*raw[:, j].sum(0).tolist()).items()},
           "per_fold_iou": [round(metrics(*post[folds == f, j].sum(0).tolist())["iou"], 4) for f in range(4)],
           "iou_at_0.4": round(metrics(*post[:, THRS.index(0.4)].sum(0).tolist())["iou"], 4)}
    return res, j


def main():
    ap = argparse.ArgumentParser(description="Оценка эксперимента на отложенных площадках; --base — сравнение с другим")
    ap.add_argument("name")
    ap.add_argument("--base", default=None)
    ap.add_argument("--run", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--ref", default="mc", help="эталон: mc — чистка фона старой моделью сцены, mc2 — новой")
    ap.add_argument("--scene", default="scene", help="папка карт фона для постобработки (scene или scene_large)")
    args = ap.parse_args()
    suffix = "" if (args.ref, args.scene) == ("mc", "scene") else f"_{args.ref}_{args.scene}"
    out = {}
    for name in filter(None, [args.name, args.base]):
        npz = os.path.join(args.run, "exp", f"counts_{name}{suffix}.npz")
        if os.path.exists(npz) and name != args.name:
            d = np.load(npz)
            raw, post = d["raw"], d["post"]
            with open(os.path.join(args.run, "cache", "meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
        else:
            meta, raw, post = counts(args.run, name, args.ref, args.scene)
            os.makedirs(os.path.dirname(npz), exist_ok=True)
            np.savez(npz, raw=raw, post=post)
        res, j = summarize(meta, raw, post)
        out[name] = (res, post[:, j])
        print(name, json.dumps(res, ensure_ascii=False))
    if args.base:
        a, b = out[args.name][1], out[args.base][1]
        sites = sorted({m["site"] for m in meta})
        idx = [np.array([k for k, m in enumerate(meta) if m["site"] == s]) for s in sites]
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            pick = np.concatenate([idx[i] for i in rng.integers(len(sites), size=len(sites))])
            diffs.append(metrics(*a[pick].sum(0).tolist())["iou"] - metrics(*b[pick].sum(0).tolist())["iou"])
        d = metrics(*a.sum(0).tolist())["iou"] - metrics(*b.sum(0).tolist())["iou"]
        lo, hi = np.percentile(diffs, [5, 95])
        print(f"IoU {args.name} - {args.base}: {d:+.4f}; 90% интервал по площадкам [{lo:+.4f}, {hi:+.4f}]; "
              f"доля выборок с приростом {np.mean(np.array(diffs) > 0):.2f}")


if __name__ == "__main__":
    main()
