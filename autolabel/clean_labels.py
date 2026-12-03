import argparse
import csv
import json
import os

import cv2
import numpy as np

from common import IMAGES, LABELS, build_cache, clean_mask, read_polys
from evaluate import tile
from scene import background_prob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Убрать из разметки то, что лежит на фоне (небо, растительность, земля, человек)")
    ap.add_argument("--images", default=IMAGES)
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(LABELS), "labels_clean"))
    ap.add_argument("--run", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--thr", type=float, default=0.9, help="вероятность фона, выше которой разметка убирается")
    ap.add_argument("--ignore-thr", type=float, default=0.5, help="вероятность фона, выше которой разметка не учитывается при обучении")
    ap.add_argument("--sheets", type=int, default=36)
    args = ap.parse_args()
    cache, scene = os.path.join(args.run, "cache"), os.path.join(args.run, "scene")
    meta = build_cache(args.images, args.labels, cache)
    os.makedirs(scene, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for m in meta:
        img = np.load(os.path.join(cache, f"{m['i']}.npy"))
        sp = os.path.join(scene, f"{m['i']}.png")
        if not os.path.exists(sp):
            cv2.imwrite(sp, np.round(background_prob(img) * 255).astype(np.uint8))
        prob = cv2.imread(sp, cv2.IMREAD_GRAYSCALE)
        bg = prob >= round(args.thr * 255)
        y = np.load(os.path.join(cache, f"{m['i']}_m.npy")) > 0
        mc = clean_mask(y, prob, args.thr, args.ignore_thr)
        np.save(os.path.join(cache, f"{m['i']}_mc.npy"), mc)
        src = os.path.join(args.labels, m["stem"] + ".txt")
        lines = [ln for ln in open(src, encoding="utf-8").read().splitlines() if ln.strip()] if os.path.exists(src) else []
        keep = []
        for ln, p in zip(lines, read_polys(src)):
            q = np.clip(np.round(p * [m["w"], m["h"]]).astype(np.int32), 0, [m["w"] - 1, m["h"] - 1])
            x0, y0 = q.min(0)
            x1, y1 = q.max(0) + 1
            pm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(pm, [q - [x0, y0]], 1)
            if (pm & bg[y0:y1, x0:x1]).sum() <= 0.5 * pm.sum():
                keep.append(ln)
        with open(os.path.join(args.out, m["stem"] + ".txt"), "w", encoding="utf-8") as f:
            f.write("".join(ln + "\n" for ln in keep))
        rows.append({"file": m["file"], "i": m["i"], "label_pct": 100 * y.mean(), "removed_pct": 100 * (y & bg).mean(),
                     "removed_share": float((y & bg).sum() / max(1, y.sum())), "polygons": len(lines), "polygons_kept": len(keep)})
    tot_lab = sum(r["label_pct"] for r in rows)
    print(f"фото: {len(rows)}; убрано {100 * sum(r['removed_pct'] for r in rows) / tot_lab:.1f}% размеченной площади; "
          f"полигонов {sum(r['polygons'] for r in rows)} -> {sum(r['polygons_kept'] for r in rows)}; "
          f"фото, где убрано больше 10% разметки: {sum(r['removed_share'] > 0.1 for r in rows)}")
    rows.sort(key=lambda r: -r["removed_pct"])
    with open(os.path.join(args.run, "cleaning.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        cols = ["file", "label_pct", "removed_pct", "removed_share", "polygons", "polygons_kept"]
        wr.writerow(cols)
        wr.writerows([[round(r[c], 3) if isinstance(r[c], float) else r[c] for c in cols] for r in rows])
    out = os.path.join(args.run, "cleaning")
    os.makedirs(out, exist_ok=True)
    cell = 520
    for s in range(0, min(args.sheets, len(rows)), 6):
        tiles = []
        for r in rows[s:s + 6]:
            img = np.load(os.path.join(cache, f"{r['i']}.npy"))
            y = np.load(os.path.join(cache, f"{r['i']}_m.npy")) > 0
            mc = np.load(os.path.join(cache, f"{r['i']}_mc.npy"))
            vis = img.copy()
            for mk, color in ((mc == 1, (255, 255, 0)), (mc == 255, (0, 110, 255)), (y & (mc == 0), (255, 0, 0))):
                vis[mk] = (0.4 * img[mk] + 0.6 * np.array(color)).astype(np.uint8)
            tiles += [tile(img, cell), tile(vis, cell)]
        tiles += [np.full((cell, cell, 3), 255, np.uint8)] * (12 - len(tiles))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
        cv2.imwrite(os.path.join(out, f"sheet_{s // 6 + 1:02d}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
