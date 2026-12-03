"""Сравнение запусков на valid с интервалом по площадкам: python boot.py A B [C ...] — разницы относительно первого."""
import collections
import csv
import json
import os
import sys

import numpy as np

from evalutil import coco_metrics
from fuse import wbf

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, ids, split="valid"):
    parts = [[p for p in json.load(open(os.path.join(HERE, "runs", n, f"preds_{split}.json"))) if p["image_id"] in ids] for n in name.split("+")]
    return parts[0] if len(parts) == 1 else wbf(parts)


def main(names, split="valid", n_boot=150):
    gt_path = os.path.join(HERE, "data", split, "_annotations.coco.json")
    G = json.load(open(gt_path))
    ids = {i["id"] for i in G["images"]}
    P = [load(n, ids, split) for n in names]
    site = {int(r["file"][:5]): r["site"] for r in csv.DictReader(open(os.path.join(HERE, "data", "index.csv"), encoding="utf-8-sig"), delimiter=";") if r["split"] == split}
    sites = sorted(set(site.values()))
    by = {s: [i for i in ids if site[i] == s] for s in sites}
    A = collections.defaultdict(list)
    for a in G["annotations"]:
        A[a["image_id"]].append(a)
    PB = [collections.defaultdict(list) for _ in P]
    for k, pl in enumerate(P):
        for p in pl:
            PB[k][p["image_id"]].append(p)
    im = {i["id"]: i for i in G["images"]}
    rng, D = np.random.default_rng(0), []
    tmp = f"/tmp/bolts/boot_{os.getpid()}.json"
    for _ in range(n_boot):
        pick = [i for s in rng.choice(sites, len(sites)) for i in by[s]]
        imgs, anns, newp = [], [], [[] for _ in P]
        for n, i in enumerate(pick):
            imgs.append({**im[i], "id": n})
            anns += [{**a, "image_id": n, "id": len(anns) + k + 1} for k, a in enumerate(A[i])]
            for k in range(len(P)):
                newp[k] += [{**p, "image_id": n} for p in PB[k][i]]
        json.dump({"images": imgs, "annotations": anns, "categories": G["categories"]}, open(tmp, "w"))
        D.append([coco_metrics(tmp, p)["bolt_mAP"] for p in newp])
    D = np.array(D)
    full = [coco_metrics(gt_path, p)["bolt_mAP"] for p in P]
    print(f"{names[0]}: mAP {full[0]:.3f}")
    for k in range(1, len(names)):
        d = D[:, k] - D[:, 0]
        print(f"{names[k]}: mAP {full[k]:.3f}; разница с {names[0]} {full[k] - full[0]:+.3f}, 90% интервал [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]")


if __name__ == "__main__":
    main(sys.argv[1:])
