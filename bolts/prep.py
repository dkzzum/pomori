"""Подготовка набора «болтовые соединения»: чистка, деление по площадкам, уменьшение до 2048 px, формат COCO.

Берёт только фото с разметкой, без готовых аугментаций (*_aug_*) и без png-дублей. Исходная папка не изменяется.
"""
import argparse
import collections
import csv
import json
import os
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Датасеты", "БолтовыеСоединения")
NAMES = ["bolt", "missing_bolt"]  # 0: Болтовое соединение, 1: Отсутствие болта
MAX_SIDE = 2048
nfc = lambda s: unicodedata.normalize("NFC", s)


def site_of(stem):
    s = nfc(stem).replace("Т2", "T2")
    m = re.match(r"T2_(?:AR)?0*(\d+)", s) or re.match(r"БИЛАЙН_0*(\d+)", s) or re.match(r"0*(\d{3,6})_", s)
    if m:
        return m.group(1)
    m = re.match(r"МТС_ ?(\d+)[_-]0*(\d+)", s)
    if m:
        return f"MTS{m.group(1)}_{m.group(2)}"
    m = re.match(r"(?:IMG_)?(20\d{6})_\d{6}", s)
    if m:
        return "D" + m.group(1)
    m = re.match(r"(P\d{3})\d+$", s)
    if m:
        return m.group(1)
    return re.sub(r"[_ ]?\d+$", "", s)


def dhash(img, n=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=os.path.join(ROOT, "bolts", "data"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    img_dir, lbl_dir = os.path.join(args.src, "images", "train"), os.path.join(args.src, "labels", "train")
    files = {}
    for f in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(f)
        if f.startswith(".") or "_aug_" in stem or not os.path.exists(os.path.join(lbl_dir, stem + ".txt")):
            continue
        if nfc(stem) not in files or ext.lower() != ".png":
            files[nfc(stem)] = f
    items, hashes = [], []
    for k, (stem, f) in enumerate(sorted(files.items())):
        img = np.array(ImageOps.exif_transpose(Image.open(os.path.join(img_dir, f))).convert("RGB"))
        oh, ow = img.shape[:2]
        s = MAX_SIDE / max(oh, ow)
        if s < 1:
            img = cv2.resize(img, (round(ow * s), round(oh * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        boxes = []
        with open(os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt"), encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    c, x, y, bw, bh = line.split()
                    x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
                    x0, y0, x1, y1 = max(0, x - bw / 2), max(0, y - bh / 2), min(w, x + bw / 2), min(h, y + bh / 2)
                    if x1 - x0 >= 1 and y1 - y0 >= 1:
                        boxes.append((int(c), x0, y0, x1 - x0, y1 - y0))
        items.append({"id": k, "file": f"{k:05d}.jpg", "src": f, "site": site_of(stem), "w": w, "h": h, "ow": ow, "oh": oh,
                      "boxes": boxes, "img": img})
        hashes.append(dhash(img))
    # группы: одна площадка либо почти одинаковые кадры (чтобы копии не попали в разные части)
    parent = list(range(len(items)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for i, it in enumerate(items):
        parent[find(i)] = find(first.setdefault(it["site"], i))
    H = np.array(hashes, np.uint8)
    dist = (H[:, None, :] != H[None, :, :]).sum(2)
    dups = [(i, j) for i, j in zip(*np.where(np.triu(dist <= 12, 1)))]
    for i, j in dups:
        parent[find(i)] = find(j)
    groups = collections.defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    rng = np.random.default_rng(args.seed)
    target = {"train": 0.70, "valid": 0.15, "test": 0.15}
    count = {k: 0 for k in target}
    n = len(items)
    for g in order:
        # самые большие группы — в обучение, остальные распределяются так, чтобы доли сошлись
        need = {k: target[k] - count[k] / n for k in target}
        k = "train" if len(g) > 0.08 * n else max(need, key=lambda k: (need[k], rng.random()))
        count[k] += len(g)
        for i in g:
            items[i]["split"] = k
    for it in items:
        # в valid не должно быть класса «отсутствие болта»: по одной рамке выбор лучшей эпохи превращается в лотерею
        if it["split"] == "valid" and any(b[0] == 1 for b in it["boxes"]):
            it["split"] = "excluded"
    for split in target:
        os.makedirs(os.path.join(args.out, split), exist_ok=True)
        coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": n_, "supercategory": "none"} for i, n_ in enumerate(NAMES)]}
        for it in items:
            if it["split"] != split:
                continue
            cv2.imwrite(os.path.join(args.out, split, it["file"]), it["img"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            coco["images"].append({"id": it["id"], "file_name": it["file"], "width": it["w"], "height": it["h"]})
            for c, x, y, bw, bh in it["boxes"]:
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": it["id"], "category_id": c,
                                            "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)], "area": round(bw * bh, 1), "iscrowd": 0})
        with open(os.path.join(args.out, split, "_annotations.coco.json"), "w", encoding="utf-8") as f:
            json.dump(coco, f)
        cls = collections.Counter(a["category_id"] for a in coco["annotations"])
        print(f"{split}: фото {len(coco['images'])}, площадок {len({it['site'] for it in items if it['split'] == split})}, рамок по классам {dict(sorted(cls.items()))}")
    with open(os.path.join(args.out, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["file", "split", "source", "site", "width", "height", "orig_width", "orig_height", "boxes"])
        wr.writerows([[it["file"], it["split"], it["src"], it["site"], it["w"], it["h"], it["ow"], it["oh"], len(it["boxes"])] for it in items])
    print(f"всего фото {n}, групп {len(groups)}, пар почти одинаковых кадров {len(dups)}")


if __name__ == "__main__":
    main()
