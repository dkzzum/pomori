"""Подготовка набора «дефекты болтовых соединений» для бинарных классификаторов.

Читает Датасеты/Классификация (папки-классы, одна картинка может лежать в нескольких), пишет cls/data:
картинки без дублей и index.csv с пятью признаками-дефектами, площадкой и частью (dev с номером фолда / test).
Исходная папка не изменяется.
"""
import collections
import csv
import hashlib
import os
import re
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bolts"))
from prep import site_of  # noqa: E402

SRC = os.path.join(ROOT, "Датасеты", "Классификация")
OUT = os.path.join(ROOT, "cls", "data")
DEFECTS = ["bolt_corrosion", "nut_corrosion", "missing_lock_nut", "loose_bolt", "insufficient_threads"]
FOLDS = 5
nfc = lambda s: unicodedata.normalize("NFC", s)


def main():
    uniq = {}
    for split in ("train", "val"):
        for cls in ["normal"] + DEFECTS:
            folder = os.path.join(SRC, split, cls)
            for f in sorted(os.listdir(folder)):
                if f.startswith("."):
                    continue
                path = os.path.join(folder, f)
                with open(path, "rb") as fh:
                    h = hashlib.md5(fh.read()).hexdigest()
                u = uniq.setdefault(h, {"labels": set(), "name": nfc(f), "path": path})
                u["labels"].add(cls)
    with open(os.path.join(ROOT, "bolts", "data", "index.csv"), encoding="utf-8-sig") as f:
        bolt_split = {}
        for r in csv.DictReader(f, delimiter=";"):
            bolt_split.setdefault(r["site"], r["split"])
    items = []
    for h, u in sorted(uniq.items(), key=lambda kv: (kv[1]["name"], kv[0])):
        stem = os.path.splitext(u["name"])[0]
        staged = re.fullmatch(r"IMG_\d{4}", stem) is not None  # постановочные полные кадры 4032×3024
        site = "staged" if staged else site_of(re.sub(r"_crop_\d+$", "", stem))
        part = "staged" if staged else ("test" if bolt_split.get(site) == "test" else "dev")
        items.append({"id": len(items), "name": u["name"], "path": u["path"], "site": site, "part": part, "labels": u["labels"],
                      "conflict": "normal" in u["labels"] and len(u["labels"]) > 1})
    # фолды по площадкам внутри dev: крупные площадки раскладываются первыми, чтобы фолды вышли ровными
    sites = collections.Counter(it["site"] for it in items if it["part"] == "dev")
    load, fold_of = [0] * FOLDS, {}
    for s, n in sorted(sites.items(), key=lambda kv: (-kv[1], kv[0])):
        k = int(np.argmin(load))
        load[k] += n
        fold_of[s] = k
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    rows = []
    for it in items:
        img = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
        if it["part"] != "staged":
            img.save(os.path.join(OUT, "img", f"{it['id']:05d}.png"))
        else:  # полный кадр: уменьшается до 2048 px, болт с него вырезает детектор (modal_cls.py::crop_staged)
            k = 2048 / max(img.size)
            os.makedirs(os.path.join(OUT, "staged_src"), exist_ok=True)
            img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS).save(os.path.join(OUT, "staged_src", f"{it['id']:05d}.jpg"), quality=90)
        rows.append([f"{it['id']:05d}.png", it["name"], it["site"], it["part"], fold_of.get(it["site"], -1), img.width, img.height,
                     int("normal" in it["labels"]), int(it["conflict"])] + [int(d in it["labels"]) for d in DEFECTS] + [it["path"]])
    with open(os.path.join(OUT, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["file", "source", "site", "part", "fold", "width", "height", "normal", "conflict"] + DEFECTS + ["path"])
        wr.writerows(rows)
    for part in ("dev", "test", "staged"):
        sub = [r for r in rows if r[3] == part]
        print(f"{part}: картинок {len(sub)}, площадок {len({r[2] for r in sub})}, normal {sum(r[7] for r in sub)}, " +
              ", ".join(f"{d} {sum(r[9 + k] for r in sub)}" for k, d in enumerate(DEFECTS)))
    for k in range(FOLDS):
        sub = [r for r in rows if r[3] == "dev" and r[4] == k]
        print(f"  фолд {k}: {len(sub)} картинок, " + ", ".join(f"{sum(r[9 + j] for r in sub)}" for j in range(len(DEFECTS))))
    print("противоречий «normal + дефект»:", sum(r[8] for r in rows))


if __name__ == "__main__":
    main()
