"""Внешние наборы для сегментации: собираются в томе pomorkom-defects прямо из источников, без загрузки на эту машину.

    modal run modal_ext.py --what dacl       # -> /data/ext_dacl.tar: ext_dacl/<имя>.jpg|.png, rust.txt, rust_metal.txt
    modal run modal_ext.py --what sift       # -> /data/ext_sift.tar: фото и маски SIFT-Bolt «Surface defects»
    modal run modal_ext.py --what mavecodd   # -> /data/ext_mavecodd.tar: фото и маски MaVeCoDD

Маски: 1 — дефект, 255 — не учитывается в обучении, 0 — фон. Фото уменьшаются до 1536 px по длинной стороне.
- dacl10k (CC BY-NC 4.0): зеркало Voxel51/dacl10k на Hugging Face (официальные AWS и GigaMove недоступны, декабрь 2026).
  Rust = 1; Weathering = 255 (может быть разрушением покрытия). rust_metal.txt — фото с металлическими элементами
  и без дефектов бетона.
- SIFT-Bolt «Surface defects» (только исследования и обучение): стальные мосты, полигоны YOLO, классы 0 — коррозия,
  1 — трещина, 2 — отслоение покрытия. Коррозия и отслоение = 1, трещины = 255 (у нас трещины покрытия отдельно не
  размечались). Берутся только фото с коррозией или отслоением; фото только с трещинами пропускаются.
- MaVeCoDD (CC BY 4.0): корпуса судов; маска — непочернённая часть файла *_label.jpg.
"""
import json
import os
import time

import modal

REPO = "Voxel51/dacl10k"
MAX_SIDE = 1536
CONCRETE = {"Spalling", "ExposedRebars", "Efflorescence", "Crack", "ACrack", "Hollowareas", "Cavity", "Rockpocket",
            "Restformwork", "WConccor"}
METAL = {"Bearing", "PEquipment", "Drainage", "EJoint"}

app = modal.App("pomorkom-ext")
vol = modal.Volume.from_name("pomorkom-defects")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "opencv-python-headless==5.0.0.93", "numpy==2.5.4", "huggingface_hub==2.4.0")


SIFT_URL = ("https://hnueducn-my.sharepoint.com/:u:/g/personal/zwliu_hnu_edu_cn/"
            "IQClCUuopBsESb_TcmpxHYj3AT1WcBJZkE6NheHwiIWE9Qc?e=KoR6wD")
MAVECODD = "ry392rp8cj"
SIFT_VALUE = {"0": 1, "1": 255, "2": 1}  # коррозия, трещина, отслоение покрытия


def resize_max(img, interpolation):
    import cv2

    h, w = img.shape[:2]
    k = MAX_SIDE / max(h, w)
    return img if k >= 1 else cv2.resize(img, (round(w * k), round(h * k)), interpolation=interpolation)


def pack(out, archive, extra):
    import tarfile

    with tarfile.open(f"/data/{archive}", "w") as t:
        t.add(out, os.path.basename(out))
    vol.commit()
    return {**extra, "tar_mb": round(os.path.getsize(f"/data/{archive}") / 1e6)}


@app.function(image=image.apt_install("curl"), cpu=4, memory=8192, timeout=3600, volumes={"/data": vol}, retries=0)
def build_sift() -> dict:
    """Коррозия и отслоение покрытия = 1, трещины = 255; фото без коррозии и отслоения пропускаются."""
    import collections
    import subprocess
    import zipfile

    import cv2
    import numpy as np

    t0 = time.time()
    subprocess.run(f"curl -sL -c /tmp/j -b /tmp/j -A Mozilla/5.0 -o /dev/null '{SIFT_URL}' && "
                   f"curl -sL --retry 5 -c /tmp/j -b /tmp/j -A Mozilla/5.0 -o /tmp/sift.zip '{SIFT_URL}&download=1'", shell=True, check=True)
    z = zipfile.ZipFile("/tmp/sift.zip")
    out = "/tmp/out/ext_sift"
    os.makedirs(out, exist_ok=True)
    stats, names, shares = collections.Counter(), set(z.namelist()), []
    for name in sorted(names):
        if not name.endswith(".jpg") or "/images-all/" not in f"/{name}":
            continue
        label = name.replace("images-all", "labels-all")[:-4] + ".txt"
        polys = [v for v in (line.split() for line in (z.read(label).decode().splitlines() if label in names else [])) if len(v) >= 7]
        stats["images"] += 1
        if not any(SIFT_VALUE.get(v[0]) == 1 for v in polys):
            stats["skipped_crack_only"] += 1
            continue
        img = resize_max(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR), cv2.INTER_AREA)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for value in (255, 1):
            rings = [np.round(np.array(v[1:], np.float64).reshape(-1, 2) * [w, h]).astype(np.int32) for v in polys if SIFT_VALUE.get(v[0]) == value]
            if rings:
                cv2.fillPoly(mask, rings, value)
        stem = os.path.basename(name)[:-4]
        cv2.imwrite(f"{out}/{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{out}/{stem}.png", mask)
        stats.update(f"class_{v[0]}" for v in polys)
        shares.append(float((mask == 1).mean()))
    stats["kept"] = len(shares)
    return pack(out, "ext_sift.tar", {**stats, "defect_share": round(float(np.mean(shares)), 4), "seconds": round(time.time() - t0)})


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/data": vol}, retries=0)
def build_mavecodd() -> dict:
    import json as js
    import urllib.request

    import cv2
    import numpy as np

    t0 = time.time()
    api = f"https://data.mendeley.com/public-api/datasets/{MAVECODD}"

    def fetch(url):
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
                    return r.read()
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"{url}: {e}") from None
                time.sleep(5 * 2 ** attempt)

    folders = {f["id"]: f for f in js.loads(fetch(f"{api}/folders/1"))}
    files = {}
    for fid, f in folders.items():
        if f["name"] in ("raw", "labeled"):
            res = folders[f["parent_id"]]["name"]
            for x in js.loads(fetch(f"{api}/files?folder_id={fid}&version=1")):
                files[(res, f["name"], x["filename"])] = x["content_details"]["download_url"]
    out = "/tmp/out/ext_mavecodd"
    os.makedirs(out, exist_ok=True)
    shares = []
    for (res, kind, fname), url in sorted(files.items()):
        if kind != "labeled":
            continue
        raw = (res, "raw", fname.replace("_label", ""))
        if raw not in files:
            continue
        img = cv2.imdecode(np.frombuffer(fetch(files[raw]), np.uint8), cv2.IMREAD_COLOR)
        lab = cv2.imdecode(np.frombuffer(fetch(url), np.uint8), cv2.IMREAD_COLOR)
        if img.shape != lab.shape:
            continue
        mask = cv2.morphologyEx((lab.max(2) > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        img, mask = resize_max(img, cv2.INTER_AREA), resize_max(mask, cv2.INTER_NEAREST)
        stem = f"{res}_{os.path.splitext(fname)[0].replace('_label', '')}"
        cv2.imwrite(f"{out}/{stem}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{out}/{stem}.png", mask)
        shares.append(float(mask.mean()))
    return pack(out, "ext_mavecodd.tar", {"images": len(shares), "defect_share": round(float(np.mean(shares)), 4),
                                          "seconds": round(time.time() - t0)})


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/data": vol}, retries=0)
def build_dacl() -> dict:
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np
    from huggingface_hub import hf_hub_download

    t0 = time.time()

    def get(path):
        for attempt in range(6):
            try:
                return hf_hub_download(REPO, path, repo_type="dataset", local_dir="/tmp/hf")
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5 * 2 ** attempt)

    with open(get("samples.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    keep = []
    for s in samples:
        polys = (s.get("semseg_ground_truth_filled") or {}).get("polylines", [])
        labels = {p["label"] for p in polys}
        if "Rust" in labels and {"train", "validation"} & set(s["tags"]):
            keep.append((s, polys, labels))
    out = "/tmp/out/ext_dacl"
    os.makedirs(out, exist_ok=True)

    def one(item):
        s, polys, labels = item
        img = cv2.imread(get(s["filepath"]))
        h, w = img.shape[:2]
        k = MAX_SIDE / max(h, w)
        if k < 1:
            img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for label, value in (("Weathering", 255), ("Rust", 1)):
            rings = [np.round(np.array(r) * [w, h]).astype(np.int32) for p in polys if p["label"] == label for r in p["points"]]
            if rings:
                cv2.fillPoly(mask, rings, value)
        cv2.imwrite(f"{out}/{s['name']}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{out}/{s['name']}.png", mask)
        return s["name"], labels, float((mask == 1).mean())

    with ThreadPoolExecutor(8) as ex:
        done = list(ex.map(one, keep))
    subsets = {"rust": sorted(n for n, _, _ in done),
               "rust_metal": sorted(n for n, labels, _ in done if labels & METAL and not labels & CONCRETE)}
    for name, names in subsets.items():
        with open(f"{out}/{name}.txt", "w") as f:
            f.write("\n".join(names) + "\n")
    return pack(out, "ext_dacl.tar", {"images": {k: len(v) for k, v in subsets.items()},
                                      "rust_share": round(float(np.mean([d[2] for d in done])), 4), "seconds": round(time.time() - t0)})


@app.local_entrypoint()
def main(what: str = "dacl"):
    print({"dacl": build_dacl, "sift": build_sift, "mavecodd": build_mavecodd}[what].remote())
