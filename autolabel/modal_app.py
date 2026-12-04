"""Обучение в Modal: `modal run modal_app.py --name <эксперимент> --cfg '{...}' --folds 0,1,2,3`.

Данные (фото, разметка, карты фона) берутся из тома `pomorkom-defects` (файл data.tar, см. AGENTS.md).
Предсказания на отложенных площадках сохраняются в runs/exp/<эксперимент>/oof, расходы — в runs/exp/ledger.jsonl.
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GPU, CPU, MEM_GIB = "L4", 4, 12
PRICE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "cpu": 0.0000131, "mem": 0.00000222}  # $/с, modal.com/pricing
OVERHEAD_S = 45  # запас на запуск контейнера, который функция не видит

app = modal.App("pomorkom-defects")
vol = modal.Volume.from_name("pomorkom-defects", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", "segmentation-models-pytorch==0.6.0", "timm==1.0.31",
                 "opencv-python-headless==5.0.0.93", "numpy==2.5.4", "pillow==13.0.0")
    .add_local_file(os.path.join(HERE, "common.py"), "/root/common.py")
    .add_local_file(os.path.join(HERE, "train.py"), "/root/train.py")
)


def cost(seconds, gpu=GPU):
    return (seconds + OVERHEAD_S) * (PRICE[gpu] + CPU * PRICE["cpu"] + MEM_GIB * PRICE["mem"])


def prepare(max_side, scene="scene"):
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    from common import clean_mask, list_images, load_rgb, rasterize, read_polys, resize_max

    root = "/tmp/work"
    if not os.path.exists(f"{root}/meta.json"):
        with tarfile.open("/data/data.tar") as t:
            t.extractall(root)
    with open(f"{root}/meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    assert [m["file"] for m in meta] == list_images(f"{root}/photos"), "порядок файлов не совпал с локальным"
    if scene != "scene" and not os.path.exists(f"{root}/{scene}"):
        with tarfile.open("/data/extra.tar") as t:
            t.extractall(root)
    cache = f"{root}/cache_{max_side}_{scene}"
    if not os.path.exists(f"{cache}/done"):
        os.makedirs(cache, exist_ok=True)

        def one(m):
            img = resize_max(load_rgb(f"{root}/photos/{m['file']}"), max_side)
            h, w = img.shape[:2]
            y = rasterize(read_polys(f"{root}/labels_pre/{m['stem']}.txt"), h, w)
            prob = cv2.imread(f"{root}/{scene}/{m['i']}.png", cv2.IMREAD_GRAYSCALE)
            if prob.shape != (h, w):
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            np.save(f"{cache}/{m['i']}.npy", img)
            np.save(f"{cache}/{m['i']}_mc.npy", clean_mask(y > 0, prob))
            return h, w

        with ThreadPoolExecutor(CPU) as ex:
            sizes = list(ex.map(one, meta))
        if max_side == 1536:
            assert all(s == (m["h"], m["w"]) for s, m in zip(sizes, meta)), "размеры кадров не совпали с локальными"
        open(f"{cache}/done", "w").close()
    return cache, meta


# ext_set -> (архив в томе, папка в архиве, файл со списком имён, «prefix:…» или None = все фото папки); dacl_*, sift, mavecodd собирает
# modal_ext.py. Несколько наборов — через «+» (например "sift+mavecodd"): доля share делится между всеми их фото поровну.
EXT_SETS = {"ext": ("extra.tar", "ext", None), "dacl_rust": ("ext_dacl.tar", "ext_dacl", "rust.txt"),
            "dacl_rust_metal": ("ext_dacl.tar", "ext_dacl", "rust_metal.txt"), "sift": ("ext_sift.tar", "ext_sift", None),
            "sift_spalling": ("ext_sift.tar", "ext_sift", "prefix:spalling_"), "mavecodd": ("ext_mavecodd.tar", "ext_mavecodd", None)}


def prepare_ext(share, n_own, ext_set="ext"):
    """Открытые наборы по коррозии: доля share обучающих фрагментов берётся из них."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    root = "/tmp/work"
    picked = []
    for key in ext_set.split("+"):
        archive, folder, listing = EXT_SETS[key]
        if not os.path.exists(f"{root}/{folder}"):
            with tarfile.open(f"/data/{archive}") as t:
                t.extractall(root)
        if listing and not listing.startswith("prefix:"):
            with open(f"{root}/{folder}/{listing}", encoding="utf-8") as f:
                names = f.read().split()
        else:
            prefix = listing[len("prefix:"):] if listing else ""
            names = sorted(f[:-4] for f in os.listdir(f"{root}/{folder}") if f.endswith(".jpg") and f.startswith(prefix))
        picked += [(folder, n) for n in names]

    def one(item):
        folder, n = item
        cache = f"{root}/cache_{folder}"
        if not os.path.exists(f"{cache}/{n}_mc.npy"):
            np.save(f"{cache}/{n}.npy", cv2.imread(f"{root}/{folder}/{n}.jpg")[..., ::-1])
            np.save(f"{cache}/{n}_mc.npy", cv2.imread(f"{root}/{folder}/{n}.png", cv2.IMREAD_GRAYSCALE))

    for folder in {f for f, _ in picked}:
        os.makedirs(f"{root}/cache_{folder}", exist_ok=True)
    with ThreadPoolExecutor(CPU) as ex:
        list(ex.map(one, picked))
    w = share / (1 - share) * n_own / len(picked)
    return [{"i": n, "cache": f"{root}/cache_{folder}", "w": w} for folder, n in picked]


@app.function(image=image, gpu=[GPU, "A10", "T4"], cpu=CPU, memory=MEM_GIB * 1024, timeout=2700, volumes={"/data": vol}, retries=0)
def train_remote(job: dict) -> dict:
    t0 = time.time()
    import cv2
    import numpy as np
    import torch

    from common import make_folds, predict_prob
    from train import TRAIN_CFG, checkpoint, fit

    cfg = {**TRAIN_CFG, "workers": CPU, **job["cfg"]}
    cache, meta = prepare(cfg["max_side"], cfg.get("scene", "scene"))
    t_prep = time.time() - t0
    fold_of = make_folds(meta, 4)
    val = [] if job["fold"] == "all" else [m for m in meta if fold_of[m["site"]] == job["fold"]]
    val_ids = {m["i"] for m in val}
    items = [m for m in meta if m["i"] not in val_ids]
    n_own = len(items)
    if cfg.get("ext_share"):
        items = items + prepare_ext(cfg["ext_share"], n_own, cfg.get("ext_set", "ext"))
    gpu_name = torch.cuda.get_device_name(0)
    gpu = next((k for k in ("L4", "A10", "T4") if k in gpu_name), GPU)
    print(f"{job['name']} fold={job['fold']} train={n_own}+{len(items) - n_own} val={len(val)} prep={t_prep:.0f}s gpu={gpu_name}", flush=True)
    model, dev = fit(cache, items, "mc", cfg)
    t_fit = time.time() - t0 - t_prep
    oof = {}
    for m in val:
        p = predict_prob(model, np.load(f"{cache}/{m['i']}.npy"), dev)
        if p.shape != (m["h"], m["w"]):
            p = cv2.resize(p, (m["w"], m["h"]), interpolation=cv2.INTER_AREA)
        oof[m["i"]] = cv2.imencode(".png", np.round(p * 255).astype(np.uint8))[1].tobytes()
    if job["fold"] == "all" or job.get("save"):
        os.makedirs("/data/models", exist_ok=True)
        torch.save(checkpoint(model, cfg, fold=job["fold"], labels="clean", name=job["name"]), f"/data/models/{job['name']}_{job['fold']}.pt")
        vol.commit()
    return {"fold": job["fold"], "oof": oof, "seconds": time.time() - t0, "prep": t_prep, "fit": t_fit, "gpu": gpu}


@app.local_entrypoint()
def main(name: str, cfg: str = "{}", folds: str = "0,1,2,3", timeout: int = 2700):
    jobs = [{"name": name, "cfg": json.loads(cfg), "fold": "all" if f == "all" else int(f)} for f in folds.split(",")]
    out = os.path.join(ROOT, "runs", "exp", name)
    os.makedirs(os.path.join(out, "oof"), exist_ok=True)
    with open(os.path.join(out, "cfg.json"), "w", encoding="utf-8") as f:
        json.dump(json.loads(cfg), f)
    fn = train_remote if timeout == 2700 else train_remote.with_options(timeout=timeout)
    for res in fn.map(jobs, order_outputs=False):
        for i, png in res["oof"].items():
            with open(os.path.join(out, "oof", f"{i}.png"), "wb") as f:
                f.write(png)
        row = {"name": name, "fold": res["fold"], "seconds": round(res["seconds"]), "prep": round(res["prep"]),
               "fit": round(res["fit"]), "gpu": res["gpu"], "usd": round(cost(res["seconds"], res["gpu"]), 4), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(ROOT, "runs", "exp", "ledger.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("done", row, flush=True)
