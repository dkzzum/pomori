"""Классификация дефектов болтовых соединений в Modal (по умолчанию GPU T4 — самый дешёвый; --gpu L4 быстрее).

    modal run modal_cls.py::crop      # вырезать болты с постановочных фото детектором
    modal run modal_cls.py::ext       # внешние вырезки ослабленных болтов (SDNET 2025) в том; в обучение — cfg {"ext": true}
    modal run modal_cls.py::probe     # сравнить сети-основы без дообучения (линейная проба, 5 фолдов по площадкам)
    modal run modal_cls.py::cv --name convnext --model convnext_tiny.in12k_ft_in1k
    modal run modal_cls.py::final --name convnext --model convnext_tiny.in12k_ft_in1k

Данные: том pomorkom-defects, файл cls.tar (папка cls/data после prep.py). Результаты: cls/runs/.
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
PRICE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "cpu": 0.0000131, "mem": 0.00000222}
CPU, MEM_GIB = 2, 8

app = modal.App("pomorkom-cls")
vol = modal.Volume.from_name("pomorkom-defects", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("rfdetr[train]==1.9.4", "pycocotools==2.0.11")
    .pip_install("timm==1.0.31", "scikit-learn==1.9.1")
    .add_local_file(os.path.join(HERE, "train_cls.py"), "/root/train_cls.py")
)
common = dict(image=image, gpu="T4", cpu=CPU, memory=MEM_GIB * 1024, volumes={"/data": vol}, retries=0)


def data_root():
    import tarfile

    root = "/tmp/cls/data"
    if not os.path.exists(root):
        with tarfile.open("/data/cls.tar") as t:
            t.extractall("/tmp/cls")
    for src, dst in (("/data/cls_staged", "staged_crops"), ("/data/cls_ext", "ext_crops")):
        if os.path.exists(src) and not os.path.exists(f"{root}/{dst}"):
            os.symlink(src, f"{root}/{dst}")
    return root


@app.function(timeout=1800, **common)
def crop_staged() -> dict:
    """Постановочные фото — полные кадры. Детектор болтов вырезает из каждого самую уверенную находку."""
    t0 = time.time()
    import io

    import rfdetr
    from PIL import Image

    root = data_root()
    model = rfdetr.RFDETRMedium(pretrain_weights="/data/bolts_models/final_m1600.pth", resolution=1600)
    os.makedirs("/data/cls_staged", exist_ok=True)
    out, skipped = {}, []
    for f in sorted(x for x in os.listdir(f"{root}/staged_src") if not x.startswith(".")):
        img = Image.open(f"{root}/staged_src/{f}").convert("RGB")
        d = model.predict(img, threshold=0.2)
        boxes = [(s, b) for s, b, c in zip(d.confidence.tolist(), d.xyxy.tolist(), d.class_id.tolist()) if c == 0]
        if not boxes:
            skipped.append(f)
            continue
        s, (x0, y0, x1, y1) = max(boxes)
        crop = img.crop((max(0, int(x0)), max(0, int(y0)), min(img.width, int(x1) + 1), min(img.height, int(y1) + 1)))
        name = os.path.splitext(f)[0] + ".png"
        crop.save(f"/data/cls_staged/{name}")
        buf = io.BytesIO()
        crop.save(buf, "PNG")
        out[name] = {"png": buf.getvalue(), "score": round(s, 3), "n_boxes": len(boxes), "size": crop.size}
    vol.commit()
    return {"crops": out, "skipped": skipped, "seconds": round(time.time() - t0)}


SDNET_URL = "https://data.mendeley.com/public-files/datasets/cxnj6cp4rb/files/8227ae89-9e21-4880-ae64-f150c10180df/file_downloaded"


@app.function(image=modal.Image.debian_slim(python_version="3.12").apt_install("curl").pip_install("pillow==13.0.0"), cpu=CPU,
              memory=MEM_GIB * 1024, volumes={"/data": vol}, timeout=1800, retries=0)
def build_ext() -> dict:
    """Внешние вырезки ослабленных болтов из SDNET 2025 (CC BY 4.0) -> /data/cls_ext: png и index.csv (part=ext).

    Рамки Loosen.csv заданы на кадрах 640×640; рамка расширяется на 25% с каждой стороны, почти совпадающие
    рамки (IoU > 0,8) считаются одной. Известен только признак loose_bolt = 1; остальные = -1 (не учитываются).
    """
    t0 = time.time()
    import csv
    import io
    import subprocess
    import zipfile

    from PIL import Image

    subprocess.run(f"curl -sL --retry 5 -o /tmp/sdnet.zip '{SDNET_URL}'", shell=True, check=True)
    z = zipfile.ZipFile("/tmp/sdnet.zip")
    names = z.namelist()
    base = "Dataset/Defected/Annotated Loosen bolt & nuts/"
    images = {os.path.basename(n): n for n in names if n.startswith(base + "Resized images 640-640/") and n.lower().endswith(".jpg")}
    boxes = {}
    for r in csv.DictReader(io.TextIOWrapper(z.open(base + "Annotated File/Loosen.csv"), encoding="utf-8")):
        boxes.setdefault(r["image_name"], []).append([float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")])

    def iou(a, b):
        ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy + 1e-9)

    out = "/data/cls_ext"
    os.makedirs(out, exist_ok=True)
    rows, skipped = [], 0
    for img_name, bs in sorted(boxes.items()):
        if img_name not in images:
            skipped += len(bs)
            continue
        img = Image.open(io.BytesIO(z.read(images[img_name]))).convert("RGB")
        kept = []
        for b in bs:
            if b[2] >= 8 and b[3] >= 8 and all(iou(b, k) <= 0.8 for k in kept):
                kept.append(b)
        for j, (x, y, w, h) in enumerate(kept):
            crop = img.crop((max(0, int(x - 0.25 * w)), max(0, int(y - 0.25 * h)), min(img.width, int(x + 1.25 * w) + 1), min(img.height, int(y + 1.25 * h) + 1)))
            name = f"sdnet_{os.path.splitext(img_name)[0]}_{j}.png"
            crop.save(f"{out}/{name}")
            rows.append({"file": name, "source": f"SDNET2025/{img_name}", "site": "SDNET2025", "part": "ext", "fold": -1,
                         "width": crop.width, "height": crop.height, "normal": 0, "conflict": 0, "bolt_corrosion": -1, "nut_corrosion": -1,
                         "missing_lock_nut": -1, "loose_bolt": 1, "insufficient_threads": -1})
    with open(f"{out}/index.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        wr.writeheader()
        wr.writerows(rows)
    vol.commit()
    return {"crops": len(rows), "images": len({r["source"] for r in rows}), "skipped_boxes": skipped, "seconds": round(time.time() - t0)}


@app.function(timeout=3600, **common)
def probe_remote(backbones: list) -> dict:
    """Признаки готовой сети (без дообучения) + логистическая регрессия по каждому дефекту, 5 фолдов по площадкам."""
    t0 = time.time()
    import numpy as np
    import timm
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader

    from train_cls import HEADS, Crops, read_index

    rows = [r for r in read_index(data_root()) if r["part"] in ("dev", "staged")]
    dev = torch.device("cuda")
    y = np.array([r["y"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    is_dev = np.array([r["part"] == "dev" for r in rows])
    res = {"ids": [r["file"] for r in rows], "heads": HEADS, "models": {}}
    for name in backbones:
        t1 = time.time()
        try:
            kw = {"img_size": 224} if "dinov2" in name or "siglip" in name or "eva02" in name else {}
            model = timm.create_model(name, pretrained=True, num_classes=0, **kw).to(dev).eval()
            cfg = timm.data.resolve_data_config({}, model=model)
            cfg["input_size"] = (3, kw.get("img_size", cfg["input_size"][-1]), kw.get("img_size", cfg["input_size"][-1]))
            feats = []
            with torch.no_grad():
                for x, _, _ in DataLoader(Crops(rows, cfg["input_size"][-1], cfg["mean"], cfg["std"]), batch_size=64, num_workers=CPU):
                    x = x.to(dev)
                    with torch.autocast("cuda"):
                        f = (model(x).float() + model(x.flip(-1)).float()) / 2
                    feats.append(f.cpu().numpy())
            X = np.concatenate(feats)
            oof = np.zeros((len(rows), len(HEADS)), np.float32)
            for k in range(5):
                tr, va = ~(is_dev & (fold == k)), is_dev & (fold == k)
                for j in range(len(HEADS)):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000))
                    oof[va, j] = clf.fit(X[tr], y[tr, j]).predict_proba(X[va])[:, 1]
            res["models"][name] = {"oof": oof, "dim": int(X.shape[1]), "input": int(cfg["input_size"][-1]), "seconds": round(time.time() - t1),
                                   "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
            print(name, "ok", res["models"][name]["seconds"], "s", flush=True)
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            res["models"][name] = {"error": f"{type(e).__name__}: {e}"}
            print(name, "ERROR", e, flush=True)
    res.update(y=y, fold=fold, is_dev=is_dev, seconds=round(time.time() - t0))
    return res


@app.function(timeout=2 * 3600, **common)
def train_remote(job: dict) -> dict:
    """job: name, model, cfg, mode='cv' (5 фолдов по площадкам, предсказания на отложенных) или 'final' (все dev + test)."""
    t0 = time.time()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # без этого большая сеть падала по памяти на третьем фолде
    import gc

    import numpy as np
    import torch

    from train_cls import HEADS, fit, predict, read_index

    rows = read_index(data_root())
    dev = torch.device("cuda")
    train_pool = [r for r in rows if r["part"] in ("dev", "staged")]
    out = {"name": job["name"], "model": job["model"], "heads": HEADS, "cfg": job.get("cfg", {})}
    if job["mode"] == "cv":
        dev_rows = [r for r in rows if r["part"] == "dev"]
        oof = np.zeros((len(dev_rows), len(HEADS)), np.float32)
        for k in job.get("folds", range(5)):
            tr = [r for r in train_pool if not (r["part"] == "dev" and r["fold"] == k)]
            va = [i for i, r in enumerate(dev_rows) if r["fold"] == k]
            print(f"{job['name']} fold {k}: train {len(tr)} val {len(va)}", flush=True)
            model, size, mean, std = fit(job["model"], tr, job.get("cfg", {}), dev)
            oof[va] = predict(model, [dev_rows[i] for i in va], size, mean, std, dev)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        out.update(ids=[r["file"] for r in dev_rows], oof=oof)
    else:
        test_rows = [r for r in rows if r["part"] == "test"]
        model, size, mean, std = fit(job["model"], train_pool, job.get("cfg", {}), dev)
        out.update(test_ids=[r["file"] for r in test_rows], test=predict(model, test_rows, size, mean, std, dev))
        os.makedirs("/data/cls_models", exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "model": job["model"], "size": size, "mean": list(mean),
                    "std": list(std), "heads": HEADS, "cfg": job.get("cfg", {})}, f"/data/cls_models/{job['name']}.pt")
        vol.commit()
    out["seconds"] = round(time.time() - t0)
    return out


def ledger(name, seconds, gpu="T4"):
    usd = (seconds + 60) * (PRICE[gpu] + CPU * PRICE["cpu"] + MEM_GIB * PRICE["mem"])
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    with open(os.path.join(HERE, "runs", "ledger.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": name, "seconds": seconds, "gpu": gpu, "usd_est": round(usd, 3), "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    print(f"{name}: {seconds} с, около {usd:.2f} $")


@app.local_entrypoint()
def ext():
    res = build_ext.remote()
    print(res)
    ledger("build_ext", res["seconds"])


@app.local_entrypoint()
def crop():
    res = crop_staged.remote()
    out = os.path.join(HERE, "data", "staged_crops")
    os.makedirs(out, exist_ok=True)
    meta = {}
    for name, c in res["crops"].items():
        with open(os.path.join(out, name), "wb") as f:
            f.write(c["png"])
        meta[name] = {k: c[k] for k in ("score", "n_boxes", "size")}
    with open(os.path.join(HERE, "data", "staged_crops.json"), "w") as f:
        json.dump({"crops": meta, "skipped": res["skipped"]}, f, indent=1)
    print("вырезано", len(meta), "пропущено (детектор не нашёл болт)", len(res["skipped"]))
    ledger("crop_staged", res["seconds"])


@app.local_entrypoint()
def probe(backbones: str = ""):
    import numpy as np

    names = backbones.split(",") if backbones else [
        "vit_small_patch14_dinov2.lvd142m", "vit_base_patch14_dinov2.lvd142m", "vit_small_patch14_reg4_dinov2.lvd142m",
        "convnext_tiny.in12k_ft_in1k", "convnext_small.in12k_ft_in1k", "tf_efficientnetv2_s.in21k_ft_in1k",
        "vit_base_patch16_clip_224.openai", "vit_base_patch16_siglip_224.webli", "eva02_small_patch14_336.mim_in22k_ft_in1k",
        "resnet50.a1_in1k", "vit_base_patch16_224.augreg2_in21k_ft_in1k"]
    res = probe_remote.remote(names)
    out = os.path.join(HERE, "runs", "probe")
    os.makedirs(out, exist_ok=True)
    npz, js = os.path.join(out, "probe.npz"), os.path.join(out, "probe.json")
    old_oof = {k: v for k, v in np.load(npz, allow_pickle=True).items()} if os.path.exists(npz) else {}
    old_info = json.load(open(js)) if os.path.exists(js) else {}
    old_oof.update(ids=np.array(res["ids"]), y=res["y"], fold=res["fold"], is_dev=res["is_dev"], **{n: m["oof"] for n, m in res["models"].items() if "oof" in m})
    old_info.update({n: {k: v for k, v in m.items() if k != "oof"} for n, m in res["models"].items()})
    np.savez(npz, **old_oof)
    with open(js, "w") as f:
        json.dump(old_info, f, indent=1)
    ledger("probe", res["seconds"])


@app.local_entrypoint()
def cv(name: str, model: str, cfg: str = "{}", timeout: int = 7200, gpu: str = "T4"):
    import numpy as np

    res = train_remote.with_options(timeout=timeout, gpu=gpu).remote(
        {"name": name, "model": model, "cfg": json.loads(cfg), "mode": "cv"}
    )
    out = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "oof.npz"), ids=np.array(res["ids"]), oof=res["oof"])
    with open(os.path.join(out, "cfg.json"), "w") as f:
        json.dump({"model": model, "cfg": json.loads(cfg), "seconds": res["seconds"]}, f)
    ledger(f"cv:{name}", res["seconds"], gpu)


@app.local_entrypoint()
def final(name: str, model: str, cfg: str = "{}", timeout: int = 7200, gpu: str = "T4"):
    import numpy as np

    res = train_remote.with_options(timeout=timeout, gpu=gpu).remote(
        {"name": name, "model": model, "cfg": json.loads(cfg), "mode": "final"}
    )
    out = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "test.npz"), ids=np.array(res["test_ids"]), test=res["test"])
    ledger(f"final:{name}", res["seconds"], gpu)
