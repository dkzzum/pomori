"""Обучение детектора болтов (RF-DETR, Apache-2.0) в Modal.

    modal run modal_bolts.py --name m896 --cfg '{"size":"medium","resolution":896,"epochs":40}' [--gpu L40S] [--test]

Данные: том pomorkom-defects, файл bolts.tar (папка bolts/data после prep.py). Результаты: bolts/runs/<name>/.
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
PRICE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "L40S": 0.000542, "A100": 0.000583, "cpu": 0.0000131, "mem": 0.00000222}
CPU, MEM_GIB = 4, 16

app = modal.App("pomorkom-bolts")
vol = modal.Volume.from_name("pomorkom-defects", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("rfdetr[train]==1.9.4", "pycocotools==2.0.11")
    .add_local_file(os.path.join(HERE, "evalutil.py"), "/root/evalutil.py")
    .add_local_file(os.path.join(HERE, "dfine_train.py"), "/root/dfine_train.py")
)


@app.function(image=image, gpu="L4", cpu=CPU, memory=MEM_GIB * 1024, timeout=3 * 3600, volumes={"/data": vol}, retries=0)
def train_remote(job: dict) -> dict:
    t0 = time.time()
    import glob
    import shutil
    import tarfile

    import rfdetr
    import torch

    from evalutil import best_f1, coco_metrics, predict_split

    data = "/tmp/bolts/data"
    if not os.path.exists(data):
        with tarfile.open("/data/bolts.tar") as t:
            t.extractall("/tmp/bolts")
    cfg = dict(job["cfg"])
    size, res = cfg.pop("size", "medium"), cfg.pop("resolution", None)
    pseudo = cfg.pop("pseudo", False)
    parts = [f"{data}/train"] + ([f"{data}/valid"] if job.get("trainval") else [])
    if pseudo:  # фото без ручной разметки, размеченные моделью (pseudo.py), только площадки вне valid/test
        if not os.path.exists("/tmp/bolts/data_pl"):
            with tarfile.open("/data/bolts_pl.tar") as t:
                t.extractall("/tmp/bolts")
        parts.append("/tmp/bolts/data_pl/train")
    if len(parts) > 1:  # итоговая модель учится на train+valid; valid тогда нужен только для выбора эпохи
        train_dir = "/tmp/bolts/merged_" + "_".join(os.path.basename(os.path.dirname(p)) + os.path.basename(p) for p in parts)
        if not os.path.exists(train_dir):
            os.makedirs(f"{train_dir}/train")
            coco = None
            for part in parts:
                d = json.load(open(f"{part}/_annotations.coco.json"))
                if coco is None:
                    coco = {"images": [], "annotations": [], "categories": d["categories"]}
                coco["images"] += d["images"]
                coco["annotations"] += [{**x, "id": len(coco["annotations"]) + k + 1} for k, x in enumerate(d["annotations"])]
                for f in glob.glob(f"{part}/*.jpg"):
                    os.symlink(f, f"{train_dir}/train/{os.path.basename(f)}")
            json.dump(coco, open(f"{train_dir}/train/_annotations.coco.json", "w"))
            for sp in ("valid", "test"):
                os.symlink(f"{data}/{sp}", f"{train_dir}/{sp}")
    else:
        train_dir = data
    crop = cfg.pop("native_crop", None)
    if crop:
        # Ветка «вырезать и увеличить» по умолчанию сначала сжимает кадр до 400–600 px, и мелкие болты размываются.
        # Здесь фрагмент вырезается прямо из исходного кадра (сторона от crop[0] до crop[1] px).
        import rfdetr.datasets.coco as rc
        from rfdetr.datasets._torchvision import RandomSizedCrop

        def resize_transforms(scales, *, square, max_size=None, scale_jitter=True):
            a = rc.RandomChoice([rc.Resize((s, s)) for s in scales])
            b = rc.RandomChoice([RandomSizedCrop(tuple(crop), (s, s)) for s in scales])
            return rc.RandomSelect(a, b)

        rc._build_train_resize_transforms = resize_transforms
    cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "large": rfdetr.RFDETRLarge}[size]
    kw = {"resolution": res} if res else {}
    model = cls(**kw)
    out = f"/tmp/out/{job['name']}"
    print(f"{job['name']}: {size} res={res} gpu={torch.cuda.get_device_name(0)} cfg={cfg}", flush=True)
    model.train(dataset_dir=train_dir, output_dir=out, num_workers=CPU, tensorboard=False, **cfg)
    t_fit = time.time() - t0
    best = next(p for p in (f"{out}/checkpoint_best_total.pth", f"{out}/checkpoint_best_ema.pth", f"{out}/checkpoint_best_regular.pth") if os.path.exists(p))
    model = cls(pretrain_weights=best, **kw)
    res_out = {"name": job["name"], "fit_s": round(t_fit), "gpu": torch.cuda.get_device_name(0), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    preds = {}
    for split in ["valid"] + (["test"] if job.get("test") else []):
        preds[split] = predict_split(model, data, split)
        gt = f"{data}/{split}/_annotations.coco.json"
        res_out[split] = {**coco_metrics(gt, preds[split]), "bolt_f1": best_f1(gt, preds[split])}
    os.makedirs("/data/bolts_models", exist_ok=True)
    shutil.copy(best, f"/data/bolts_models/{job['name']}.pth")
    for f in glob.glob(f"{out}/*.json") + glob.glob(f"{out}/*.csv") + glob.glob(f"{out}/**/metrics.csv", recursive=True):
        shutil.copy(f, f"/data/bolts_models/{job['name']}_{os.path.basename(f)}")
    vol.commit()
    res_out.update(seconds=round(time.time() - t0), preds=preds, files=sorted(os.listdir(out)))
    return res_out


@app.function(image=image, gpu="L4", cpu=CPU, memory=MEM_GIB * 1024, timeout=3 * 3600, volumes={"/data": vol}, retries=0)
def train_hf(job: dict) -> dict:
    """D-FINE / RT-DETRv2 через transformers (dfine_train.py)."""
    t0 = time.time()
    import shutil
    import tarfile

    import torch

    import dfine_train

    if not os.path.exists("/tmp/bolts/data"):
        with tarfile.open("/data/bolts.tar") as t:
            t.extractall("/tmp/bolts")
    out = f"/tmp/out/{job['name']}"
    print(f"{job['name']}: gpu={torch.cuda.get_device_name(0)} cfg={job['cfg']}", flush=True)
    res, preds = dfine_train.run({"workers": CPU, **job["cfg"]}, "/tmp/bolts/data", out, splits=["valid"] + (["test"] if job.get("test") else []))
    os.makedirs("/data/bolts_models", exist_ok=True)
    shutil.copy(f"{out}/best.pt", f"/data/bolts_models/{job['name']}.pt")
    vol.commit()
    res.update(name=job["name"], fit_s=round(time.time() - t0), seconds=round(time.time() - t0), gpu=torch.cuda.get_device_name(0),
               mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), preds=preds, files=[])
    return res


@app.local_entrypoint()
def main(name: str, cfg: str = "{}", gpu: str = "L4", test: bool = False, trainval: bool = False, hf: bool = False):
    base = train_hf if hf else train_remote
    fn = base.with_options(gpu=gpu) if gpu != "L4" else base
    res = fn.remote({"name": name, "cfg": json.loads(cfg), "test": test, "trainval": trainval})
    out = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    for split, p in res.pop("preds").items():
        with open(os.path.join(out, f"preds_{split}.json"), "w") as f:
            json.dump(p, f)
    usd = (res["seconds"] + 60) * (PRICE[gpu] + CPU * PRICE["cpu"] + MEM_GIB * PRICE["mem"])
    res.update(cfg=json.loads(cfg), gpu_type=gpu, usd_est=round(usd, 3), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(HERE, "runs", "ledger.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({k: res[k] for k in ("name", "seconds", "gpu_type", "usd_est", "at")}) + "\n")
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "files"}, ensure_ascii=False))
