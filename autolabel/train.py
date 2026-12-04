import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import DEFAULT_CFG, IMAGES, LABELS, MAX_SIDE, build_cache, build_model, device, make_folds, metrics, predict_prob, to_tensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CFG = {**DEFAULT_CFG, "crop": 512, "scale": [0.5, 1.5], "epochs": 30, "crops": 400, "batch": 8, "lr": 3e-4,
             "workers": 6, "amp": True, "seed": 0, "aug": []}
# Дополнительные искажения кадра (по умолчанию выключены): "photo" — сжатие JPEG, шум, смаз в движении;
# "color" — сдвиг оттенка и сильнее насыщенность. В cfg: {"aug": ["photo", "color"]}.


class Crops(Dataset):
    def __init__(self, cache, items, n, suffix, crop=512, scale=(0.5, 1.5), aug=()):
        self.cache, self.items, self.n, self.suffix, self.crop, self.scale, self.aug = cache, items, n, suffix, crop, scale, set(aug)
        self.pos = {}
        p = np.array([m.get("w", 1.0) for m in items], np.float64)
        self.p = p / p.sum()

    def __len__(self):
        return self.n

    def positives(self, i, msk, rng):
        if i not in self.pos:
            pos = np.flatnonzero(np.asarray(msk) == 1)
            self.pos[i] = rng.choice(pos, 20000, replace=False) if len(pos) > 20000 else pos
        return self.pos[i]

    def __getitem__(self, _):
        rng = np.random.default_rng()
        crop = self.crop
        m = self.items[rng.choice(len(self.items), p=self.p)]
        img = np.load(os.path.join(m.get("cache", self.cache), f"{m['i']}.npy"), mmap_mode="r")
        msk = np.load(os.path.join(m.get("cache", self.cache), f"{m['i']}_{self.suffix}.npy"), mmap_mode="r")
        h, w = msk.shape
        cs = int(crop * rng.uniform(*self.scale))
        cy, cx = rng.integers(h), rng.integers(w)
        if rng.random() < 0.5:
            pos = self.positives((m.get("cache"), m["i"]), msk, rng)
            if len(pos):
                cy, cx = divmod(int(pos[rng.integers(len(pos))]), w)
                cy += rng.integers(-cs // 3, cs // 3 + 1)
                cx += rng.integers(-cs // 3, cs // 3 + 1)
        y0 = int(np.clip(cy - cs // 2, 0, max(0, h - cs)))
        x0 = int(np.clip(cx - cs // 2, 0, max(0, w - cs)))
        a = np.ascontiguousarray(img[y0:y0 + cs, x0:x0 + cs])
        b = np.ascontiguousarray(msk[y0:y0 + cs, x0:x0 + cs])
        ph, pw = cs - a.shape[0], cs - a.shape[1]
        if ph or pw:
            a = cv2.copyMakeBorder(a, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            b = cv2.copyMakeBorder(b, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        a = cv2.resize(a, (crop, crop), interpolation=cv2.INTER_AREA if cs > crop else cv2.INTER_LINEAR)
        b = cv2.resize(b, (crop, crop), interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        if rng.random() < 0.25:
            k = int(rng.integers(1, 4))
            a, b = np.rot90(a, k), np.rot90(b, k)
        if "color" in self.aug and rng.random() < 0.5:  # сдвиг оттенка до ±12°: рыжая коррозия на краске разного цвета
            hsv = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2HSV)
            hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(rng.integers(-6, 7))) % 180).astype(np.uint8)
            a = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        a = a.astype(np.float32)
        a = (a - 127.5) * rng.uniform(0.8, 1.25) + 127.5 + rng.uniform(-25, 25)
        g = a.mean(2, keepdims=True)
        a = g + (a - g) * (rng.uniform(0.7, 1.3) if "color" in self.aug else rng.uniform(0.85, 1.15))
        a = np.clip(a, 0, 255)
        if rng.random() < 0.15:
            a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.5, 1.5))
        if "photo" in self.aug:
            if rng.random() < 0.15:  # смаз в движении: съёмка с рук и кадры видео
                n = int(rng.integers(5, 16))
                k = np.zeros((n, n), np.float32)
                k[n // 2] = 1
                k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), float(rng.uniform(0, 180)), 1.0), (n, n))
                a = cv2.filter2D(a, -1, k / max(k.sum(), 1e-6))
            if rng.random() < 0.3:  # шум матрицы
                a = np.clip(a + rng.normal(0, rng.uniform(2, 8), a.shape), 0, 255)
            if rng.random() < 0.3:  # пережатые фото из отчётов и мессенджеров
                ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(a.astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 91))])
                a = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED).astype(np.float32)
        return to_tensor(np.ascontiguousarray(a)), torch.from_numpy(np.ascontiguousarray(b)).float()[None]


def loss_fn(logits, y):
    valid = (y != 255).float()
    y = (y == 1).float()
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    return bce + dice


def fit(cache, items, suffix, cfg, init=None):
    """Обучить модель на items; cfg — словарь поверх TRAIN_CFG; init — state_dict для дообучения."""
    cfg = {**TRAIN_CFG, **cfg}
    torch.manual_seed(cfg["seed"])
    dev = device()
    model = build_model(cfg)
    if init is not None:
        model.load_state_dict(init)
    model = model.to(dev)
    amp = dev.type in ("mps", "cuda") and cfg["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dev.type == "cuda")
    dl = DataLoader(Crops(cache, items, cfg["crops"], suffix, cfg["crop"], cfg["scale"], cfg["aug"]), batch_size=cfg["batch"],
                    num_workers=cfg["workers"], drop_last=True, persistent_workers=cfg["workers"] > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * len(dl), pct_start=0.1)
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{cfg['epochs']} loss {tot / len(dl):.4f} {time.time() - t0:.0f}s", flush=True)
    return model.eval(), dev


def checkpoint(model, cfg, **extra):
    cfg = {**TRAIN_CFG, **cfg}
    return {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "thr": 0.5,
            "cfg": {k: cfg[k] for k in DEFAULT_CFG}, "train_cfg": cfg, **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=IMAGES)
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--run", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--fold", default="all", help="номер фолда для проверки или all = обучить на всех данных")
    ap.add_argument("--cfg", default="{}", help="JSON с параметрами поверх TRAIN_CFG (arch, encoder, epochs, crop, ...)")
    ap.add_argument("--raw-labels", action="store_true", help="учить на разметке как есть, без чистки фона (clean_labels.py)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = {**TRAIN_CFG, **json.loads(args.cfg)}
    if cfg["max_side"] != MAX_SIDE:
        raise SystemExit("локально поддерживается только max_side=%d; другие размеры — через modal_app.py" % MAX_SIDE)
    cache = os.path.join(args.run, "cache")
    meta = build_cache(args.images, args.labels, cache)
    tag, suffix = ("asis", "m") if args.raw_labels else ("clean", "mc")
    if not os.path.exists(os.path.join(cache, f"0_{suffix}.npy")):
        raise SystemExit("нет очищенных масок: сначала запустите clean_labels.py (или добавьте --raw-labels)")
    fold_of = make_folds(meta, args.folds)
    val = [] if args.fold == "all" else [m for m in meta if fold_of[m["site"]] == int(args.fold)]
    val_ids = {m["i"] for m in val}
    train = [m for m in meta if m["i"] not in val_ids]
    print(f"fold={args.fold} train={len(train)} val={len(val)} val_sites={sorted({m['site'] for m in val})}", flush=True)

    model, dev = fit(cache, train, suffix, cfg)
    if val:
        oof = os.path.join(args.run, f"oof_{tag}")
        os.makedirs(oof, exist_ok=True)
        tp = fp = fn = 0
        for m in val:
            p = predict_prob(model, np.load(os.path.join(cache, f"{m['i']}.npy")), dev)
            cv2.imwrite(os.path.join(oof, f"{m['i']}.png"), np.round(p * 255).astype(np.uint8))
            raw = np.load(os.path.join(cache, f"{m['i']}_{suffix}.npy"))
            y, q = raw == 1, (p >= 0.5) & (raw != 255)
            tp += int((y & q).sum()); fp += int((~y & q).sum()); fn += int((y & ~q).sum())
        print("val@0.5", json.dumps({k: round(v, 3) for k, v in metrics(tp, fp, fn).items()}), flush=True)
    out = args.out or os.path.join(ROOT, "models", f"defect_unet_{tag}_{'all' if args.fold == 'all' else 'fold' + args.fold}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(checkpoint(model, cfg, fold=args.fold, labels=tag), out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
