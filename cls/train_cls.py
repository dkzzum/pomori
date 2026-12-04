"""Бинарные классификаторы дефектов болтового соединения: данные, модель, обучение. Выполняется в Modal."""
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DEFECTS = ["bolt_corrosion", "nut_corrosion", "missing_lock_nut", "loose_bolt", "insufficient_threads"]
HEADS = DEFECTS + ["any_defect"]


FOLDERS = {"staged": "staged_crops", "ext": "ext_crops"}


def read_index(root):
    """Вырезки из index.csv и, если есть, внешние из ext_crops/index.csv (part=ext). Метка -1 — признак неизвестен."""
    rows = []
    for path in (os.path.join(root, "index.csv"), os.path.join(root, "ext_crops", "index.csv")):
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                rows += list(csv.DictReader(f, delimiter=";"))
    for r in rows:
        r["y"] = [int(r[d]) for d in DEFECTS]
        r["y"].append(1 if 1 in r["y"] else -1 if -1 in r["y"] else 0)
        r["fold"] = int(r["fold"])
        r["img"] = os.path.join(root, FOLDERS.get(r["part"], "img"), r["file"])
    return [r for r in rows if os.path.exists(r["img"])]


def square(img, size, fill=(124, 116, 104)):
    """Вписать вырезку в квадрат size×size с сохранением пропорций (поля — серые)."""
    k = size / max(img.size)
    img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.BICUBIC)
    out = Image.new("RGB", (size, size), fill)
    out.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return out


class Crops(Dataset):
    def __init__(self, rows, size, mean, std, train=False):
        from torchvision.transforms import v2 as T

        self.rows, self.size, self.train = rows, size, train
        self.aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomApply([T.RandomRotation(20, fill=(124, 116, 104))], p=0.5),
                              T.RandomApply([T.ColorJitter(0.25, 0.25, 0.15, 0.02)], p=0.8), T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2)])
        self.to = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["img"]).convert("RGB")
        if self.train:
            w, h = img.size  # случайная обрезка края на 0–12%: детектор обводит болт то плотнее, то свободнее
            d = np.random.uniform(0, 0.12, 4)
            img = img.crop((int(w * d[0]), int(h * d[1]), max(int(w * d[0]) + 2, int(w * (1 - d[2]))), max(int(h * d[1]) + 2, int(h * (1 - d[3])))))
            if np.random.rand() < 0.3:  # имитация мелкой вырезки: уменьшить и вернуть обратно
                k = np.random.uniform(0.3, 0.8)
                img = img.resize((max(8, int(img.width * k)), max(8, int(img.height * k))), Image.BILINEAR)
        img = square(img, self.size)
        if self.train:
            img = self.aug(img)
        return self.to(img), torch.tensor(r["y"], dtype=torch.float32), i


def build(name, pretrained=True, drop_path=0.1, img_size=224):
    import timm

    kw = {"img_size": img_size} if "dinov2" in name or "siglip" in name or "eva02" in name else {}
    try:
        model = timm.create_model(name, pretrained=pretrained, num_classes=len(HEADS), drop_path_rate=drop_path, **kw)
    except TypeError:
        model = timm.create_model(name, pretrained=pretrained, num_classes=len(HEADS), **kw)
    cfg = timm.data.resolve_data_config({}, model=model)
    return model, kw.get("img_size", cfg["input_size"][-1]), cfg["mean"], cfg["std"]


@torch.no_grad()
def predict(model, rows, size, mean, std, dev, batch=64, workers=2, tta=True):
    model.eval()
    out = np.zeros((len(rows), len(HEADS)), np.float32)
    for x, _, idx in DataLoader(Crops(rows, size, mean, std), batch_size=batch, num_workers=workers):
        x = x.to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(x).float())
            if tta:
                p = (p + torch.sigmoid(model(x.flip(-1)).float())) / 2
        out[idx.numpy()] = p.cpu().numpy()
    return out


def fit(name, train_rows, cfg, dev):
    """Дообучить сеть целиком: шесть независимых выходов «есть дефект: да/нет», потери — взвешенная BCE."""
    cfg = {"epochs": 15, "batch": 32, "lr": 5e-5, "wd": 0.05, "warmup": 1, "workers": 2, "seed": 0, "ema": 0.998, "layer_decay": None,
           "staged": True, "staged_share": 0.1, "ext": False, "ext_share": 0.1, "heads": None, **cfg}
    heads = cfg["heads"] or list(range(len(HEADS)))  # heads=[k] — отдельная модель только под один дефект
    train_rows = [r for r in train_rows if cfg.get(r["part"], True)]  # staged=False / ext=False убирают эти вырезки
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model, size, mean, std = build(name, img_size=cfg.get("img_size", 224))
    model = model.to(dev)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"]))
    y = np.array([r["y"] for r in train_rows], np.float32)
    pos = ((y == 1).sum(0) / np.maximum(1, (y >= 0).sum(0))).clip(1e-3, 1 - 1e-3)
    pos_weight = torch.tensor(np.sqrt((1 - pos) / pos), device=dev)  # смягчённое выравнивание редких дефектов
    # постановочные фото все одного класса и с одного стола, внешние — с чужих объектов: каждой группе — своя доля эпохи
    part = np.array([r["part"] for r in train_rows])
    shares = {k: cfg[f"{k}_share"] for k in ("staged", "ext") if (part == k).any()}
    w = np.ones(len(train_rows))
    for k, share in shares.items():
        w[part == k] = share * (~np.isin(part, list(shares))).sum() / (1 - sum(shares.values())) / (part == k).sum()
    n_epoch = int((part != "ext").sum())  # длина эпохи как без внешних вырезок
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w / w.sum()), num_samples=n_epoch, replacement=True)
    dl = DataLoader(Crops(train_rows, size, mean, std, train=True), batch_size=cfg["batch"], sampler=sampler, num_workers=cfg["workers"], drop_last=True)
    if cfg["layer_decay"]:  # чем ближе слой ко входу, тем меньше шаг: общие признаки сети почти не меняются
        from timm.optim import create_optimizer_v2

        opt = create_optimizer_v2(model, opt="adamw", lr=cfg["lr"], weight_decay=cfg["wd"], layer_decay=cfg["layer_decay"])
        max_lr = [cfg["lr"] * g.get("lr_scale", 1.0) for g in opt.param_groups]
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        max_lr = cfg["lr"]
    steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=cfg["warmup"] / cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    for ep in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, t, _ in dl:
            x, t = x.to(dev), t.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logits = model(x)
            known = (t[:, heads] >= 0).float()
            loss = (F.binary_cross_entropy_with_logits(logits.float()[:, heads], t[:, heads].clamp(min=0), pos_weight=pos_weight[heads],
                                                       reduction="none") * known).sum() / known.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            tot += loss.item()
        print(f"  epoch {ep + 1}/{cfg['epochs']} loss {tot / len(dl):.4f} {time.time() - t0:.0f}s", flush=True)
    return ema.module, size, mean, std
