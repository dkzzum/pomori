"""Дообучение D-FINE / RT-DETRv2 (Hugging Face transformers, веса Apache-2.0) на наборе болтов — второе семейство для сравнения."""
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

from evalutil import best_f1, coco_metrics

MEAN, STD = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)  # D-FINE и RT-DETR принимают картинку в диапазоне 0..1 без нормировки


class Coco(Dataset):
    def __init__(self, root, split, res, train):
        self.dir = os.path.join(root, split)
        with open(os.path.join(self.dir, "_annotations.coco.json"), encoding="utf-8") as f:
            d = json.load(f)
        self.images = d["images"]
        self.ann = {}
        for a in d["annotations"]:
            self.ann.setdefault(a["image_id"], []).append(a)
        aug = [T.RandomPhotometricDistort(p=0.5), T.RandomZoomOut(fill=0, side_range=(1.0, 2.0), p=0.3), T.RandomIoUCrop(),
               T.SanitizeBoundingBoxes(min_size=2), T.RandomHorizontalFlip()] if train else []
        self.tf = T.Compose(aug + [T.Resize((res, res)), T.ToImage(), T.ToDtype(torch.float32, scale=True), T.SanitizeBoundingBoxes(min_size=1)])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = Image.open(os.path.join(self.dir, im["file_name"])).convert("RGB")
        anns = self.ann.get(im["id"], [])
        boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns], dtype=torch.float32).reshape(-1, 4)
        target = {"boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(img.height, img.width)),
                  "labels": torch.tensor([a["category_id"] for a in anns], dtype=torch.long)}
        img, target = self.tf(img, target)
        h, w = img.shape[-2:]
        b = target["boxes"].as_subclass(torch.Tensor)
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h, (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h], 1).clamp(0, 1)
        return img, {"class_labels": target["labels"], "boxes": cxcywh}, i


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch]


@torch.no_grad()
def predict(model, processor, ds, dev, batch=8, threshold=0.02, workers=4):
    model.eval()
    preds = []
    for x, _, idx in DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate):
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out = model(pixel_values=x.to(dev))
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        sizes = torch.tensor([[ds.images[i]["height"], ds.images[i]["width"]] for i in idx], device=dev)
        for i, r in zip(idx, processor.post_process_object_detection(out, threshold=threshold, target_sizes=sizes)):
            for (x0, y0, x1, y1), sc, c in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
                preds.append({"image_id": ds.images[i]["id"], "category_id": int(c), "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)], "score": round(sc, 4)})
    return preds


def run(cfg, data, out, splits=("valid",)):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    cfg = {"model": "ustc-community/dfine-large-coco", "resolution": 896, "epochs": 30, "batch": 8, "lr": 1e-4, "lr_backbone": 1e-5,
           "warmup": 300, "ema": 0.9995, "plain_epochs": 4, "workers": 4, "amp": True, **cfg}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = cfg["resolution"]
    processor = AutoImageProcessor.from_pretrained(cfg["model"])
    model = AutoModelForObjectDetection.from_pretrained(cfg["model"], num_labels=2, id2label={0: "bolt", 1: "missing_bolt"},
                                                        label2id={"bolt": 0, "missing_bolt": 1}, ignore_mismatched_sizes=True).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    train_ds, plain_ds = Coco(data, cfg.get("train_split", "train"), res, True), Coco(data, cfg.get("train_split", "train"), res, False)
    val_ds = Coco(data, "valid", res, False)
    back = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": back, "lr": cfg["lr_backbone"]}, {"params": rest, "lr": cfg["lr"]}], weight_decay=1e-4)
    steps = cfg["epochs"] * (len(train_ds) // cfg["batch"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and dev.type == "cuda")
    scales = [res + 64 * k for k in range(-3, 4)]
    best, step, log = {"bolt_mAP": -1}, 0, []
    gt = os.path.join(data, "valid", "_annotations.coco.json")
    for ep in range(cfg["epochs"]):
        last = ep >= cfg["epochs"] - cfg["plain_epochs"]  # последние эпохи — без сильных аугментаций и смены масштаба
        dl = DataLoader(plain_ds if last else train_ds, batch_size=cfg["batch"], shuffle=True, num_workers=cfg["workers"], collate_fn=collate, drop_last=True)
        model.train()
        t0, tot = time.time(), 0.0
        for x, targets, _ in dl:
            x = x.to(dev)
            if not last:
                s = random.choice(scales)
                x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
            targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
            with torch.autocast(dev.type, enabled=cfg["amp"] and dev.type == "cuda"):
                loss = model(pixel_values=x, labels=targets).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            d = cfg["ema"] * (1 - math.exp(-step / 500))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item()
            if cfg.get("max_steps") and step >= cfg["max_steps"]:
                break
        preds = predict(ema, processor, val_ds, dev, workers=cfg["workers"])
        m = coco_metrics(gt, preds)
        log.append({"epoch": ep + 1, "loss": round(tot / max(1, len(dl)), 3), "bolt_mAP": m.get("bolt_mAP"), "bolt_mAP50": m.get("bolt_mAP50"), "s": round(time.time() - t0)})
        print(log[-1], flush=True)
        if m.get("bolt_mAP", -1) > best["bolt_mAP"]:
            best = {"bolt_mAP": m["bolt_mAP"], "epoch": ep + 1}
            os.makedirs(out, exist_ok=True)
            torch.save(ema.state_dict(), os.path.join(out, "best.pt"))
        if cfg.get("max_steps") and step >= cfg["max_steps"]:
            break
    ema.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
    result, all_preds = {"best": best, "log": log, "cfg": cfg}, {}
    for split in splits:
        ds = val_ds if split == "valid" else Coco(data, split, res, False)
        all_preds[split] = predict(ema, processor, ds, dev, workers=cfg["workers"])
        g = os.path.join(data, split, "_annotations.coco.json")
        result[split] = {**coco_metrics(g, all_preds[split]), "bolt_f1": best_f1(g, all_preds[split])}
    return result, all_preds
