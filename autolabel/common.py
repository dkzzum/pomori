import json
import os
import re
import unicodedata
from types import MethodType

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = os.path.join(ROOT, "Датасеты", "сегментация", "Фото для сегментации")
LABELS = os.path.join(ROOT, "Датасеты", "сегментация", "labels_pre")
IMG_EXT = (".jpg", ".jpeg", ".png")
MAX_SIDE = 1536
DEFAULT_CFG = {"arch": "unet", "encoder": "resnet34", "max_side": MAX_SIDE}
TILE, OVERLAP = 1024, 128
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT) and not f.startswith("."))


def site_of(stem):
    s = unicodedata.normalize("NFC", stem).replace(" ", "")
    s = re.sub(r"(_20\d\d)?_\d+$", "", s)
    return re.sub(r"_0+(\d)", r"_\1", s)


def load_rgb(path):
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def resize_max(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    k = max_side / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def read_polys(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [line.split() for line in f if line.strip()]
    return [np.array(r[1:], np.float64).reshape(-1, 2) for r in rows if len(r) >= 7]


def rasterize(polys, h, w):
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p * [w, h]).astype(np.int32)], 1)
    return m


def build_cache(img_dir, lbl_dir, cache_dir, max_side=MAX_SIDE):
    meta_path = os.path.join(cache_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    os.makedirs(cache_dir, exist_ok=True)
    meta = []
    for i, f in enumerate(list_images(img_dir)):
        stem = os.path.splitext(f)[0]
        img = load_rgb(os.path.join(img_dir, f))
        oh, ow = img.shape[:2]
        img = resize_max(img, max_side)
        h, w = img.shape[:2]
        np.save(os.path.join(cache_dir, f"{i}.npy"), img)
        np.save(os.path.join(cache_dir, f"{i}_m.npy"), rasterize(read_polys(os.path.join(lbl_dir, stem + ".txt")), h, w))
        meta.append({"i": i, "file": f, "stem": stem, "site": site_of(stem), "h": h, "w": w, "oh": oh, "ow": ow})
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def clean_mask(y, bg_prob, thr=0.9, ignore_thr=0.5):
    """Разметка без фона: 1 — дефект, 255 — не учитывать (фон вероятен), 0 — остальное. bg_prob в 0..255."""
    bg = bg_prob >= round(thr * 255)
    mc = (y & ~bg).astype(np.uint8)
    mc[y & ~bg & (bg_prob >= round(ignore_thr * 255))] = 255
    return mc


def make_folds(meta, k):
    sites = {}
    for m in meta:
        sites.setdefault(m["site"], []).append(m["i"])
    load = [0] * k
    fold_of = {}
    for site, idx in sorted(sites.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        j = int(np.argmin(load))
        load[j] += len(idx)
        fold_of[site] = j
    return fold_of


def build_model(cfg=None, pretrained=True):
    import segmentation_models_pytorch as smp

    cfg = {**DEFAULT_CFG, **(cfg or {})}
    arch = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "fpn": smp.FPN, "upernet": smp.UPerNet,
            "segformer": smp.Segformer, "deeplab": smp.DeepLabV3Plus}[cfg["arch"]]
    return arch(cfg["encoder"], encoder_weights="imagenet" if pretrained else None, classes=1)


def to_tensor(img):
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


@torch.no_grad()
def _predict_whole(model, img, dev):
    h, w = img.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    x = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    x = to_tensor(x)[None].to(dev)
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        p = torch.sigmoid(model(x).float()) + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)
    return (p[0, 0, :h, :w] / 2).float().cpu().numpy()


def _starts(n, tile, step):
    if n <= tile:
        return [0]
    return sorted({min(s, n - tile) for s in range(0, n - tile + step, step)})


def predict_prob(model, img, dev, tile=TILE, overlap=OVERLAP):
    """Вероятность дефекта по пикселям; большие кадры считаются перекрывающимися фрагментами."""
    h, w = img.shape[:2]
    if max(h, w) <= 1.6 * tile:
        return _predict_whole(model, img, dev)
    acc, wsum = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).clip(max=overlap).astype(np.float32)
    for y0 in _starts(h, tile, tile - overlap):
        for x0 in _starts(w, tile, tile - overlap):
            part = img[y0:y0 + tile, x0:x0 + tile]
            wgt = np.outer(ramp[:part.shape[0]], ramp[:part.shape[1]])
            acc[y0:y0 + tile, x0:x0 + tile] += _predict_whole(model, part, dev) * wgt
            wsum[y0:y0 + tile, x0:x0 + tile] += wgt
    return acc / wsum


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ck["cfg"] = {**DEFAULT_CFG, **ck.get("cfg", {})}
    model = build_model(ck["cfg"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval(), ck


def enable_mps_attention(model):
    """Use PyTorch SDPA for the MiT encoder's attention during inference."""
    from segmentation_models_pytorch.encoders.mix_transformer import Attention

    def forward(layer, x, height, width):
        batch, tokens, channels = x.shape
        heads = layer.num_heads
        head_dim = channels // heads
        q = layer.q(x).reshape(batch, tokens, heads, head_dim).transpose(1, 2)
        if layer.sr_ratio > 1:
            reduced = layer.sr(x.transpose(1, 2).reshape(batch, channels, height, width))
            x = layer.norm(reduced.flatten(2).transpose(1, 2))
        k, v = layer.kv(x).reshape(batch, -1, 2, heads, head_dim).permute(2, 0, 3, 1, 4).unbind()
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=layer.scale)
        return layer.proj_drop(layer.proj(out.transpose(1, 2).reshape(batch, tokens, channels)))

    if not model.training:
        for layer in model.modules():
            if isinstance(layer, Attention):
                layer.forward = MethodType(forward, layer)


def drop_small(mask, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
    keep = keep[keep != 0]
    return np.isin(lab, keep).astype(np.uint8)


def mask_to_polys(mask, eps_px=1.0):
    h, w = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        c = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append(np.clip(c / [w, h], 0, 1))
    return polys


def metrics(tp, fp, fn):
    return {
        "iou": tp / max(1, tp + fp + fn),
        "dice": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
    }


def drop_background_blobs(mask, bg, share=0.5):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    on_bg = np.bincount(lab[bg], minlength=n)
    keep = on_bg <= share * stats[:, cv2.CC_STAT_AREA]
    keep[0] = False
    return keep[lab].astype(np.uint8)
