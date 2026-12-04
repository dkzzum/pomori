import argparse
import os
import unicodedata
import zipfile

import cv2
import numpy as np

from common import list_images, load_rgb, rasterize, read_polys

COLOR = (255, 0, 255)


def _voc_colormap(n=256):
    cmap = np.zeros((n, 3), np.int64)
    idx = np.arange(n)
    for j in range(7, -1, -1):
        for c in range(3):
            cmap[:, c] |= ((idx >> c) & 1) << j
        idx >>= 3
    return cmap.astype(np.uint8)


CMAP = _voc_colormap()


def _png(rgb):
    return cv2.imencode(".png", np.ascontiguousarray(rgb[..., ::-1]))[1].tobytes()


def nfc(name, on):
    return unicodedata.normalize("NFC", name) if on else name


class CvatMaskZip:
    """Архив в формате CVAT «Segmentation mask 1.1»; каждое пятно — отдельная маска."""

    def __init__(self, path, label, single=False):
        self.z = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED)
        self.label, self.single, self.stems = label, single, []

    def add(self, stem, mask):
        if not mask.any():
            return
        if self.single:
            inst = (mask > 0).astype(np.uint8)
        else:
            n, inst, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
            if n > 256:
                order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
                remap = np.zeros(n, np.int32)
                remap[order] = np.minimum(np.arange(1, n), 255)
                inst = remap[inst]
        cls = np.zeros((*mask.shape, 3), np.uint8)
        cls[mask > 0] = COLOR
        self.z.writestr(f"SegmentationClass/{stem}.png", _png(cls))
        self.z.writestr(f"SegmentationObject/{stem}.png", _png(CMAP[inst]))
        self.stems.append(stem)

    def close(self):
        self.z.writestr("labelmap.txt", "background:0,0,0::\n%s:%d,%d,%d::\n" % (self.label, *COLOR))
        self.z.writestr("ImageSets/Segmentation/default.txt", "".join(s + "\n" for s in self.stems))
        self.z.close()


class CvatYoloZip:
    """Архив в формате CVAT «Ultralytics YOLO Segmentation 1.0» (полигоны)."""

    def __init__(self, path, label):
        self.z = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)
        self.label, self.files = label, []

    def add(self, file, text):
        self.z.writestr(f"labels/train/{os.path.splitext(file)[0]}.txt", text)
        self.files.append(file)

    def close(self):
        self.z.writestr("data.yaml", 'path: ./\ntrain: train.txt\nnames:\n  0: "%s"\n' % self.label)
        self.z.writestr("train.txt", "".join(f"images/train/{f}\n" for f in self.files))
        self.z.close()


def polys_to_text(polys):
    return "".join("0 " + " ".join(f"{v:.6f}" for v in p.reshape(-1)) + "\n" for p in polys)


def main():
    ap = argparse.ArgumentParser(description="Упаковать готовые YOLO-seg лейблы в архивы для импорта в CVAT")
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--out", required=True, help="папка для архивов")
    ap.add_argument("--label", default="defect", help="имя метки в задаче CVAT")
    ap.add_argument("--single", action="store_true", help="одна маска на фото вместо маски на каждое пятно")
    ap.add_argument("--nfc", action="store_true", help="имена в архивах в форме NFC (если CVAT не находит кадры с буквой Й)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mz = CvatMaskZip(os.path.join(args.out, "cvat_masks.zip"), args.label, args.single)
    yz = CvatYoloZip(os.path.join(args.out, "cvat_yolo_seg.zip"), args.label)
    for f in list_images(args.images):
        stem = os.path.splitext(f)[0]
        polys = read_polys(os.path.join(args.labels, stem + ".txt"))
        h, w = load_rgb(os.path.join(args.images, f)).shape[:2]
        mz.add(nfc(stem, args.nfc), rasterize(polys, h, w))
        yz.add(nfc(f, args.nfc), polys_to_text(polys))
    mz.close()
    yz.close()
    print("готово:", args.out)


if __name__ == "__main__":
    main()
