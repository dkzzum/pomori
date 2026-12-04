import argparse
import csv
import os

import cv2
import numpy as np

from common import MAX_SIDE, device, drop_background_blobs, drop_small, list_images, load_model, load_rgb, mask_to_polys, predict_prob, resize_max
from cvat_export import CvatMaskZip, CvatYoloZip, nfc, polys_to_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def overlay(img, mask, side=1280):
    img = resize_max(img, side)
    m = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    out[m > 0] = (0.45 * out[m > 0] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description="Предразметка дефектов (коррозия / повреждение ЛКП) для импорта в CVAT")
    ap.add_argument("images", help="папка с фото")
    ap.add_argument("--out", default=None, help="куда писать результат (по умолчанию predictions/<имя папки>)")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "defect_pvt2b3_3072.pt"))
    ap.add_argument("--thr", type=float, default=None, help="порог вероятности (по умолчанию из модели)")
    ap.add_argument("--min-area", type=int, default=40, help=f"убирать пятна мельче N пикселей (в масштабе {MAX_SIDE}px по длинной стороне)")
    ap.add_argument("--label", default="defect", help="имя метки в задаче CVAT")
    ap.add_argument("--single", action="store_true", help="одна маска на фото вместо маски на каждое пятно")
    ap.add_argument("--no-bg-filter", action="store_true", help="не убирать пятна, лежащие на фоне (земля, растительность, небо, человек)")
    ap.add_argument("--nfc", action="store_true", help="имена в архивах в форме NFC (если CVAT не находит кадры с буквой Й)")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    out = args.out or os.path.join(ROOT, "predictions", os.path.basename(os.path.normpath(args.images)))
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    if not args.no_preview:
        os.makedirs(os.path.join(out, "preview"), exist_ok=True)
    dev = device()
    model, ck = load_model(args.model, dev)
    thr = ck["thr"] if args.thr is None else args.thr
    mz = CvatMaskZip(os.path.join(out, "cvat_masks.zip"), args.label, args.single)
    yz = CvatYoloZip(os.path.join(out, "cvat_yolo_seg.zip"), args.label)
    rows = []
    files = list_images(args.images)
    for n, f in enumerate(files, 1):
        stem = os.path.splitext(f)[0]
        img = load_rgb(os.path.join(args.images, f))
        h, w = img.shape[:2]
        work = resize_max(img, ck["cfg"]["max_side"])
        k = max(work.shape[:2]) / min(max(h, w), MAX_SIDE)
        small = drop_small(predict_prob(model, work, dev) >= thr, round(args.min_area * max(1.0, k) ** 2))
        if small.any() and not args.no_bg_filter:
            from scene import background_prob

            small = drop_background_blobs(small, background_prob(work) >= 0.9)
        mask = (cv2.resize(small * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
        polys = mask_to_polys(mask, eps_px=max(1.0, max(h, w) / 1500))
        text = polys_to_text(polys)
        with open(os.path.join(out, "labels", stem + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        mz.add(nfc(stem, args.nfc), mask)
        yz.add(nfc(f, args.nfc), text)
        if not args.no_preview:
            cv2.imwrite(os.path.join(out, "preview", stem + ".jpg"), overlay(img, mask)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append([f, w, h, round(100 * float(mask.mean()), 2), len(polys)])
        print(f"[{n}/{len(files)}] {f}: {rows[-1][3]}% площади, пятен: {len(polys)}", flush=True)
    mz.close()
    yz.close()
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh, delimiter=";")
        wr.writerow(["file", "width", "height", "defect_pct", "blobs"])
        wr.writerows(rows)
    print(f"готово: {out} (порог {thr})")


if __name__ == "__main__":
    main()
