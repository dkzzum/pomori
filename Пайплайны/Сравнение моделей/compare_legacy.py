"""Compare saved current predictions with legacy YOLO inference, without training.

Run with DIPLOM/pomorcom/.venv/bin/python, separately for seg, det and cls.
"""

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def key(name):
    return unicodedata.normalize("NFC", Path(name).stem).casefold()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(tp, fp, fn):
    return dict(p=tp/max(1, tp+fp), r=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn),
                iou=tp/max(1, tp+fp+fn), tp=tp, fp=fp, fn=fn)


def mask_counts(pred, y):
    return (int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum()))


def segmentation(old, inf):
    sys.path.insert(0, str(ROOT / "autolabel"))
    from common import drop_background_blobs, drop_small

    dataset = ROOT / "Датасеты/сегментация/Фото для сегментации"
    cache = ROOT / "runs/cache"
    ref = read(cache / "meta.json")
    old_labels = {key(p) for p in (old / "datasets/Для сегментации/labels_segmentation/labels/train").glob("*.txt")}
    model = inf.load_segmenter()
    summed = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    archive = ROOT / "predictions/Фото для сегментации/cvat_masks.zip"
    empty = {key(r["file"]) for r in rows(archive.with_name("summary.csv"))
             if r["defect_pct"] == "0.0" and r["blobs"] == "0"}
    with ZipFile(archive) as z:
        entries = {key(name): name for name in z.namelist() if name.startswith("SegmentationClass/")}
        for m in ref:
            h, w, img_id = m["h"], m["w"], m["i"]
            filename = m["file"]
            y = np.load(cache / f"{img_id}_mc.npy")
            bg = cv2.imread(str(ROOT / f"runs/scene/{img_id}.png"), 0) >= round(0.9 * 255)
            areas, _ = inf.segment_coating(dataset / filename, model)
            legacy = np.zeros((h, w), np.uint8)
            for area in areas:
                pts = np.round(area.mask * [w/m["ow"], h/m["oh"]]).astype(np.int32)
                cv2.fillPoly(legacy, [pts], 1)
            k = key(filename)
            if k in entries:
                mask = cv2.imdecode(np.frombuffer(z.read(entries[k]), np.uint8), 0)
                final = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                assert k in empty, filename
                final = np.zeros((h, w), dtype=bool)
            prob = cv2.imread(str(ROOT / f"runs/exp/final_cv/oof/{img_id}.png"), 0)
            oof = drop_background_blobs(drop_small(prob >= round(.30 * 255), 40), bg) > 0
            subset = "listed_legacy_train" if key(filename) in old_labels else "not_listed_legacy_train"
            for group in ("all_298", subset):
                for name, q in (("legacy", legacy > 0), ("new_final", final), ("new_oof", oof)):
                    summed[group, name] += mask_counts(q, y)
            if (img_id + 1) % 50 == 0:
                print(f"segmentation {img_id + 1}/{len(ref)}", file=sys.stderr, flush=True)
    return {group: {name: scores(*(int(v) for v in counts)) for (g, name), counts in summed.items() if g == group}
            for group in sorted({g for g, _ in summed})}


def detection(old, inf):
    sys.path.insert(0, str(ROOT / "bolts"))
    from evalutil import coco_metrics, iou_matrix
    from pr import combine

    base = ROOT / "bolts"
    data = ROOT / "Датасеты/БолтовыеСоединения/images/train"
    index = {r["file"]: r for r in rows(base / "data/index.csv") if r["split"] == "test"}
    gt_path = base / "data/test/_annotations.coco.json"
    gt = read(gt_path)
    splits, training_sites = {}, set()
    from prep import site_of

    with ZipFile(old / "datasets/Для детекции/dataset_detections_split.zip") as z:
        for split in ("train", "val", "test"):
            names = z.read(f"dataset_detections/{split}.txt").decode("utf-8-sig").splitlines()
            splits[split] = {key(s) for s in names}
            if split != "test":
                training_sites.update(site_of(Path(s).stem) for s in names)
    part = {}
    legacy_preds = []
    model = inf.load_detector()
    for i, image in enumerate(gt["images"], 1):
        r = index[image["file_name"]]
        src = r["source"]
        part[image["id"]] = next((p for p in ("train", "val", "test") if key(src) in splits[p]), "other")
        frame = inf.load_image(data / src)
        res = model.predict(source=frame, imgsz=640, conf=.02, iou=.7, verbose=False)[0]
        kx, ky = image["width"]/frame.width, image["height"]/frame.height
        for bbox, conf, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            x0, y0, x1, y1 = bbox
            legacy_preds.append(dict(image_id=image["id"], category_id=int(cls), bbox=[x0*kx, y0*ky, (x1-x0)*kx, (y1-y0)*ky], score=conf))
        if i % 50 == 0:
            print(f"detection {i}/{len(gt['images'])}", file=sys.stderr, flush=True)
    cfg = read(base / "models/bolts.json")
    model_preds = {
        "legacy": (legacy_preds, .35),
        "new_single": (combine(["final_m1600"], "test"), cfg["thresholds"]["single"]["balanced"]),
        "new_ensemble": (combine(["final_m1600", "l1280", "dfine_l1280"], "test"), cfg["thresholds"]["ensemble"]["balanced"]),
    }
    subsets = {"all": set(part), **{p: {i for i, s in part.items() if p == s} for p in splits}}
    subsets["both_holdout_sites"] = {i["id"] for i in gt["images"] if part[i["id"]] == "test"
                                     and index[i["file_name"]]["site"] not in training_sites}
    result = {}
    for sub, ids in subsets.items():
        out = result[sub] = {"images": len(ids)}
        for cat in (0, 1):
            gold = defaultdict(list)
            for a in gt["annotations"]:
                if a["category_id"] == cat and a["image_id"] in ids:
                    gold[a["image_id"]].append(a["bbox"])
            pos = sum(map(len, gold.values()))
            out[str(cat)] = {"positives": pos}
            for name, (preds, threshold) in model_preds.items():
                found = defaultdict(list)
                for p in preds:
                    if p["category_id"] == cat and p["image_id"] in ids and p["score"] >= threshold:
                        found[p["image_id"]].append(p)
                tp, fp = 0, 0
                for img, preds_img in found.items():
                    preds_img.sort(key=lambda d: -d["score"])
                    mat = iou_matrix([d["bbox"] for d in preds_img], gold[img])
                    for row in mat:
                        if len(row) and row.max() >= .5:
                            mat[:, row.argmax()] = -1
                            tp += 1
                        else:
                            fp += 1
                out[str(cat)][name] = scores(tp, fp, pos - tp)
    result["legacy_full_test_ap"] = coco_metrics(str(gt_path), legacy_preds)
    return result


def classification(old, inf):
    from compat import AlbumentationsTransform
    from config import BINARY_THRESHOLDS, CLS_IMGSZ

    base = ROOT / "cls"
    cfg = read(base / "models/cls.json")
    index = {r["file"]: r for r in rows(base / "data/index.csv")}
    old_splits = defaultdict(set)
    for path in (old / "datasets/классификация/dataset_split").glob("*/*/*"):
        if path.suffix.lower() in EXTS:
            with path.open("rb") as f:
                old_splits[hashlib.file_digest(f, "sha256").digest()].add(path.parent.parent.name)
    ids, y, splits = [], [], []
    current = {}
    for weights in cfg["ensemble"]:
        run = Path(weights).stem
        with np.load(base / f"runs/{run}/test.npz") as d:
            if not ids:
                ids = list(d["ids"])
            assert ids == list(d["ids"])
            current[weights] = d["test"]
    for image in ids:
        row = index[image]
        y.append([int(row[h]) for h in cfg["heads"][:-1]])
        with open(row["path"], "rb") as f:
            splits.append(old_splits[hashlib.file_digest(f, "sha256").digest()])
    y = np.array(y, dtype=bool)
    y = np.column_stack([y, y.any(1)])
    models = inf.load_classifiers()
    probs = {}
    for head, model in models.items():
        transform = getattr(model.model, "transforms", None)
        if not callable(transform):
            transform = AlbumentationsTransform(train=False, imgsz=CLS_IMGSZ)
        dev = next(model.model.parameters()).device
        batch_probs = []
        model.model.eval()
        with torch.inference_mode():
            for start in range(0, len(ids), 8):
                imgs = [Image.open(base / "data/img" / i).convert("RGB") for i in ids[start:start + 8]]
                tensors = torch.stack([torch.as_tensor(transform(im)).float() for im in imgs]).to(dev)
                pred = model.model(tensors)
                logits = pred[0] if isinstance(pred, (list, tuple)) else pred
                batch_probs.extend(logits.softmax(dim=1)[:, inf.positive_index(model, head)].cpu().tolist())
        probs[head] = np.array(batch_probs)
        print(f"classification {head}: {len(batch_probs)}", file=sys.stderr, flush=True)
    legacy = np.column_stack([probs[h] >= BINARY_THRESHOLDS[h] for h in cfg["heads"][:-1]])
    predicted = {"legacy": np.column_stack([legacy, legacy.any(1)])}
    for mode in ("single", "ensemble"):
        p = np.mean([current[w] for w in cfg[mode]], axis=0)
        predicted[mode] = p >= [cfg["thresholds"][mode][h]["balanced"] for h in cfg["heads"]]
    result = {}
    for label, mask in (("all", np.ones(len(y), bool)), ("old_val_only", np.array([p == {"val"} for p in splits])),
                        ("old_train_overlap", np.array(["train" in p for p in splits]))):
        sub = result[label] = {"crops": int(mask.sum()), "metrics": {}}
        for mode, pred in predicted.items():
            sub["metrics"][mode] = {}
            for j, h in enumerate(cfg["heads"]):
                a, b = y[mask, j], pred[mask, j]
                sub["metrics"][mode][h] = {**scores(int((a & b).sum()), int((~a & b).sum()), int((a & ~b).sum())),
                                           "positives": int(a.sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["seg", "det", "cls"])
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.legacy / "project"))
    import inference

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    result = dict(seg=segmentation, det=detection, cls=classification)[args.task](args.legacy, inference)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
