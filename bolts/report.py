"""Сводка экспериментов: python report.py [имена...] — метрики по сохранённым предсказаниям на valid/test."""
import argparse
import json
import os

from evalutil import at_threshold, best_f1, coco_metrics

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(name, split, data):
    path = os.path.join(HERE, "runs", name, f"preds_{split}.json")
    if not os.path.exists(path):
        return None
    gt = os.path.join(data, split, "_annotations.coco.json")
    with open(gt, encoding="utf-8") as f:
        ids = {im["id"] for im in json.load(f)["images"]}
    with open(path) as f:
        preds = [p for p in json.load(f) if p["image_id"] in ids]
    return {**coco_metrics(gt, preds), "f1": best_f1(gt, preds), "preds": preds, "gt": gt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    names = args.names or sorted(n for n in os.listdir(os.path.join(HERE, "runs")) if os.path.isdir(os.path.join(HERE, "runs", n)))
    print(f"{'run':<16}{'split':<7}{'mAP':>7}{'mAP50':>7}{'small':>7}{'medium':>7}{'large':>7}{'AR':>7} | {'F1':>6}{'P':>6}{'R':>6}{'thr':>6} | min  $")
    for n in names:
        res_path = os.path.join(HERE, "runs", n, "result.json")
        info = json.load(open(res_path)) if os.path.exists(res_path) else {}
        thr = None
        for split in ("valid", "test"):
            r = evaluate(n, split, args.data)
            if r is None:
                continue
            f = r["f1"] if split == "valid" or thr is None else {**at_threshold(r["gt"], r["preds"], thr), "thr": thr}
            thr = r["f1"]["thr"] if split == "valid" else thr
            print(f"{n:<16}{split:<7}{r['bolt_mAP']:>7.3f}{r['bolt_mAP50']:>7.3f}{r['bolt_AP_small']:>7.3f}{r['bolt_AP_medium']:>7.3f}{r['bolt_AP_large']:>7.3f}{r['bolt_AR']:>7.3f} |"
                  f"{f['f1']:>6.3f}{f['precision']:>6.3f}{f['recall']:>6.3f}{f['thr']:>6.2f} | {info.get('seconds', 0) / 60:>4.0f} {info.get('usd_est', 0):.2f}")


if __name__ == "__main__":
    main()
