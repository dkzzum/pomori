"""Выбор порогов на valid и запись в models/bolts.json.

    python thresholds.py --single m1600 --ensemble m1600 l1280 dfine_l1280

Имена — папки в runs/ с файлом tta_valid.json (его создаёт run_split.py). Для одиночной модели берётся её вариант,
обученный только на train: итоговая модель обучена и на valid, по ней порог выбирать нельзя.
"""
import argparse
import json
import os

import numpy as np

from evalutil import pr_curve
from pr import HERE, combine, summary


def pick(preds, kind):
    s, prec, rec, _ = pr_curve(os.path.join(HERE, "data", "valid", "_annotations.coco.json"), preds)
    if kind == "balanced":  # наибольший F1
        k = int(np.argmax(2 * prec * rec / (prec + rec + 1e-9)))
    elif kind == "precision":  # наибольшая полнота при точности не ниже 0,95
        ok = np.where(prec >= 0.95)[0]
        k = int(ok[np.argmax(rec[ok])])
    else:  # наибольшая точность при полноте не ниже 0,90
        ok = np.where(rec >= 0.90)[0]
        k = int(ok[np.argmax(prec[ok])])
    return round(float(s[k]), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", required=True)
    ap.add_argument("--ensemble", nargs="+", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "models", "bolts.json"))
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    for mode, names in (("single", [args.single]), ("ensemble", args.ensemble)):
        preds = combine(names, "valid", iou=cfg["wbf_iou"])
        cfg["thresholds"][mode] = {kind: pick(preds, kind) for kind in ("balanced", "precision", "recall")}
        for kind, thr in cfg["thresholds"][mode].items():
            v = summary(preds, "valid", thr)
            print(f"{mode:<9}{kind:<10} порог {thr:.2f} | valid: точность {v['P']:.3f}, полнота {v['R']:.3f}")
    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("записано:", args.config)


if __name__ == "__main__":
    main()
