"""Rank the lightweight candidates using only development predictions, without training."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLS = ROOT / "cls"
RUN = ROOT / "runs"


def scores(tp, fp, fn):
    return {
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "iou": float(tp / max(1, tp + fp + fn)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
    }


def classification(names):
    sys.path.insert(0, str(CLS))
    from metrics import HEADS, index, load_cv
    from sklearn.metrics import average_precision_score
    from thresholds import pick

    rows = index()
    expected = {k for k, r in rows.items() if r["part"] == "dev"}
    results = {}
    for name in names:
        ids, p = load_cv(name)
        if len(ids) != len(expected) or set(ids) != expected or not np.isfinite(p).all():
            raise ValueError(f"Incomplete development predictions: {name}")
        y = np.array([rows[i]["y"] for i in ids], dtype=bool)
        fold = np.array([int(rows[i]["fold"]) for i in ids])
        q = np.zeros_like(y)
        for f in np.unique(fold):
            fit, val = fold != f, fold == f
            for j in range(len(HEADS)):
                q[val, j] = p[val, j] >= pick(y[fit, j], p[fit, j], "balanced")
        per_class = {
            h: {
                **scores((q[:, j] & y[:, j]).sum(), (q[:, j] & ~y[:, j]).sum(), (~q[:, j] & y[:, j]).sum()),
                "ap": float(average_precision_score(y[:, j], p[:, j])),
            }
            for j, h in enumerate(HEADS)
        }
        final_label = q.any(axis=1)
        any_truth = y[:, -1]
        results[name] = {
            "macro_f1": float(np.mean([per_class[h]["f1"] for h in HEADS[:-1]])),
            "macro_ap": float(np.mean([per_class[h]["ap"] for h in HEADS[:-1]])),
            "review_flag": scores((final_label & any_truth).sum(), (final_label & ~any_truth).sum(),
                                  (~final_label & any_truth).sum()),
            "per_head": per_class,
        }
    return dict(sorted(results.items(), key=lambda item: (-item[1]["macro_f1"], -item[1]["macro_ap"])))


def segmentation(names):
    sys.path.insert(0, str(ROOT / "autolabel"))
    from common import make_folds
    from exp_eval import THRS, counts, summarize

    meta = json.loads((RUN / "cache/meta.json").read_text(encoding="utf-8"))
    fold_of = make_folds(meta, 4)
    folds = np.array([fold_of[m["site"]] for m in meta])
    results = {}
    for name in names:
        cache = RUN / "exp" / f"counts_{name}.npz"
        if cache.is_file():
            with np.load(cache) as data:
                raw, post = data["raw"], data["post"]
        else:
            _, raw, post = counts(str(RUN), name)
            np.savez(cache, raw=raw, post=post)
        total = np.zeros(3, dtype=np.int64)
        fold_thresholds = []
        for f in np.unique(folds):
            fit_counts = post[folds != f].sum(0)
            j = max(range(len(THRS)), key=lambda k: scores(*fit_counts[k])["iou"])
            total += post[folds == f, j].sum(0)
            fold_thresholds.append(THRS[j])
        fitted, _ = summarize(meta, raw, post)
        results[name] = {**scores(*total), "fold_thresholds": fold_thresholds,
                         "deployment_threshold": fitted["threshold"], "per_fold_iou_at_deployment_threshold": fitted["per_fold_iou"]}
    return dict(sorted(results.items(), key=lambda item: -item[1]["iou"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=("cls", "seg"))
    ap.add_argument("names", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = (classification if args.task == "cls" else segmentation)(args.names)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = ("macro_f1", "macro_ap") if args.task == "cls" else ("iou", "precision", "recall", "deployment_threshold")
    for name, metrics in result.items():
        print(name, " ".join(f"{f}={metrics[f]:.4f}" for f in fields), flush=True)


if __name__ == "__main__":
    main()
