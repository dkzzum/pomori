"""Метрики бинарных классификаторов по сохранённым предсказаниям (только подсчёт, без обучения).

    .venv/bin/python metrics.py probe                 # сравнение сетей-основ (линейная проба)
    .venv/bin/python metrics.py cv имя1 имя2 имя1+имя2  # дообученные модели и их ансамбли на отложенных площадках
"""
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
DEFECTS = ["bolt_corrosion", "nut_corrosion", "missing_lock_nut", "loose_bolt", "insufficient_threads"]
HEADS = DEFECTS + ["any_defect"]
SHORT = ["корр.болта", "корр.гайки", "нет контрг.", "ослаблен", "мало резьбы", "любой дефект"]


def index():
    with open(os.path.join(HERE, "data", "index.csv"), encoding="utf-8-sig") as f:
        rows = {r["file"]: r for r in csv.DictReader(f, delimiter=";")}
    for r in rows.values():
        r["y"] = [int(r[d]) for d in DEFECTS]
        r["y"].append(int(any(r["y"])))
    return rows


def best_f1(y, p):
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    prec, rec = tp / (np.arange(len(y)) + 1), tp / max(1, y.sum())
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    k = int(np.argmax(f1))
    return float(f1[k]), float(prec[k]), float(rec[k]), float(p[order][k])


def at_thr(y, p, thr):
    q = p >= thr
    tp = int((q & (y == 1)).sum())
    return tp / max(1, int(q.sum())), tp / max(1, int(y.sum()))


def table(y, p, title):
    print(title)
    print(f"  {'':<14}{'примеров':>9}{'AUC':>7}{'AP':>7}{'F1':>7}{'точн.':>7}{'полн.':>7}{'порог':>7}")
    out = {}
    for j, h in enumerate(HEADS):
        if y[:, j].sum() < 2 or y[:, j].sum() > len(y) - 2:
            continue
        f1, pr, rc, thr = best_f1(y[:, j], p[:, j])
        out[h] = {"auc": roc_auc_score(y[:, j], p[:, j]), "ap": average_precision_score(y[:, j], p[:, j]), "f1": f1, "p": pr, "r": rc, "thr": thr}
        print(f"  {SHORT[j]:<14}{int(y[:, j].sum()):>9}{out[h]['auc']:>7.3f}{out[h]['ap']:>7.3f}{f1:>7.3f}{pr:>7.3f}{rc:>7.3f}{thr:>7.2f}")
    return out


def load_cv(name):
    """Предсказания на отложенных площадках; 'a+b' — среднее вероятностей нескольких моделей."""
    parts = [np.load(os.path.join(HERE, "runs", n, "oof.npz"), allow_pickle=True) for n in name.split("+")]
    assert all(list(p["ids"]) == list(parts[0]["ids"]) for p in parts)
    return list(parts[0]["ids"]), np.mean([p["oof"] for p in parts], 0)


def main():
    rows = index()
    if sys.argv[1] == "probe":
        d = np.load(os.path.join(HERE, "runs", "probe", "probe.npz"), allow_pickle=True)
        info = json.load(open(os.path.join(HERE, "runs", "probe", "probe.json")))
        dev = d["is_dev"]
        y = d["y"][dev]
        print(f"{'сеть-основа':<46}{'парам., млн':>12}" + "".join(f"{s:>13}" for s in SHORT) + f"{'среднее AP':>12}")
        res = []
        for name in info:
            if "error" in info[name]:
                print(f"{name:<46} ошибка: {info[name]['error'][:80]}")
                continue
            p = d[name][dev]
            ap = [average_precision_score(y[:, j], p[:, j]) for j in range(len(HEADS))]
            res.append((np.mean(ap[:5]), name, ap))
        for m, name, ap in sorted(res, reverse=True):
            print(f"{name:<46}{info[name]['params_m']:>12}" + "".join(f"{a:>13.3f}" for a in ap) + f"{m:>12.3f}")
        print("доля положительных (AP у случайного ответа):", "  ".join(f"{s} {v:.2f}" for s, v in zip(SHORT, y.mean(0))))
        return
    for name in sys.argv[2:]:
        ids, p = load_cv(name)
        y = np.array([rows[i]["y"] for i in ids])
        table(y, p, f"== {name} (dev, {len(ids)} вырезок, 5 фолдов по площадкам)")


if __name__ == "__main__":
    main()
