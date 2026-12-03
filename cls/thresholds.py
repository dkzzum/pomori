"""Пороги по каждому дефекту на отложенных площадках dev и проверка итоговых моделей на test.

    .venv/bin/python thresholds.py --single dinov2_b_ld:f_dinov2_b --ensemble dinov2_b_ld:f_dinov2_b dinov2_b_ld_s1:f_dinov2_b_s1 dinov2_breg_ld:f_dinov2_breg

Пара «A:B»: A — запуск с 5 фолдами (по нему выбирается порог), B — та же модель, обученная на всём dev (она идёт в работу
и проверяется на test). Результат — models/cls.json.
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score

from metrics import HEADS, HERE, SHORT, at_thr, index, load_cv


def pick(y, p, kind):
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    prec, rec = tp / (np.arange(len(y)) + 1), tp / max(1, y.sum())
    bal = int(np.argmax(2 * prec * rec / (prec + rec + 1e-9)))  # balanced: наибольший F1
    if kind == "precision":  # наибольшая полнота при точности не ниже 0,90; порог не ниже, чем у balanced
        ok = np.where(prec >= 0.90)[0]
        k = min(bal, int(ok[np.argmax(rec[ok])]) if len(ok) else int(np.argmax(prec)))
    elif kind == "recall":  # наибольшая точность при полноте не ниже 0,90; порог не выше, чем у balanced
        ok = np.where(rec >= 0.90)[0]
        k = max(bal, int(ok[np.argmax(prec[ok])]))
    else:
        k = bal
    return round(float(p[order][k]), 2)


def load_test(names):
    parts = [np.load(os.path.join(HERE, "runs", n, "test.npz"), allow_pickle=True) for n in names]
    assert all(list(p["ids"]) == list(parts[0]["ids"]) for p in parts)
    return list(parts[0]["ids"]), np.mean([p["test"] for p in parts], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", required=True)
    ap.add_argument("--ensemble", nargs="+", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "models", "cls.json"))
    args = ap.parse_args()
    rows = index()
    cfg = {"heads": HEADS, "thresholds": {}, "test_metrics": {}}
    for mode, pairs in (("single", [args.single]), ("ensemble", args.ensemble)):
        cv_names, final_names = zip(*(p.split(":") for p in pairs))
        ids, p = load_cv("+".join(cv_names))
        y = np.array([rows[i]["y"] for i in ids])
        tids, tp = load_test(final_names)
        ty = np.array([rows[i]["y"] for i in tids])
        cfg[mode] = [f + ".pt" for f in final_names]
        cfg["thresholds"][mode], cfg["test_metrics"][mode] = {}, {}
        print(f"== {mode}: {', '.join(final_names)} | test: {len(tids)} вырезок, {len({rows[i]['site'] for i in tids})} площадок")
        print(f"  {'':<14}{'примеров':>9}{'AP':>7} |" + "".join(f"{k:>24}" for k in ("balanced", "precision", "recall")))
        for j, h in enumerate(HEADS):
            line, cfg["thresholds"][mode][h], cfg["test_metrics"][mode][h] = "", {}, {"n": int(ty[:, j].sum())}
            for kind in ("balanced", "precision", "recall"):
                thr = pick(y[:, j], p[:, j], kind)
                pr, rc = at_thr(ty[:, j], tp[:, j], thr)
                cfg["thresholds"][mode][h][kind] = thr
                cfg["test_metrics"][mode][h][kind] = [round(pr, 3), round(rc, 3)]
                line += f"   порог {thr:.2f}: {pr:.2f} / {rc:.2f}"
            print(f"  {SHORT[j]:<14}{int(ty[:, j].sum()):>9}{average_precision_score(ty[:, j], tp[:, j]):>7.3f} |{line}")
    os.makedirs(os.path.dirname(args.config), exist_ok=True)
    with open(args.config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    print("в столбцах: точность / полнота на test; записано:", args.config)


if __name__ == "__main__":
    main()
