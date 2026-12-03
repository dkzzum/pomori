"""Сводка запусков на отложенных площадках (AP по каждому дефекту) и разница с интервалом по площадкам.

    .venv/bin/python compare.py базовый другой1 другой2+другой3 ...
"""
import sys

import numpy as np
from sklearn.metrics import average_precision_score

from metrics import SHORT, index, load_cv


def mean_ap(y, p, heads=range(5)):
    return np.mean([average_precision_score(y[:, j], p[:, j]) for j in heads if 0 < y[:, j].sum() < len(y)])


def main(names):
    rows = index()
    ids, base = load_cv(names[0])
    y = np.array([rows[i]["y"] for i in ids])
    sites = np.array([rows[i]["site"] for i in ids])
    uniq = sorted(set(sites))
    by = {s: np.where(sites == s)[0] for s in uniq}
    rng = np.random.default_rng(0)
    picks = [np.concatenate([by[s] for s in rng.choice(uniq, len(uniq))]) for _ in range(300)]
    print(f"{'запуск':<44}" + "".join(f"{s:>13}" for s in SHORT) + "   среднее  разница с первым (90% интервал)")
    for n in names:
        ids2, p = load_cv(n)
        assert ids2 == ids
        ap = [average_precision_score(y[:, j], p[:, j]) for j in range(6)]
        d = [mean_ap(y[k], p[k]) - mean_ap(y[k], base[k]) for k in picks]
        tail = "" if n == names[0] else f"  {np.mean(ap[:5]) - mean_ap(y, base):+.3f} [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]"
        print(f"{n:<44}" + "".join(f"{a:>13.3f}" for a in ap) + f"{np.mean(ap[:5]):>10.3f}" + tail)


if __name__ == "__main__":
    main(sys.argv[1:])
