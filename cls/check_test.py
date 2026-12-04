"""Проверка кода распознавания на тесте: python check_test.py [ensemble|single] [profile]. Только распознавание."""
import json
import os
import sys

import numpy as np
from PIL import Image

from classify import Classifier
from metrics import HERE, SHORT, at_thr, index

mode, profile = (sys.argv + ["ensemble", "balanced"])[1:3]
cfg = json.load(open(os.path.join(HERE, "models", "cls.json"), encoding="utf-8"))
clf = Classifier(cfg, mode, profile)
rows = [r for r in index().values() if r["part"] == "test"]
P = []
for k in range(0, len(rows), 16):
    p, _ = clf([Image.open(os.path.join(HERE, "data", "img", r["file"])).convert("RGB") for r in rows[k:k + 16]])
    P.append(p)
P, y, thr = np.concatenate(P), np.array([r["y"] for r in rows]), clf.thresholds
print(f"{mode} {profile}: {len(rows)} вырезок; точность / полнота (в скобках — записано в cls.json)")
for j, h in enumerate(cfg["heads"]):
    pr, rc = at_thr(y[:, j], P[:, j], thr[j])
    print(f"  {SHORT[j]:<14} порог {thr[j]:.2f}: {pr:.3f} / {rc:.3f}   ({cfg['test_metrics'][mode][h][profile]})")
