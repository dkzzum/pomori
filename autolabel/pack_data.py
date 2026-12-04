import json
import os
import tarfile

from common import IMAGES, LABELS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    """Собрать runs/data.tar для тома Modal: фото, разметка, карты фона и meta.json (после clean_labels.py)."""
    run = os.path.join(ROOT, "runs")
    with open(os.path.join(run, "cache", "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    out = os.path.join(run, "data.tar")
    with tarfile.open(out, "w") as t:
        t.add(os.path.join(run, "cache", "meta.json"), "meta.json")
        for m in meta:
            t.add(os.path.join(IMAGES, m["file"]), f"photos/{m['file']}")
            t.add(os.path.join(LABELS, m["stem"] + ".txt"), f"labels_pre/{m['stem']}.txt")
            t.add(os.path.join(run, "scene", f"{m['i']}.png"), f"scene/{m['i']}.png")
    print(out, f"{os.path.getsize(out) / 1e6:.0f} МБ")


if __name__ == "__main__":
    main()
