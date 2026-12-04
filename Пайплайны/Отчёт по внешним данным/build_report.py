"""Графики отчёта о внешних данных: только по сохранённым прогнозам, журналам и скачанным архивам. Без обучения и распознавания.

    uv run --no-project --python 3.12 --with-requirements requirements.txt -- python build_report.py
"""
import csv
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, precision_recall_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "runs"
CMP = ROOT / "Пайплайны" / "Сравнение моделей"
OPEN = ROOT / "Датасеты" / "Открытые наборы"
FIG = HERE / "рисунки"
THRS = [round(0.05 * k, 2) for k in range(2, 17)]
HEADS = ["bolt_corrosion", "nut_corrosion", "missing_lock_nut", "loose_bolt", "insufficient_threads"]
HEAD_RU = ["Коррозия болта", "Коррозия гайки", "Нет контргайки", "Болт ослаблен", "Мало резьбы"]
COLORS = ("#126b70", "#cc603a", "#675aa6", "#2983b6", "#8b6d29", "#368c55", "#b04a7a", "#6b7a88")
BASE_COLOR, EXT_COLOR = "#6b7a88", "#cc603a"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b2bdc5", "axes.labelcolor": "#364657",
    "axes.titlecolor": "#152b3b", "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#dce4e8", "grid.linewidth": 0.65, "text.color": "#152b3b", "xtick.color": "#364657",
    "ytick.color": "#364657", "axes.prop_cycle": plt.cycler(color=COLORS), "font.size": 10, "pdf.fonttype": 42,
})

SEG1536 = [("nov30_mit1536_control", "Без внешних данных"), ("dec03_mit1536_dacl30", "dacl10k, все, 30%"),
           ("dec03_mit1536_daclmetal30", "dacl10k, металл, 30%"), ("dec03_mit1536_dacl15", "dacl10k, все, 15%"),
           ("dec03_mit1536_siftspall30", "SIFT-Bolt, отслоение, 30%"), ("dec03_mit1536_sift30", "SIFT-Bolt, всё, 30%"),
           ("dec03_mit1536_mav15", "MaVeCoDD, 15%")]
SEG3072 = [("final_cv", "B2, без внешних", "seed 0"), ("dec03_mit3072_base_s1", "B2, без внешних", "seed 1"),
           ("dec03_mit3072_all30", "B2, все наборы", "seed 0"), ("dec03_mit3072_all30_s1", "B2, все наборы", "seed 1"),
           ("dec03_mit3072_dacl30", "B2, dacl10k", "seed 0"), ("dec03_mit3072_spall30", "B2, SIFT отслоение", "seed 0"),
           ("dec03_mitb4_3072", "B4, без внешних", "seed 0"), ("dec03_mitb4_3072_all30", "B4, все наборы", "seed 0")]
CLS_GROUPS = [("Base 224", ["nov30_base_long", "dec03_base_long_s1", "dec03_base_long_s2"], False),
              ("Base 224\n+ SDNET 10%", ["dec03_base_sdnet10", "dec03_base_sdnet10_s1", "dec03_base_sdnet10_s2"], True),
              ("Base 224\n+ SDNET 20%", ["dec03_base_sdnet20"], True),
              ("Large 224", ["dinov2_l_ld", "dec03_large_s1"], False),
              ("Large 224\n+ SDNET 10%", ["dec03_large_sdnet10", "dec03_large_sdnet10_s1"], True),
              ("Base 336", ["dec03_base336"], False), ("Base 336\n+ SDNET 10%", ["dec03_base336_sdnet10"], True)]


def save(fig, name, pdf):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def seg_counts(name):
    with np.load(RUNS / "exp" / f"counts_{name}.npz") as d:
        return d["post"]


def iou(c):
    return c[0] / max(1, c[0] + c[1] + c[2])


def boot_diff(a, b, sites, n=2000):
    """90% интервал разницы IoU a−b по площадкам (как exp_eval.py: порог каждого варианта — по максимуму Dice)."""
    pick = [int(np.argmax([2 * x[j, 0] / max(1, 2 * x[j, 0] + x[j, 1] + x[j, 2]) for j in range(len(THRS))])) for x in (a.sum(0), b.sum(0))]
    a, b = a[:, pick[0]], b[:, pick[1]]
    idx = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        sel = np.concatenate([idx[i] for i in rng.integers(len(idx), size=len(idx))])
        d.append(iou(a[sel].sum(0)) - iou(b[sel].sum(0)))
    return iou(a.sum(0)) - iou(b.sum(0)), *np.percentile(d, [5, 95])


def overlay(img, mask, ignore=None):
    out = img.copy()
    for m, color in ((mask, (255, 0, 200)), (ignore, (255, 210, 0))):
        if m is not None and m.any():
            out[m] = (0.45 * out[m] + 0.55 * np.array(color)).astype(np.uint8)
    return out


def tile(img, size=260):
    h, w = img.shape[:2]
    k = size / max(h, w)
    img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 245, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


def samples():
    rng = np.random.default_rng(7)
    rows = []
    photos, labels = ROOT / "Датасеты" / "сегментация" / "Фото для сегментации", ROOT / "Датасеты" / "сегментация" / "labels_pre"
    ours = []
    for p in sorted(photos.glob("*.jpg")):
        lab = labels / f"{p.stem}.txt"
        if lab.exists() and len(lab.read_text().split("\n")) >= 4:
            ours.append((p, lab))
    for p, lab in [ours[i] for i in rng.choice(len(ours), 4, replace=False)]:
        img = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        img = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)
        m = np.zeros(img.shape[:2], np.uint8)
        for r in (line.split() for line in lab.read_text().splitlines()):
            if len(r) >= 7:
                cv2.fillPoly(m, [np.round(np.array(r[1:], float).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32)], 1)
        rows.append(("Наши опоры (эталон)", overlay(img, m == 1)))
    with tarfile.open(OPEN / "dacl10k_rust" / "ext_dacl.tar") as t:
        metal = t.extractfile("ext_dacl/rust_metal.txt").read().decode().split()
        allr = t.extractfile("ext_dacl/rust.txt").read().decode().split()
        for n in list(rng.choice(metal, 2, replace=False)) + list(rng.choice(allr, 2, replace=False)):
            img = cv2.imdecode(np.frombuffer(t.extractfile(f"ext_dacl/{n}.jpg").read(), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            m = cv2.imdecode(np.frombuffer(t.extractfile(f"ext_dacl/{n}.png").read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            rows.append(("dacl10k, Rust", overlay(img, m == 1, m == 255)))
    z = zipfile.ZipFile(OPEN / "SIFT-Bolt" / "surface_defects.zip")
    names = set(z.namelist())
    value = {"0": 1, "1": 255, "2": 1}
    for prefix in ("corrosion_", "corrosion_", "spalling_", "spalling_"):
        cand = sorted(n for n in names if n.endswith(".jpg") and "/images-all/" in "/" + n and n.rsplit("/", 1)[-1].startswith(prefix))
        n = cand[int(rng.integers(len(cand)))]
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        img = cv2.resize(img, (img.shape[1] * 600 // max(img.shape[:2]), img.shape[0] * 600 // max(img.shape[:2])))
        m = np.zeros(img.shape[:2], np.uint8)
        lab = n.replace("images-all", "labels-all")[:-4] + ".txt"
        polys = [v for v in (line.split() for line in z.read(lab).decode().splitlines()) if len(v) >= 7] if lab in names else []
        for val in (255, 1):
            r = [np.round(np.array(v[1:], float).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32) for v in polys if value.get(v[0]) == val]
            if r:
                cv2.fillPoly(m, r, val)
        rows.append(("SIFT-Bolt, " + ("коррозия" if prefix == "corrosion_" else "отслоение"), overlay(img, m == 1, m == 255)))
    raws = sorted((OPEN / "MaVeCoDD").glob("*/raw/*.jpg"))
    for p in [raws[i] for i in rng.choice(len(raws), 4, replace=False)]:
        lab = p.parent.parent / "labeled" / f"{p.stem}_label.jpg"
        img, lb = cv2.imread(str(p))[..., ::-1], cv2.imread(str(lab))
        img = cv2.resize(img, (img.shape[1] * 600 // max(img.shape[:2]), img.shape[0] * 600 // max(img.shape[:2])))
        lb = cv2.resize(lb, (img.shape[1], img.shape[0]))
        rows.append(("MaVeCoDD", overlay(img, lb.max(2) > 30)))
    z = zipfile.ZipFile(OPEN / "SDNET2025" / "Dataset.zip")
    base = "Dataset/Defected/Annotated Loosen bolt & nuts/"
    boxes = list(csv.DictReader(io.TextIOWrapper(z.open(base + "Annotated File/Loosen.csv"), encoding="utf-8")))
    for r in [boxes[i] for i in rng.choice(len(boxes), 4, replace=False)]:
        img = np.array(Image.open(io.BytesIO(z.read(base + "Resized images 640-640/" + r["image_name"]))).convert("RGB"))
        x, y, w, h = (float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height"))
        crop = img[max(0, int(y - 0.25 * h)):int(y + 1.25 * h) + 1, max(0, int(x - 0.25 * w)):int(x + 1.25 * w) + 1]
        rows.append(("SDNET 2025, «ослаблен»", crop))
    return rows


def fig_datasets(pdf):
    rows = samples()
    groups = list(dict.fromkeys(t.split(",")[0] for t, _ in rows))
    fig, axes = plt.subplots(len(groups), 4, figsize=(12, 2.9 * len(groups)))
    for r, g in enumerate(groups):
        items = [x for x in rows if x[0].split(",")[0] == g]
        for c in range(4):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(items):
                ax.imshow(tile(items[c][1]))
                ax.set_title(items[c][0], fontsize=9, loc="left")
    fig.suptitle("Рис. 1. Наши данные и внешние наборы: как размечен дефект", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, "Пурпурный — дефект (метка 1), жёлтый — не учитывается в обучении (255). У нас размечены отдельные пятна "
             "коррозии и ЛКП; в SIFT-Bolt и dacl10k часто обведены целые элементы или подтёки на бетоне.", fontsize=9, color="#526578")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save(fig, "01_датасеты", pdf)


def fig_seg1536(pdf, meta_sites):
    summary = json.loads((CMP / "external_seg.json").read_text(encoding="utf-8"))
    base = seg_counts("nov30_mit1536_control")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    labels = [l for _, l in SEG1536]
    vals = [summary[n]["iou"] for n, _ in SEG1536]
    bars = a1.barh(labels[::-1], vals[::-1], color=[BASE_COLOR if i == len(vals) - 1 else EXT_COLOR for i in range(len(vals))])
    a1.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    a1.axvline(vals[0], color=BASE_COLOR, ls="--", lw=1)
    a1.set_xlim(0.5, 0.6)
    a1.set_xlabel("IoU на 298 наших фото (OOF, порог по остальным фолдам)")
    a1.set_title("MiT-B2, 1536 px: IoU")
    for i, (n, lab) in enumerate(SEG1536[1:]):
        d, lo, hi = boot_diff(seg_counts(n), base, meta_sites)
        a2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=EXT_COLOR, capsize=4)
    a2.axvline(0, color=BASE_COLOR, lw=1)
    a2.set_yticks(range(len(SEG1536) - 1), [l for _, l in SEG1536[1:]])
    a2.invert_yaxis()
    a2.set_xlabel("Разница IoU с моделью без внешних данных")
    a2.set_title("Разница и 90% интервал (бутстреп по площадкам)")
    fig.suptitle("Рис. 2. Сегментация 1536 px: внешние данные не помогают", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "02_сегментация_1536", pdf)


def fig_seg_threshold(pdf):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for k, (n, lab) in enumerate(SEG1536):
        c = seg_counts(n).sum(0)
        a1.plot(THRS, [iou(c[j]) for j in range(len(THRS))], lw=2.4 if k == 0 else 1.4, color=BASE_COLOR if k == 0 else COLORS[k], label=lab)
    a1.set_title("1536 px: IoU в зависимости от порога")
    a1.set_xlabel("Порог вероятности")
    a1.set_ylabel("IoU")
    a1.legend(frameon=False, fontsize=8)
    group_color = {g: COLORS[k] for k, g in enumerate(dict.fromkeys(g for _, g, _ in SEG3072))}
    for n, lab, seed in SEG3072:
        c = seg_counts(n).sum(0)
        a2.plot(THRS, [iou(c[j]) for j in range(len(THRS))], lw=1.6, ls="-" if seed == "seed 0" else "--", color=group_color[lab], label=f"{lab}, {seed}")
    a2.set_title("3072 px: цвет — вариант, пунктир — повтор с seed 1")
    a2.set_xlabel("Порог вероятности")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle("Рис. 3. Кривые по порогу: на 1536 px внешние данные хуже на всех порогах, на 3072 px — в пределах разброса seed", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "03_сегментация_порог", pdf)


def fig_seg3072(pdf):
    s = json.loads((CMP / "bigger_seg.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    groups = list(dict.fromkeys(g for _, g, _ in SEG3072))
    for i, g in enumerate(groups):
        pts = [(s[n]["iou"], seed) for n, gg, seed in SEG3072 if gg == g]
        ext = "без внешних" not in g
        for v, seed in pts:
            a1.scatter(v, i, s=70, marker="o" if seed == "seed 0" else "s", color=EXT_COLOR if ext else BASE_COLOR, zorder=3)
        if len(pts) > 1:
            m = np.mean([v for v, _ in pts])
            a1.plot([min(v for v, _ in pts), max(v for v, _ in pts)], [i, i], color="#b2bdc5", lw=3, zorder=2)
            a1.scatter(m, i, marker="|", s=400, color="#152b3b", zorder=4)
    a1.set_yticks(range(len(groups)), groups)
    a1.invert_yaxis()
    a1.set_xlabel("IoU (OOF, 298 фото)")
    a1.set_title("Каждый запуск — точка: ● seed 0, ■ seed 1, | среднее", fontsize=10)
    folds = [("final_cv", "B2 без внешних, seed 0"), ("dec03_mit3072_base_s1", "B2 без внешних, seed 1"),
             ("dec03_mit3072_all30", "B2 все наборы, seed 0"), ("dec03_mit3072_all30_s1", "B2 все наборы, seed 1")]
    for k, (n, lab) in enumerate(folds):
        a2.plot(range(4), s[n]["per_fold_iou_at_deployment_threshold"], marker="o", ls="-" if "seed 0" in lab else "--",
                color=BASE_COLOR if "без" in lab else EXT_COLOR, alpha=1 if "seed 0" in lab else 0.7, label=lab)
    a2.set_xticks(range(4), [f"фолд {i}" for i in range(4)])
    a2.set_ylabel("IoU фолда")
    a2.set_title("По фолдам: seed меняет IoU не меньше, чем данные", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle("Рис. 4. 3072 px и MiT-B4: прирост первого запуска оказался шумом между seed", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "04_сегментация_3072_seed", pdf)


def cls_summary():
    d = {}
    for f in ("sdnet_cls.json", "bigger_cls.json"):
        d.update(json.loads((CMP / f).read_text(encoding="utf-8")))
    return d


def fig_cls_seeds(pdf, d):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, title in ((axes[0], "macro_f1", "Средний F1 пяти дефектов"), (axes[1], "macro_ap", "Средний AP пяти дефектов")):
        for i, (g, names, ext) in enumerate(CLS_GROUPS):
            v = [d[n][key] for n in names]
            ax.scatter([i] * len(v), v, s=60, color=EXT_COLOR if ext else BASE_COLOR, zorder=3)
            if len(v) > 1:
                ax.plot([i, i], [min(v), max(v)], color="#b2bdc5", lw=3, zorder=2)
                ax.scatter(i, np.mean(v), marker="_", s=500, color="#152b3b", zorder=4)
        ax.set_xticks(range(len(CLS_GROUPS)), [g for g, _, _ in CLS_GROUPS], fontsize=8)
        ax.set_title(title)
    fig.suptitle("Рис. 5. Классификация: разброс между seed (серая черта) больше эффекта SDNET", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.text(0.01, 0.005, "Точка — запуск (5 фолдов по площадкам на 1500 вырезках dev), черта — среднее. Серым — без внешних данных, "
             "оранжевым — с вырезками SDNET 2025.", fontsize=9, color="#526578")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "05_классификация_seed", pdf)


def fig_cls_heads(pdf, d):
    groups = [g for g in CLS_GROUPS if len(g[1]) > 1]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    w = 0.8 / len(groups)
    for k, (g, names, ext) in enumerate(groups):
        vals = [np.mean([d[n]["per_head"][h]["ap"] for n in names]) for h in HEADS]
        bars = ax.bar(np.arange(len(HEADS)) + (k - (len(groups) - 1) / 2) * w, vals, w * 0.95, label=g.replace("\n", " "),
                      color=COLORS[k], alpha=1 if ext else 0.75, hatch="//" if ext else None, edgecolor="white")
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(range(len(HEADS)), HEAD_RU)
    ax.set_ylim(0.7, 0.97)
    ax.set_ylabel("AP, среднее по seed")
    ax.legend(frameon=False, fontsize=8, ncols=4)
    ax.set_title("AP по признакам: «Болт ослаблен» с SDNET не вырос ни у Base, ни у Large")
    fig.suptitle("Рис. 6. Классификация по признакам", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "06_классификация_признаки", pdf)


def fig_cls_loose(pdf):
    with open(ROOT / "cls" / "data" / "index.csv", encoding="utf-8-sig") as f:
        y = {r["file"]: int(r["loose_bolt"]) for r in csv.DictReader(f, delimiter=";")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (title, pairs) in zip(axes, (("DINOv2 Base 224", [("nov30_base_long", 0), ("dec03_base_long_s1", 1), ("dec03_base_sdnet10", 0), ("dec03_base_sdnet10_s1", 1)]),
                                         ("DINOv2 Large 224", [("dinov2_l_ld", 0), ("dec03_large_s1", 1), ("dec03_large_sdnet10", 0), ("dec03_large_sdnet10_s1", 1)]))):
        for n, seed in pairs:
            with np.load(ROOT / "cls" / "runs" / n / "oof.npz", allow_pickle=True) as d:
                ids, p = list(d["ids"]), d["oof"][:, 3]
            t = np.array([y[i] for i in ids])
            pr, rc, _ = precision_recall_curve(t, p)
            ext = "sdnet" in n
            ax.plot(rc, pr, color=EXT_COLOR if ext else BASE_COLOR, ls="-" if seed == 0 else "--",
                    label=f"{'+ SDNET 10%' if ext else 'без внешних'}, seed {seed}: AP {average_precision_score(t, p):.3f}")
        ax.set_xlabel("Полнота")
        ax.set_ylabel("Точность")
        ax.set_title(f"{title}: «Болт ослаблен», 35 примеров в dev")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Рис. 7. PR-кривые признака, ради которого добавлялся SDNET", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "07_классификация_ослаблен", pdf)


def loss_curve(path, pattern):
    by = defaultdict(list)
    for line in path.read_bytes().decode("utf-8", "replace").replace("\x00", "").splitlines():
        m = re.search(pattern, line)
        if m:
            by[int(m.group(1))].append(float(m.group(2)))
    e = sorted(by)
    return e, [np.median(by[k]) for k in e]


def fig_loss(pdf):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    for k, (n, lab) in enumerate([("nov30_mit1536_control", "без внешних"), ("dec03_mit1536_dacl30", "dacl10k 30%"),
                                  ("dec03_mit1536_siftspall30", "SIFT отслоение 30%"), ("dec03_mit1536_mav15", "MaVeCoDD 15%")]):
        e, v = loss_curve(RUNS / "exp" / f"{n}.log", r"epoch (\d+)/30 loss ([\d.]+)")
        a1.plot(e, v, color=BASE_COLOR if k == 0 else COLORS[k], lw=2.2 if k == 0 else 1.4, label=lab)
    a1.set_title("Сегментация 1536 px: train loss (медиана по фолдам)")
    a1.set_xlabel("Эпоха")
    a1.set_ylabel("BCE + Dice")
    a1.legend(frameon=False, fontsize=8)
    for k, (n, lab) in enumerate([("nov30_base_long", "Base без внешних"), ("dec03_base_sdnet10", "Base + SDNET 10%"),
                                  ("dinov2_l_ld", "Large без внешних"), ("dec03_large_sdnet10", "Large + SDNET 10%")]):
        e, v = loss_curve(ROOT / "cls" / "runs" / f"{n}.log", r"epoch (\d+)/\d+ loss ([\d.]+)")
        a2.plot(e, v, color=COLORS[k], ls="--" if "SDNET" in lab else "-", label=lab)
    a2.set_title("Классификация: train loss (медиана по 5 фолдам)")
    a2.set_xlabel("Эпоха")
    a2.set_ylabel("взвешенная BCE")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle("Рис. 8. Обучение сходится одинаково; loss на обучении не говорит о качестве на наших площадках",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "08_обучение_loss", pdf)


def fig_costs(pdf):
    stages = [("dacl10k\n1536 px", 2.49), ("SIFT-Bolt,\nMaVeCoDD, SDNET", 3.50), ("Крупнее модели\nи разрешение", 9.57)]
    led = defaultdict(float)
    for line in (RUNS / "exp" / "ledger.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"].startswith("dec03"):
            led["Сегментация 1536" if "1536" in r["name"] else "Сегментация 3072 / B4"] += r["usd"]
    for line in (ROOT / "cls" / "runs" / "ledger.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["at"].startswith("2026-12-03"):
            led["Классификация Large / 336" if ("large" in r["name"] or "336" in r["name"]) else "Классификация Base 224 и сборка"] += r["usd_est"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    bars = a1.bar([s for s, _ in stages], [v for _, v in stages], color=COLORS[:3])
    a1.bar_label(bars, labels=[f"\\${v:.2f}" for _, v in stages], padding=3)
    a1.set_ylabel("\\$ по счётчику Modal")
    a1.set_title(f"По этапам: всего \\${sum(v for _, v in stages):.2f} (к оплате \\$0, кредиты)")
    keys = sorted(led, key=led.get, reverse=True)
    bars = a2.barh(keys[::-1], [led[k] for k in keys[::-1]], color="#2983b6")
    a2.bar_label(bars, labels=[f"\\${led[k]:.2f}" for k in keys[::-1]], padding=3)
    a2.set_title("По задачам: оценки журналов (без запуска контейнеров)")
    fig.suptitle("Рис. 9. Расходы 03.12.2026", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "09_расходы", pdf)


def main():
    FIG.mkdir(exist_ok=True)
    meta = json.loads((RUNS / "cache" / "meta.json").read_text(encoding="utf-8"))
    sites = np.array([m["site"] for m in meta])
    d = cls_summary()
    with PdfPages(HERE / "отчёт_графики.pdf") as pdf:
        fig_datasets(pdf)
        fig_seg1536(pdf, sites)
        fig_seg_threshold(pdf)
        fig_seg3072(pdf)
        fig_cls_seeds(pdf, d)
        fig_cls_heads(pdf, d)
        fig_cls_loose(pdf)
        fig_loss(pdf)
        fig_costs(pdf)
    print("готово:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
