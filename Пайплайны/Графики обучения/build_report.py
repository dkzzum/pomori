"""Build training reports from saved logs and predictions. No inference, training or network calls."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bolts"))

from evalutil import pr_curve as box_pr_curve
from pr import combine as combine_boxes

COLORS = ("#126b70", "#cc603a", "#675aa6", "#2983b6", "#8b6d29", "#368c55")
MODES = ("single", "ensemble")
MODE_NAME = {"single": "Одна модель", "ensemble": "Ансамбль"}
PROFILES = ("balanced", "precision", "recall")
HEAD_LABELS = ("Коррозия болта", "Коррозия гайки", "Нет контргайки", "Болт ослаблен", "Мало резьбы", "Любой дефект")
EPOCH_LOG = re.compile(r"epoch (\d+)/(\d+) loss ([\d.eE+-]+) (\d+)s")

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b2bdc5",
    "axes.labelcolor": "#364657", "axes.titlecolor": "#152b3b", "axes.titleweight": "bold",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dce4e8", "grid.linewidth": 0.65,
    "text.color": "#152b3b", "xtick.color": "#364657", "ytick.color": "#364657",
    "axes.prop_cycle": plt.cycler(color=COLORS), "font.size": 10, "pdf.fonttype": 42,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def page(title, nrows=2, ncols=2, size=(13, 8), note=""):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    fig.suptitle(title, fontsize=18, fontweight="bold", x=0.04, y=0.978, ha="left")
    if note:
        fig.text(0.04, 0.021, note, fontsize=9, color="#526578")
    return fig, axes


def save(pdf, fig, preview=None):
    fig.tight_layout(rect=(0.03, 0.058, 0.98, 0.929), h_pad=1.65, w_pad=1.65)
    pdf.savefig(fig)
    if preview:
        fig.savefig(preview, dpi=145)
    plt.close(fig)


def lines(ax, title, curves, xlabel="Эпоха", ylabel="", unit=False, legend=True):
    for label, x, y in curves:
        if len(x):
            ax.plot(x, y, label=label, linewidth=1.65, marker="o" if len(x) == 1 else None, markersize=4)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if xlabel == "Эпоха":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if unit:
        ax.set_ylim(0, 1.04)
    if legend and ax.get_lines():
        ax.legend(loc="best", frameon=False, fontsize=8)


def bars(ax, title, labels, series, unit=True):
    width = 0.76 / len(series)
    pos = np.arange(len(labels))
    for k, (name, values) in enumerate(series):
        ax.barh(pos + (k - (len(series) - 1) / 2) * width, values, height=width, label=name)
    ax.set(title=title, yticks=pos, yticklabels=labels)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    if unit:
        ax.set_xlim(0, 1.04)
    if len(series) == 1:
        ax.bar_label(ax.containers[0], fmt="%.3f" if unit else "%.1f", padding=3, fontsize=8)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=len(series), frameon=False, fontsize=8)


def heatmap(ax, title, data, row_labels, col_labels, vmin=0, vmax=1, fmt=".2f"):
    a = np.asarray(data)
    ax.imshow(np.ma.masked_invalid(a), cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set(title=title, xticks=range(len(col_labels)), xticklabels=col_labels,
           yticks=range(len(row_labels)), yticklabels=row_labels)
    ax.grid(False)
    ax.tick_params(length=0, labelsize=8)
    for (i, j), v in np.ndenumerate(a):
        ax.text(j, i, format(v, fmt) if np.isfinite(v) else "–", ha="center", va="center",
                fontsize=8, color="white" if v > vmin + 0.66 * (vmax - vmin) else "#152b3b")


def text_panel(ax, title, message):
    ax.set_axis_off()
    ax.text(0, 1, title, transform=ax.transAxes, va="top", fontsize=12, fontweight="bold")
    ax.text(0, 0.83, message, transform=ax.transAxes, va="top", fontsize=10, linespacing=1.55)


def log_epochs(path, mode):
    fold = "all" if mode != "seg_cloud" else "pooled"
    rows, endpoints = [], []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.match(r"fold=(\w+) train=", line) if mode == "seg_local" else (
            re.search(r" fold (\d+): train ", line) if mode == "cls" else None
        )
        if match:
            fold = match[1]
        if line.startswith("val@0.5 "):
            endpoints.append(dict(run=path.stem, fold=fold, threshold=0.5, **json.loads(line[8:])))
        # Concurrent Modal workers occasionally put two observations on one line.
        for m in EPOCH_LOG.finditer(line):
            rows.append(dict(
                run=path.stem, fold=fold, epoch=int(m[1]), planned_epochs=int(m[2]),
                train_loss=float(m[3]), seconds=int(m[4]), source=str(path.relative_to(ROOT)), line=lineno,
            ))
    return rows, endpoints


def epoch_panel(ax, rows, key, title, ylabel):
    by_fold = defaultdict(list)
    for r in rows:
        by_fold[r["fold"]].append(r)
    if "pooled" in by_fold:
        by_epoch = defaultdict(list)
        for r in by_fold["pooled"]:
            by_epoch[r["epoch"]].append(r[key])
        x = sorted(by_epoch)
        bands = np.array([(min(by_epoch[e]), np.median(by_epoch[e]), max(by_epoch[e])) for e in x])
        if max(len(v) for v in by_epoch.values()) > 1:
            ax.fill_between(x, bands[:, 0], bands[:, 2], color=COLORS[0], alpha=0.19)
            label = "Медиана; полоса min–max"
        else:
            label = "Журнал"
        traces = [(label, x, bands[:, 1])]
    else:
        traces = [(f"Фолд {f}" if f != "all" else "Вся обучающая часть",
                   [r["epoch"] for r in points], [r[key] for r in points])
                  for f, points in sorted(by_fold.items())]
    lines(ax, title, traces, ylabel=ylabel, legend=len(traces) > 1 or "pooled" in by_fold)


def epoch_pages(pdf, histories, note):
    runs = list(histories)
    for start in range(0, len(runs), 3):
        selected = runs[start:start + 3]
        fig, ax = page(f"История обучения • {start+1}–{start+len(selected)} из {len(runs)}",
                       len(selected), 2, size=(13, 2.75 * len(selected) + 1.35), note=note)
        for row, run in enumerate(selected):
            epoch_panel(ax[row, 0], histories[run], "train_loss", f"{run}  ·  train loss", "Loss")
            epoch_panel(ax[row, 1], histories[run], "seconds", f"{run}  ·  время на эпоху", "Секунды")
        save(pdf, fig)


def segmentation(out):
    base = ROOT / "runs"
    histories, endpoints = {}, []
    for path in [base / "train.log", base / "train_asis.log", *sorted((base / "exp").glob("*.log"))]:
        rows, end = log_epochs(path, "seg_local" if path.parent == base else "seg_cloud")
        if rows:
            histories[path.stem] = rows
        endpoints.extend(end)
    write_rows(out / "seg_epochs.csv", [r for rows in histories.values() for r in rows])
    write_rows(out / "seg_local_validation.csv", endpoints)

    meta = read_json(base / "cache/meta.json")
    sites = defaultdict(int)
    for item in meta:
        sites[item["site"]] += 1
    site_fold, loads = {}, [0] * 4
    for site, n in sorted(sites.items(), key=lambda kv: (-kv[1], kv[0])):
        j = int(np.argmin(loads))
        site_fold[site] = j
        loads[j] += n
    folds = np.array([site_fold[m["site"]] for m in meta])
    all_scores, summaries = [], []
    primary = {}
    suffixes = ("_mc2_scene_large", "_mc2_scene", "_mc_scene_large")
    for path in sorted((base / "exp").glob("counts_*.npz")):
        case = path.stem.removeprefix("counts_")
        extra = next((s for s in suffixes if case.endswith(s)), "")
        experiment = case.removesuffix(extra) if extra else case
        with np.load(path) as data:
            for kind in ("raw", "post"):
                counts = data[kind]
                assert len(counts) == len(meta), path
                thresholds = np.arange(2, 17) / 20
                for fold in ("all", *range(4)):
                    tp, fp, fn = (counts if fold == "all" else counts[folds == fold]).sum(axis=0).T
                    result = [dict(case=case, run=experiment, fold=fold, method=kind, threshold=t,
                                   tp=int(a), fp=int(b), fn=int(c), iou=a/max(1, a+b+c),
                                   dice=2*a/max(1, 2*a+b+c), precision=a/max(1, a+b), recall=a/max(1, a+c))
                              for t, a, b, c in zip(thresholds, tp, fp, fn)]
                    all_scores.extend(result)
                    if fold == "all" and kind == "post":
                        summaries.append(max(result, key=lambda r: r["dice"]))
                        if not extra:
                            primary[case] = result
    write_rows(out / "seg_thresholds.csv", all_scores)
    write_rows(out / "seg_summary.csv", summaries)

    focus = ("local", "base_a", "r2304", "r3072", "mitb2_r3072", "final_cv")
    best = sorted((r for r in summaries if r["case"] in primary), key=lambda r: -r["iou"])
    final = next(r for r in best if r["run"] == "final_cv")
    with PdfPages(out / "01_сегментация.pdf") as pdf:
        fig, ax = page("Сегментация  /  коррозия и повреждения ЛКП", size=(14, 9),
                       note="Сравнение моделей — OOF по площадкам, 298 фото; IoU после постобработки. "
                            "Сканирование порога не является историей по эпохам.")
        epoch_panel(ax[0, 0], histories["final"], "train_loss", "Итоговая MiT-B2  ·  train loss", "Loss")
        bars(ax[0, 1], "IoU по экспериментам", [r["run"] for r in best], [("IoU", [r["iou"] for r in best])])
        lines(ax[1, 0], "IoU в зависимости от порога",
              [(n, [r["threshold"] for r in primary[n]], [r["iou"] for r in primary[n]]) for n in focus],
              xlabel="Порог маски", ylabel="IoU")
        bars(ax[1, 1], f"Итоговый CV при пороге {final['threshold']:.2f}",
             ["IoU", "Dice", "Precision", "Recall"], [("OOF", [final[k] for k in ("iou", "dice", "precision", "recall")])])
        save(pdf, fig, out / "01_сегментация_обзор.png")

        fig, ax = page("Сегментация  /  подробности валидации", size=(14, 9),
                       note="Порог итоговой модели: 0,30. Метрики на другом эталоне разметки "
                            "нельзя напрямую сравнивать с основными.")
        labels = ("IoU", "Dice", "Precision", "Recall")
        final_grid = [r for r in all_scores if r["case"] == "final_cv" and r["fold"] == "all"]
        for a, kind in zip(ax[0], ("raw", "post")):
            grid = [r for r in final_grid if r["method"] == kind]
            lines(a, f"Итоговый CV: {'до' if kind == 'raw' else 'после'} постобработки",
                  [(m, [r["threshold"] for r in grid], [r[m.lower()] for r in grid]) for m in labels],
                  xlabel="Порог маски", unit=True)
        fold_iou = [[next(r["iou"] for r in all_scores if r["case"] == b["case"] and r["fold"] == f
                          and r["method"] == "post" and r["threshold"] == b["threshold"])
                     for f in range(4)] for b in best]
        heatmap(ax[1, 0], "IoU на четырёх фолдах (порог модели)", fold_iou,
                [r["run"] for r in best], ["Фолд 0", "Фолд 1", "Фолд 2", "Фолд 3"], 0.3, 0.75, ".3f")
        lines(ax[1, 1], "Precision–Recall итоговой маски",
              [(kind, [r["recall"] for r in final_grid if r["method"] == kind],
                [r["precision"] for r in final_grid if r["method"] == kind]) for kind in ("raw", "post")],
              xlabel="Recall", ylabel="Precision", unit=True)
        ax[1, 1].set_xlim(0, 1.04)
        save(pdf, fig)

        fig, ax = page("Сегментация  /  прежние оценки и дополнительные проверки", size=(14, 9),
                       note="Локальные прогоны и альтернативные эталоны показаны отдельно: разные маски, объёмы и постобработка.")
        for a, kind in zip(ax[0], ("train", "train_asis")):
            rows = [r for r in endpoints if r["run"] == kind]
            bars(a, f"{kind}: итог фолда, порог 0,50",
                 [f"Фолд {r['fold']}" for r in rows],
                 [(k, [r[k.lower()] for r in rows]) for k in labels])
        cases = [r for r in summaries if r["case"] not in primary]
        bars(ax[1, 0], "IoU: альтернативные маски/фильтры",
             [r["case"] for r in cases], [("IoU", [r["iou"] for r in cases])])
        old = [(p.stem.removeprefix("metrics_"), read_json(p)) for p in sorted(base.glob("metrics*.json"))]
        bars(ax[1, 1], "Прежние отчёты (до итоговой постобработки)",
             [f"{name} ({d['images']} фото)" for name, d in old],
             [("IoU модели", [d["model"]["iou"] for _, d in old]),
              ("IoU HSV", [d["hsv_rule"]["iou"] for _, d in old])])
        save(pdf, fig)
        epoch_pages(pdf, histories, "Modal: медиана и диапазон наблюдений одной эпохи, без восстановления номеров фолдов. "
                    "Локально: фолды известны.")
    return histories


def rf_history(path, run):
    by_epoch, lr = defaultdict(dict), []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            ep = int(r["epoch"]) + 1
            lr_keys = ("train/lr", "train/lr_min", "train/lr_max")
            vals = {k: float(v) for k, v in r.items() if v and k not in ("epoch", "step", *lr_keys)}
            if vals:
                by_epoch[ep].update(vals)
            if r.get("train/lr"):
                lr.append(dict(run=run, epoch=ep, step=int(r["step"]), **{k: float(r[k]) for k in lr_keys if r.get(k)}))
    return [dict(run=run, epoch=k, **v) for k, v in sorted(by_epoch.items())], lr


def det_points(gt, preds, threshold):
    scores, prec, rec, n = box_pr_curve(str(gt), preds)
    selected = int(np.searchsorted(-scores, -threshold, side="right"))
    tp = round(rec[selected - 1] * n) if selected else 0
    last_tie = np.r_[scores[:-1] != scores[1:], True] if len(scores) else np.array([], dtype=bool)
    return scores[last_tie], prec[last_tie], rec[last_tie], (tp, selected - tp, n - tp)


def detection(out, source):
    base = ROOT / "bolts"
    cfg = read_json(base / "models/bolts.json")
    results = {p.parent.name: read_json(p) for p in sorted((base / "runs").glob("*/result.json"))}
    histories, lrs, summary, coverage = {}, {}, [], {}
    for run, result in results.items():
        if "log" in result:
            histories[run] = [dict(run=run, **row) for row in result["log"]]
            coverage[run] = "result.json (D-FINE)"
        else:
            path = source / f"{run}_metrics.csv"
            histories[run], lrs[run] = rf_history(path, run)
            coverage[run] = f"исходные_метрики/{path.name}"
        for split in ("valid", "test"):
            if split not in result:
                continue
            d = result[split]
            pr = d["bolt_f1"]
            summary.append(dict(run=run, split=split, fit_s=result["fit_s"], gpu=result["gpu_type"],
                                bolt_mAP=d["bolt_mAP"], bolt_mAP50=d["bolt_mAP50"],
                                bolt_AP_small=d["bolt_AP_small"], bolt_AP_medium=d["bolt_AP_medium"],
                                bolt_AP_large=d["bolt_AP_large"], **pr))
    write_rows(out / "det_epochs.csv", [r for rows in histories.values() for r in rows])
    write_rows(out / "det_lr_steps.csv", [r for rows in lrs.values() for r in rows])
    write_rows(out / "det_summary.csv", summary)

    fnames = ("final_m1600", "l1280", "dfine_l1280")
    curves, profile_rows = {}, []
    for mode, names in zip(MODES, (fnames[:1], fnames)):
        gt = base / "data/test/_annotations.coco.json"
        preds = combine_boxes(names, "test", iou=cfg["wbf_iou"])
        for profile in PROFILES:
            thr = cfg["thresholds"][mode][profile]
            s, p, r, (tp, fp, fn) = det_points(gt, preds, thr)
            pr = tp / max(1, tp + fp)
            rc = tp / max(1, tp + fn)
            assert [round(pr, 3), round(rc, 3)] == cfg["test_metrics"][mode][profile], mode
            profile_rows.append(dict(mode=mode, profile=profile, threshold=thr, tp=tp, fp=fp, fn=fn,
                                     precision=pr, recall=rc, f1=2*pr*rc/max(1e-9, pr+rc)))
            if profile == "balanced":
                curves[mode] = (s, p, r, pr, rc)
    write_rows(out / "det_test_profiles.csv", profile_rows)

    valid = sorted((r for r in summary if r["split"] == "valid"), key=lambda r: -r["bolt_mAP"])
    balanced = [r for r in profile_rows if r["profile"] == "balanced"]
    with PdfPages(out / "02_детекция.pdf") as pdf:
        fig, ax = page("Детекция  /  болтовые соединения", size=(14, 9),
                       note="Тест: 181 фото, 15 площадок, IoU ≥ 0,50 для PR и F1. "
                            "★ final_m1600: его valid входил в обучение, а test — нет.")
        bars(ax[0, 0], "Сохранённые модели: AP по классу «болт»",
             [r["run"] + (" ★" if r["run"] == "final_m1600" else "") for r in valid],
             [(k, [r[key] for r in valid]) for k, key in (("AP50:95", "bolt_mAP"), ("AP50", "bolt_mAP50"))])
        a = ax[0, 1]
        lines(a, "Precision–Recall на тесте",
              [(MODE_NAME[m], r, p) for m, (_, p, r, _, _) in curves.items()],
              xlabel="Recall", ylabel="Precision", unit=True)
        for color, (_, _, _, p, r) in zip(COLORS, curves.values()):
            a.scatter(r, p, color=color, edgecolors="white", s=58, zorder=4)
        a.set_xlim(0, 1.04)
        bars(ax[1, 0], "Тест: рабочий порог balanced", [MODE_NAME[r["mode"]] for r in balanced],
             [(k, [r[k.lower()] for r in balanced]) for k in ("Precision", "Recall", "F1")])
        bars(ax[1, 1], "Тест: верные, лишние и пропущенные рамки", [MODE_NAME[r["mode"]] for r in balanced],
             [(k.upper(), [r[k] for r in balanced]) for k in ("tp", "fp", "fn")], unit=False)
        save(pdf, fig, out / "02_детекция_обзор.png")

        fig, ax = page("Детекция  /  пороги, профили и размер объектов", size=(14, 9),
                       note="PR и F1 по сохранённым рамкам теста. Метрики AP по размеру — valid, "
                            "только если класс и диапазон представлены.")
        lines(ax[0, 0], "F1 при изменении score",
              [(MODE_NAME[m], s[::-1], (2*p*r/np.maximum(1e-9, p+r))[::-1])
               for m, (s, p, r, _, _) in curves.items()], xlabel="Порог детектора", unit=True)
        for row, mode in enumerate(MODES):
            rows = [r for r in profile_rows if r["mode"] == mode]
            bars(ax[row, 1], f"{MODE_NAME[mode]}: тестовые профили", list(PROFILES),
                 [(k, [r[k.lower()] for r in rows]) for k in ("Precision", "Recall", "F1")])
        samples = [r for r in valid if r["run"] in ("m896", "m1280", "m1600", "l1280", "dfine_l1280")]
        heatmap(ax[1, 0], "AP50:95 по размеру рамки на valid",
                [[v if v >= 0 else np.nan for v in (r["bolt_AP_small"], r["bolt_AP_medium"], r["bolt_AP_large"])]
                 for r in samples], [r["run"] for r in samples], ["small", "medium", "large"], fmt=".3f")
        save(pdf, fig)

        for run, rows in histories.items():
            rf = run in lrs
            note = ("RF-DETR: CSV Lightning, val loss/mAP по эпохам. "
                    "F1/Precision/Recall — перебор порога на валидации." if rf else
                    "D-FINE: train loss, AP и время записаны. Validation loss и learning rate не записаны.")
            if run == "final_m1600":
                note = "Внимание: для final_m1600 часть valid также использовалась в обучении. Независимая оценка — на test."
            fig, ax = page(f"Детекция  /  {run}   ·   {len(rows)} эпох", 3, 2, size=(13, 10), note=note)

            def trace(key, label):
                vals = [(r["epoch"], r[key]) for r in rows if key in r and r[key] is not None]
                return label, [v[0] for v in vals], [v[1] for v in vals]

            if rf:
                lines(ax[0, 0], "Суммарный loss", [trace("train/loss", "Train"), trace("val/loss", "Validation")])
                lines(ax[0, 1], "Validation AP", [trace(k, label) for k, label in (
                    ("val/mAP_50_95", "mAP50:95"), ("val/mAP_50", "mAP50"), ("val/mAP_75", "mAP75"),
                    ("val/ema_mAP_50_95", "EMA mAP50:95"), ("val/AP/bolt", "AP50:95 болта"),
                    ("val/AP/missing_bolt", "AP50:95 отсутствия болта"))], unit=True)
                for row, split in enumerate(("train", "val"), 1):
                    lines(ax[row, 0], f"{split}: компоненты loss основной головы",
                          [trace(f"{split}/loss_{k}", label) for k, label in
                           (("ce", "Классы (CE)"), ("bbox", "Рамка (L1)"), ("giou", "Рамка (GIoU)"))])
                lines(ax[1, 1], "Validation F1, Precision, Recall",
                      [trace(f"val/{k}", k) for k in ("F1", "precision", "recall", "mAR")], unit=True)
                lr = lrs[run]
                lines(ax[2, 1], "Learning rate (записанные шаги)",
                      [(k, [r["step"] + 1 for r in lr if f"train/{k}" in r],
                        [r[f"train/{k}"] for r in lr if f"train/{k}" in r]) for k in ("lr", "lr_min", "lr_max")],
                      xlabel="Шаг оптимизатора")
                ax[2, 1].set_yscale("log")
            else:
                lines(ax[0, 0], "Train loss", [trace("loss", "Loss")])
                lines(ax[0, 1], "Validation AP по классу «болт»",
                      [trace("bolt_mAP", "AP50:95"), trace("bolt_mAP50", "AP50")], unit=True)
                best = results[run]["best"]
                ax[0, 1].axvline(best["epoch"], color="#8b6d29", ls="--", lw=1)
                lines(ax[1, 0], "Время эпохи (с валидацией)", [trace("s", "Секунды")], ylabel="Секунды")
                text_panel(ax[1, 1], "Выбранная эпоха", f"Эпоха {best['epoch']}: AP50:95 {best['bolt_mAP']:.3f}")
                ax[2, 0].set_axis_off()
                ax[2, 1].set_axis_off()
            save(pdf, fig)
    return {run: (len(rows), coverage[run]) for run, rows in histories.items()}


def cls_scores(path, key, index):
    with np.load(path) as d:
        ids = d["ids"].tolist()
        return ids, np.array([index[i] for i in ids]), d[key]


def classification(out):
    base = ROOT / "cls"
    cfg = read_json(base / "models/cls.json")
    histories = {}
    for path in sorted((base / "runs").glob("*.log")):
        rows, _ = log_epochs(path, "cls")
        if rows:
            histories[path.stem] = rows
    write_rows(out / "cls_epochs.csv", [r for rows in histories.values() for r in rows])

    with (base / "data/index.csv").open(encoding="utf-8-sig", newline="") as f:
        index = {}
        for r in csv.DictReader(f, delimiter=";"):
            labels = [int(r[k]) for k in cfg["heads"][:-1]]
            index[r["file"]] = labels + [int(any(labels))]
    summary, cv_aps = [], {}

    def score(run, split, y, p, enabled=range(6)):
        aps = np.full(6, np.nan)
        for j in enabled:
            aps[j] = average_precision_score(y[:, j], p[:, j])
            summary.append(dict(run=run, split=split, head=cfg["heads"][j], positives=int(y[:, j].sum()),
                                ap=aps[j], roc_auc=roc_auc_score(y[:, j], p[:, j])))
        return aps

    for path in sorted((base / "runs").glob("*/oof.npz")):
        run = path.parent.name
        _, y, pred = cls_scores(path, "oof", index)
        experiment = path.parent / "cfg.json"
        enabled = (read_json(experiment)["cfg"].get("heads") if experiment.exists() else None) or range(6)
        cv_aps[run] = score(run, "dev", y, pred, enabled)
    oof_l = cls_scores(base / "runs/dinov2_l_ld/oof.npz", "oof", index)
    oof_b = cls_scores(base / "runs/dinov2_b_ld/oof.npz", "oof", index)
    assert oof_l[0] == oof_b[0]
    cv_aps["Large + Base"] = score("Large + Base", "dev", oof_l[1], (oof_l[2] + oof_b[2]) / 2)
    with np.load(base / "runs/probe/probe.npz") as probe:
        mask = probe["is_dev"]
        probe_aps = {k: score(k, "dev_probe", probe["y"][mask], probe[k][mask])
                     for k in read_json(base / "runs/probe/probe.json") if k in probe}
    tests = {}
    for path in sorted((base / "runs").glob("*/test.npz")):
        tests[path.parent.name] = cls_scores(path, "test", index)
    for run, (_, y, pred) in tests.items():
        score(run, "test", y, pred)

    profile_rows, predictions = [], {}
    for mode in MODES:
        parts = [tests[Path(f).stem] for f in cfg[mode]]
        assert all(d[0] == parts[0][0] for d in parts)
        _, y, _ = parts[0]
        p = np.mean([d[2] for d in parts], axis=0)
        predictions[mode] = (y, p, score(mode, "test", y, p))
        for profile in PROFILES:
            for j, head in enumerate(cfg["heads"]):
                positive = y[:, j].astype(bool)
                thr = cfg["thresholds"][mode][head][profile]
                hit = p[:, j] >= thr
                tp, fp, fn, tn = (int(m.sum()) for m in (hit & positive, hit & ~positive, ~hit & positive, ~hit & ~positive))
                pr, rc = tp/max(1, tp+fp), tp/max(1, tp+fn)
                assert [round(pr, 3), round(rc, 3)] == cfg["test_metrics"][mode][head][profile], (mode, head, profile)
                profile_rows.append(dict(mode=mode, profile=profile, head=head, threshold=thr, tp=tp, fp=fp, fn=fn, tn=tn,
                                         precision=pr, recall=rc, f1=2*pr*rc/max(1e-9, pr+rc), accuracy=(tp+tn)/len(y)))
    write_rows(out / "cls_summary.csv", summary)
    write_rows(out / "cls_test_profiles.csv", profile_rows)

    eligible = sorted((n for n, v in cv_aps.items() if np.isfinite(v[:5]).all()),
                      key=lambda n: -np.mean(cv_aps[n][:5]))
    balanced = {m: [r for r in profile_rows if r["mode"] == m and r["profile"] == "balanced"] for m in MODES}
    with PdfPages(out / "03_классификация.pdf") as pdf:
        fig, ax = page("Классификация  /  дефекты болтовых соединений", size=(14, 9),
                       note="Dev: OOF по 46 площадкам. Test: 442 вырезки с 14 площадок; "
                            "по «ослаблен» всего 7 положительных примеров.")
        epoch_panel(ax[0, 0], histories["final_f_dinov2_l"], "train_loss", "Итоговая DINOv2 Large  ·  train loss", "Loss")
        bars(ax[0, 1], "Dev: средний AP по пяти дефектам",
             eligible, [("Macro AP", [np.mean(cv_aps[n][:5]) for n in eligible])])
        for a, metric in zip(ax[1], ("precision", "recall")):
            bars(a, f"Test: {metric.title()} при пороге balanced", list(HEAD_LABELS),
                 [(MODE_NAME[m], [r[metric] for r in balanced[m]]) for m in MODES])
        save(pdf, fig, out / "03_классификация_обзор.png")

        fig, ax = page("Классификация  /  все эксперименты на dev", 1, 2, size=(16, 9),
                       note="Линейные пробы используют замороженные признаки. «–»: этот выход не обучался в данном прогоне.")
        short = ["Корр. болта", "Корр. гайки", "Контргайка", "Ослаблен", "Мало резьбы", "Любой дефект"]
        names = sorted(cv_aps, key=lambda n: (n not in eligible, eligible.index(n) if n in eligible else n))
        heatmap(ax[0, 0], "Дообучение: AP каждого выхода", [cv_aps[n] for n in names], names, short)
        names = sorted(probe_aps, key=lambda n: -np.mean(probe_aps[n][:5]))
        heatmap(ax[0, 1], "Линейные пробы: AP каждого выхода",
                [probe_aps[n] for n in names], [n.replace(".", "\n", 1) for n in names], short)
        for a in ax[0]:
            a.tick_params(axis="x", labelrotation=25)
        save(pdf, fig)

        for kind in ("pr", "roc", "f1"):
            titles = {"pr": "Precision–Recall", "roc": "ROC", "f1": "F1 и порог"}
            fig, ax = page(f"Классификация  /  {titles[kind]} на тесте", 2, 3, size=(15, 8),
                           note="Кривые бинарные и независимы по выходам. Точками отмечены пороги balanced (на ROC — диагональ случайного ответа).")
            for j, a in enumerate(ax.flat):
                traces = []
                for mode, (y, p, aps) in predictions.items():
                    if kind == "roc":
                        x, z, _ = roc_curve(y[:, j], p[:, j])
                        label = f"{MODE_NAME[mode]} · AUC {roc_auc_score(y[:, j], p[:, j]):.3f}"
                    else:
                        pr, rec, thr = precision_recall_curve(y[:, j], p[:, j])
                        label = f"{MODE_NAME[mode]} · AP {aps[j]:.3f}" if kind == "pr" else MODE_NAME[mode]
                        x, z = (rec, pr) if kind == "pr" else (thr, (2*pr*rec/np.maximum(1e-9, pr+rec))[:-1])
                    traces.append((label, x, z))
                positive = int(y[:, j].sum())
                xlab, ylab = {"pr": ("Recall", "Precision"), "roc": ("False positive rate", "True positive rate"),
                              "f1": ("Порог", "F1")}[kind]
                lines(a, f"{HEAD_LABELS[j]}  ·  n+={positive}", traces, xlabel=xlab, ylabel=ylab, unit=True)
                a.set_xlim(-0.015, 1.015)
                if kind == "roc":
                    a.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#8b9299")
                elif kind == "pr":
                    a.axhline(positive / len(y), ls="--", lw=0.8, color="#8b9299")
                for color, mode in zip(COLORS, MODES):
                    r = balanced[mode][j]
                    x, z = {"pr": (r["recall"], r["precision"]),
                            "roc": (r["fp"]/max(1, r["fp"]+r["tn"]), r["recall"]),
                            "f1": (r["threshold"], r["f1"])}[kind]
                    a.scatter(x, z, color=color, edgecolors="white", s=38, zorder=4)
            save(pdf, fig)

        fig, ax = page("Классификация  /  матрицы ошибок на тесте", 2, 6, size=(16, 6),
                       note="balanced, строки — фактическая метка, столбцы — ответ модели. Числа в ячейках — вырезки.")
        for i, m in enumerate(MODES):
            for j, r in enumerate(balanced[m]):
                a = ax[i, j]
                matrix = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
                heatmap(a, short[j], matrix, ["нет", "есть"] if j == 0 else ["", ""],
                        ["нет", "есть"], vmax=max(map(max, matrix)), fmt=".0f")
                if j == 0:
                    a.set_ylabel(MODE_NAME[m])
        save(pdf, fig)
        epoch_pages(pdf, histories, "Фолды классификации шли последовательно; метрики качества доступны после фолда, а не после каждой эпохи.")
    return histories, len(probe_aps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--rf-source", type=Path, default=HERE / "исходные_метрики")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seg = segmentation(args.out)
    det = detection(args.out, args.rf_source)
    cls, probes = classification(args.out)
    coverage = []
    for task, histories in (("seg", seg), ("cls", cls)):
        for run, rows in histories.items():
            coverage.append(dict(task=task, run=run, observations=len(rows), last_epoch=max(r["epoch"] for r in rows),
                                 folds=",".join(sorted({r["fold"] for r in rows})), source=rows[0]["source"]))
    for run, (epochs, source) in det.items():
        coverage.append(dict(task="det", run=run, observations=epochs, last_epoch=epochs, folds="", source=source))
    write_rows(args.out / "coverage.csv", coverage)
    print(f"Reports built: {len(seg)} segmentation, {len(det)} detection, {len(cls)} classification histories; {probes} linear probes.")


if __name__ == "__main__":
    main()
