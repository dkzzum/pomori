"""Нарезка видео на кадры с заданным периодом и отсев смазанных кадров.

Алгоритм:
1. Видео делится на интервалы длиной period секунд. В каждом интервале измеряется резкость до `candidates`
   равномерно расположенных кадров, и берётся самый резкий (при candidates=1 — просто первый кадр интервала).
2. Резкость кадра — дисперсия лапласиана серого кадра, уменьшенного до SIDE px. Само значение зависит от
   содержимого (у решётки оно в десятки раз выше, чем у гладкой стенки), поэтому абсолютного порога нет.
3. Выбранный кадр сравнивается с измеренными кадрами той же сцены в пределах ±RADIUS секунд: он считается
   смазанным, если его резкость ниже strictness × 75-го перцентиля резкости соседей.
4. Сцена — цепочка измеренных кадров, в которой соседние похожи (корреляция уменьшенных копий не ниже CUT).
   Если похожих соседей меньше MIN_NEIGHBOURS (редкая нарезка, быстрое движение, склейка), сравнивать не с чем
   и кадр оставляется.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np

SIDE, THUMB = 960, (32, 18)
RADIUS, QUANTILE, CUT, MIN_NEIGHBOURS = 3.0, 75, 0.5, 3


@dataclass
class Frame:
    index: int
    time: float
    sharpness: float
    path: str
    threshold: float | None = None  # None — сравнивать было не с чем
    blurry: bool = False


def measure(bgr):
    """Резкость кадра и его уменьшенная копия для сравнения содержимого."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = SIDE / max(gray.shape)
    small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    thumb = cv2.resize(gray, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return float(cv2.Laplacian(small.astype(np.float32), cv2.CV_32F).var()), thumb - thumb.mean()


def sample_frames(path, period, out_dir, candidates=5, progress=None):
    """Самый резкий кадр из каждого интервала period секунд -> JPEG в out_dir.

    Возвращает (кадры, измерения, сведения); измерения — время, резкость и номер сцены каждого проверенного кадра.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("не удалось открыть видео")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 1000 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, round(period * fps / max(1, candidates)))
    frames, times, sharp, thumbs = [], [], [], []
    best, window, first, index = None, -1, 0, 0

    def flush():
        if best is not None:
            s, i, img = best
            file = os.path.join(out_dir, f"{i:08d}.jpg")
            cv2.imwrite(file, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append(Frame(i, i / fps, s, file))

    while True:
        w = int(index / fps / period)
        if w != window:
            flush()
            best, window, first = None, w, index
        if (index - first) % stride == 0 and (index - first) // stride < candidates:
            ok, img = cap.read()
            if not ok:
                break
            s, thumb = measure(img)
            times.append(index / fps)
            sharp.append(s)
            thumbs.append(thumb)
            if best is None or s > best[0]:
                best = (s, index, img)
        elif not cap.grab():
            break
        index += 1
        if progress and index % 30 == 0:
            progress(min(1.0, index / total) if total else 0.0)
    flush()
    cap.release()
    t = np.array(thumbs, np.float32).reshape(len(thumbs), -1)
    norm = np.maximum(np.linalg.norm(t, axis=1), 1e-6)
    corr = (t[1:] * t[:-1]).sum(1) / (norm[1:] * norm[:-1])
    scene = np.concatenate([[0], np.cumsum(corr < CUT)]).astype(int) if len(t) else np.zeros(0, int)
    measures = {"time": np.array(times), "sharpness": np.array(sharp), "scene": scene}
    return frames, measures, {"fps": fps, "frames": index, "duration": index / fps}


def mark_blurry(frames, measures, strictness=0.5, period=1.0):
    """Помечает смазанные кадры (см. описание алгоритма в начале файла); возвращает их число."""
    t, s, scene = measures["time"], measures["sharpness"], measures["scene"]
    radius = max(RADIUS, 2 * period)
    for f in frames:
        i = int(np.argmin(np.abs(t - f.time)))
        near = s[(np.abs(t - f.time) <= radius) & (scene == scene[i])]
        f.threshold = strictness * float(np.percentile(near, QUANTILE)) if len(near) >= MIN_NEIGHBOURS else None
        f.blurry = f.threshold is not None and f.sharpness < f.threshold
    return sum(f.blurry for f in frames)
