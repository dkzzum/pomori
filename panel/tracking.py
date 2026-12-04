"""Слежение за соединениями между кадрами одного видео: одно и то же соединение на соседних кадрах получает один номер.

Сдвиг камеры между соседними оставленными кадрами оценивается по ключевым точкам (ORB + гомография с RANSAC).
Рамки прошлого кадра переносятся на новый и сопоставляются с найденными по перекрытию (IoU). Если кадры не удалось
совместить (смена сцены, сильный смаз), номера начинаются заново. Соединение, не найденное на кадре, ждёт
до `MAX_MISS` кадров. Фото не связываются между собой.
"""
import cv2
import numpy as np

THUMB = 640
IOU_THR = 0.3
MAX_MISS = 2
MIN_INLIERS = 20


def thumb(img):
    """Уменьшенный серый кадр (PIL RGB) для совмещения; длинная сторона — THUMB."""
    a = np.asarray(img.convert("L"))
    k = THUMB / max(a.shape)
    return cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else a.copy()


def homography(a, b):
    """Преобразование координат кадра a в кадр b (оба — результаты thumb) или None, если совместить не удалось."""
    orb = cv2.ORB_create(2000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < MIN_INLIERS or len(kb) < MIN_INLIERS:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < MIN_INLIERS:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in matches])
    dst = np.float32([kb[m.trainIdx].pt for m in matches])
    h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if h is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        return None
    scale = abs(np.linalg.det(h[:2, :2]))
    return h if 0.25 < scale < 4 else None


def map_box(box, h, k_from, k_to):
    """Рамка (x0, y0, x1, y1) в пикселях исходного кадра -> рамка в пикселях следующего кадра."""
    x0, y0, x1, y1 = box
    pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2) * k_from
    pts = cv2.perspectiveTransform(pts, h).reshape(-1, 2) / k_to
    return (*pts.min(0), *pts.max(0))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def assign_tracks(results):
    """Проставляет connection.track по кадрам каждого видео (result.time не None); у фото остаётся None."""
    videos = {}
    for r in results:
        if r.time is not None:
            videos.setdefault(r.source, []).append(r)
    for frames in videos.values():
        frames.sort(key=lambda r: r.time)
        tracks, next_id, prev = [], 1, None
        for r in frames:
            k = THUMB / max(r.width, r.height) if max(r.width, r.height) > THUMB else 1.0
            if prev is not None:
                h = homography(prev.thumb, r.thumb) if prev.thumb is not None and r.thumb is not None else None
                kp = THUMB / max(prev.width, prev.height) if max(prev.width, prev.height) > THUMB else 1.0
                tracks = [] if h is None else [{**t, "box": map_box(t["box"], h, kp, k)} for t in tracks]
            pairs = sorted(((iou(t["box"], c.box), ti, ci) for ti, t in enumerate(tracks) for ci, c in enumerate(r.connections)
                            if t["missing"] == c.missing), reverse=True)
            used_t, used_c, n_old = set(), set(), len(tracks)
            for v, ti, ci in pairs:
                if v < IOU_THR:
                    break
                if ti in used_t or ci in used_c:
                    continue
                used_t.add(ti)
                used_c.add(ci)
                c = r.connections[ci]
                c.track = tracks[ti]["id"]
                tracks[ti].update(box=c.box, miss=0)
            for ti in range(n_old):
                if ti not in used_t:
                    tracks[ti]["miss"] += 1
            for ci, c in enumerate(r.connections):
                if ci not in used_c:
                    c.track = next_id
                    tracks.append({"id": next_id, "box": c.box, "missing": c.missing, "miss": 0})
                    next_id += 1
            tracks = [t for t in tracks if t["miss"] <= MAX_MISS]
            prev = r


def unique_rows(results):
    """По строке на каждое уникальное соединение видео; вердикт — с кадра, где детектор уверен больше всего."""
    best = {}
    for r in results:
        for c in r.connections:
            if c.track is None:
                continue
            key = (r.source, c.track)
            b = best.setdefault(key, {"видео": r.source, "соединение": c.track, "кадров": 0, "с, первый": r.time, "с, последний": r.time,
                                      "_score": -1.0, "_defect": 0})
            b["кадров"] += 1
            b["с, первый"], b["с, последний"] = min(b["с, первый"], r.time), max(b["с, последний"], r.time)
            b["_defect"] += int(c.defective)
            if c.score > b["_score"]:
                b.update(_score=c.score, вердикт=c.verdict, лучший_кадр=r.name, missing=c.missing, defective=c.defective)
    out = []
    for b in best.values():
        out.append({"видео": b["видео"], "соединение": b["соединение"], "вердикт (лучший кадр)": b["вердикт"],
                    "кадров с дефектом": f"{b['_defect']} из {b['кадров']}", "с, первый": round(b["с, первый"], 2),
                    "с, последний": round(b["с, последний"], 2), "лучший кадр": b["лучший_кадр"],
                    "_missing": b["missing"], "_defective": b["defective"]})
    return sorted(out, key=lambda x: (x["видео"], x["соединение"]))
