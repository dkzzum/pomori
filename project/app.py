"""Streamlit-интерфейс каскада: детекция соединений → кроп → бинарные классификаторы."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from config import (
    BINARY_DEFECTS,
    BINARY_THRESHOLDS,
    CLASSIFIER_DIR,
    DEFECT_LABELS_RU,
    DET_CONF,
    DETECTOR_WEIGHTS,
    IMAGE_EXTENSIONS,
    select_device,
)
import inference as inf

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

st.set_page_config(page_title="Инспекция вышки", layout="wide")
st.title("Инспекция болтовых соединений")
st.caption("Детекция соединений на кадре → кроп по координатам бокса → пять бинарных классификаторов дефектов")


@st.cache_resource(show_spinner="Загрузка детектора…")
def cached_detector(path: str, device: str):
    return inf.load_detector(path, device)


@st.cache_resource(show_spinner="Загрузка классификаторов…")
def cached_classifiers(paths: tuple[tuple[str, str], ...], device: str):
    return inf.load_classifiers({d: p for d, p in paths}, device)


with st.sidebar:
    st.header("Модели")
    device = select_device()
    st.caption(f"Устройство: `{device}`")
    detector_path = st.text_input("Веса детектора", str(DETECTOR_WEIGHTS))
    classifier_dir = st.text_input("Папка весов классификаторов", str(CLASSIFIER_DIR))

    st.header("Пороги")
    det_conf = st.slider("Порог детектора", 0.05, 0.95, DET_CONF, 0.05,
                         help="F1-оптимум детектора на валидации — около 0.37")
    thresholds = {
        defect: st.slider(f"{DEFECT_LABELS_RU[defect]} ({defect})", 0.05, 0.99,
                          float(BINARY_THRESHOLDS[defect]), 0.01)
        for defect in BINARY_DEFECTS
    }

    st.header("Видео")
    frame_step = int(st.number_input("Обрабатывать каждый N-й кадр", 1, 200, 10))

if not Path(detector_path).is_file():
    st.error(f"Не найдены веса детектора: `{detector_path}`")
    st.stop()

missing = [d for d, p in inf.classifier_paths(classifier_dir).items() if not p.is_file()]
if missing:
    st.error("Не найдены веса классификаторов: " + ", ".join(missing))
    st.stop()

try:
    detector = cached_detector(detector_path, device)
    classifiers = cached_classifiers(
        tuple((d, str(p)) for d, p in sorted(inf.classifier_paths(classifier_dir).items())),
        device,
    )
except Exception as exc:
    st.error(f"Ошибка загрузки моделей: {exc}")
    st.stop()

uploaded = st.file_uploader(
    "Фотографии опоры (можно пачкой) или видео облёта",
    type=sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
    accept_multiple_files=True,
)
if not uploaded:
    st.info("Загрузите один или несколько файлов, чтобы запустить каскад.")
    st.stop()

images = [f for f in uploaded if Path(f.name).suffix.lower() in IMAGE_EXTENSIONS]
videos = [f for f in uploaded if Path(f.name).suffix.lower() in VIDEO_EXTENSIONS]

results: list[inf.FrameResult] = []

if images:
    bar = st.progress(0.0, text=f"Обработка изображений: 0/{len(images)}")

    def report(done: float) -> None:
        bar.progress(done, text=f"Обработка изображений: {round(done * len(images))}/{len(images)}")

    results += inf.analyze_batch(images, detector, classifiers, det_conf, thresholds,
                                 progress=report)
    bar.empty()

if videos:
    import cv2

    for video in videos:
        with tempfile.NamedTemporaryFile(suffix=Path(video.name).suffix, delete=False) as tmp:
            tmp.write(video.getvalue())
            path = tmp.name
        capture = cv2.VideoCapture(path)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        bar = st.progress(0.0, text=f"Обработка видео {video.name}")
        number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if number % frame_step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = inf.analyze_image(rgb, detector, classifiers, det_conf, thresholds,
                                           source=video.name, keep_crops=False)
                result.frame_number = number
                result.time_sec = round(number / fps, 2) if fps else None
                results.append(result)
            number += 1
            if total:
                bar.progress(min(number / total, 1.0), text=f"Обработка видео {video.name}")
        capture.release()
        bar.empty()
    st.warning("Кадры видео обрабатываются независимо: дедупликации одного и того же "
               "соединения между соседними кадрами нет, счётчики отражают срабатывания.")

summary = inf.summarize(results)
total_connections = sum(len(r.connections) for r in results)
defective = sum(len(r.defective) for r in results)

st.subheader("Итоги")
top = st.columns(4)
top[0].metric("Обработано кадров", len(results))
top[1].metric("Найдено соединений", total_connections)
top[2].metric("С дефектами", defective)
top[3].metric("Норма", summary["normal"])

by_defect = pd.DataFrame(
    [{"Дефект": DEFECT_LABELS_RU[d], "Срабатываний": summary[d]} for d in BINARY_DEFECTS]
    + [{"Дефект": "Отсутствие болта (детектор)", "Срабатываний": summary["missing_bolt"]}]
)
st.dataframe(by_defect, width="stretch", hide_index=True)

rows = inf.rows_from_results(results)
if rows:
    table = pd.DataFrame(rows)
    st.subheader("Ведомость по соединениям")
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Скачать CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="defects.csv", mime="text/csv")
else:
    st.warning("Болтовые соединения не найдены — снизьте порог детектора.")

frames_with_image = [r for r in results if r.frame_number is None]
if frames_with_image:
    st.subheader("Кадры")
    for result in frames_with_image:
        header = result.source or "кадр"
        with st.expander(f"{header} — соединений: {len(result.connections)}, "
                         f"с дефектами: {len(result.defective)}", expanded=len(frames_with_image) == 1):
            st.image(inf.annotate(result), width="stretch")
            if not result.connections:
                st.info("Соединения не найдены.")
                continue
            st.caption("Кропы, которые пошли на бинарную классификацию")
            columns = st.columns(min(5, len(result.connections)))
            for position, connection in enumerate(result.connections):
                with columns[position % len(columns)]:
                    if connection.crop is not None:
                        st.image(connection.crop, width="stretch")
                    st.markdown(f"**#{connection.index} — {connection.verdict_ru}**")
                    if connection.probabilities:
                        st.markdown("\n".join(
                            f"- {DEFECT_LABELS_RU[d]}: `{connection.probabilities[d]:.2f}`"
                            for d in BINARY_DEFECTS))
