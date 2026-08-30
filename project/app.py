"""Локальный Streamlit-интерфейс каскада инспекции."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import (
    BINARY_DEFECTS,
    BINARY_THRESHOLDS,
    aggregate_rows,
    analyze_frame,
    default_detector_path,
    discover_classifier_weights,
    load_classifiers,
    load_detector,
    normalize_image,
)

st.set_page_config(page_title="Инспекция вышки", layout="wide")

st.title("Инспекция болтовых соединений")
st.caption("Детекция соединений → кроп → бинарная классификация дефектов")

with st.sidebar:
    st.header("Настройки")
    det_conf = st.slider("Порог детектора", 0.05, 0.95, 0.25, 0.05)
    thresholds = {
        defect: st.slider(f"Порог {defect}", 0.05, 0.99, float(BINARY_THRESHOLDS[defect]), 0.05)
        for defect in BINARY_DEFECTS
    }
    frame_step = st.number_input("Обрабатывать каждый N-й кадр видео", 1, 100, 10)
    detector_path = st.text_input("Путь к весам детектора", str(default_detector_path()))

@st.cache_resource(show_spinner="Загрузка детектора...")
def cached_detector(path: str):
    return load_detector(path)

@st.cache_resource(show_spinner="Загрузка классификаторов...")
def cached_classifiers(paths: tuple[tuple[str, str], ...]):
    return load_classifiers(dict(paths))

weights = discover_classifier_weights()
missing = [d for d, path in weights.items() if not path.exists()]
if missing:
    st.error("Не найдены веса классификаторов: " + ", ".join(missing))
    st.stop()

if not Path(detector_path).is_file():
    st.warning(
        "Полный каскад пока недоступен: не найден детектор. "
        "Поместите веса детектора по указанному пути или измените путь."
    )
    st.info("Классификаторы намеренно не запускаются на полном кадре: они обучены на кропах соединений.")
    st.stop()

try:
    detector = cached_detector(detector_path)
    classifiers = cached_classifiers(tuple((d, str(p)) for d, p in weights.items()))
except Exception as exc:
    st.error(f"Ошибка загрузки моделей: {exc}")
    st.stop()

uploaded = st.file_uploader("Загрузите фото или видео", type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "mov", "avi", "mkv"])
if not uploaded:
    st.info("Загрузите файл для запуска анализа.")
    st.stop()

suffix = Path(uploaded.name).suffix.lower()
thresholds_key = thresholds
if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
    image = normalize_image(uploaded)
    st.image(image, caption=uploaded.name, use_container_width=True)
    with st.spinner("Анализ изображения..."):
        rows = analyze_frame(image, detector, classifiers, det_conf, thresholds_key)
    st.metric("Найдено соединений", len(rows))
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("Болтовые соединения не найдены.")
else:
    data = uploaded.getvalue()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        video_path = tmp.name
    import cv2
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    rows = []
    frame_number = 0
    progress = st.progress(0.0)
    with st.spinner("Анализ видео..."):
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_number % int(frame_step) == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rows = analyze_frame(rgb, detector, classifiers, det_conf, thresholds_key)
                for row in frame_rows:
                    row["frame"] = frame_number
                    row["time_sec"] = round(frame_number / fps, 2) if fps else 0.0
                rows.extend(frame_rows)
            frame_number += 1
            if total:
                progress.progress(min(frame_number / total, 1.0))
    cap.release()
    progress.empty()
    st.warning("Видео пока не дедуплицируется: числа отражают срабатывания по обработанным кадрам.")
    st.metric("Обработано кадров", (frame_number + int(frame_step) - 1) // int(frame_step))
    st.metric("Найдено соединений", len(rows))
    if rows:
        summary = aggregate_rows(rows)
        st.subheader("Итоги")
        st.dataframe(pd.DataFrame([summary]), use_container_width=True, hide_index=True)
        st.subheader("Результаты по соединениям")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("Соединения не найдены в обработанных кадрах.")
