"""Streamlit-интерфейс каскада: детекция соединений → кроп → бинарные классификаторы,
плюс независимая ветка сегментации повреждений ЛКП."""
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
    SEG_CLASS_LABEL_RU,
    SEG_CONF,
    SEGMENTER_WEIGHTS,
    select_device,
)
import inference as inf
import report as rep

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

st.set_page_config(page_title="Инспекция вышки", layout="wide")
st.title("Инспекция опоры сотовой связи")
st.caption("Ветка 1: детекция соединений → кроп по координатам бокса → пять бинарных "
           "классификаторов. Ветка 2: сегментация повреждений ЛКП на полном кадре.")


@st.cache_resource(show_spinner="Загрузка детектора…")
def cached_detector(path: str, device: str):
    return inf.load_detector(path, device)


@st.cache_resource(show_spinner="Загрузка классификаторов…")
def cached_classifiers(paths: tuple[tuple[str, str], ...], device: str):
    return inf.load_classifiers({d: p for d, p in paths}, device)


@st.cache_resource(show_spinner="Загрузка модели сегментации…")
def cached_segmenter(path: str, device: str):
    return inf.load_segmenter(path, device)


with st.sidebar:
    st.header("Модели")
    device = select_device()
    st.caption(f"Устройство: `{device}`")
    detector_path = st.text_input("Веса детектора", str(DETECTOR_WEIGHTS))
    classifier_dir = st.text_input("Папка весов классификаторов", str(CLASSIFIER_DIR))
    segmenter_path = st.text_input("Веса сегментации ЛКП", str(SEGMENTER_WEIGHTS))

    st.header("Ветки анализа")
    run_bolts = st.checkbox("Болтовые соединения", value=True)
    run_coating = st.checkbox("Повреждения ЛКП", value=True)

    st.header("Пороги")
    det_conf = st.slider("Порог детектора", 0.05, 0.95, DET_CONF, 0.05,
                         help="F1-оптимум детектора на валидации — около 0.37")
    seg_conf = st.slider("Порог сегментации ЛКП", 0.05, 0.95, SEG_CONF, 0.05,
                         help="F1-оптимум маски на валидации — 0.35 при conf 0.233")
    thresholds = {
        defect: st.slider(f"{DEFECT_LABELS_RU[defect]} ({defect})", 0.05, 0.99,
                          float(BINARY_THRESHOLDS[defect]), 0.01)
        for defect in BINARY_DEFECTS
    }

    st.header("Видео")
    frame_step = int(st.number_input("Обрабатывать каждый N-й кадр", 1, 200, 10))

if not run_bolts and not run_coating:
    st.warning("Включите хотя бы одну ветку анализа в боковой панели.")
    st.stop()

if not Path(detector_path).is_file():
    st.error(f"Не найдены веса детектора: `{detector_path}`")
    st.stop()

missing = [d for d, p in inf.classifier_paths(classifier_dir).items() if not p.is_file()]
if missing:
    st.error("Не найдены веса классификаторов: " + ", ".join(missing))
    st.stop()

if run_coating and not Path(segmenter_path).is_file():
    st.error(f"Не найдены веса сегментации: `{segmenter_path}`")
    st.stop()

try:
    detector = cached_detector(detector_path, device)
    classifiers = cached_classifiers(
        tuple((d, str(p)) for d, p in sorted(inf.classifier_paths(classifier_dir).items())),
        device,
    )
    segmenter = cached_segmenter(segmenter_path, device) if run_coating else None
except Exception as exc:
    st.error(f"Ошибка загрузки моделей: {exc}")
    st.stop()

uploaded = st.file_uploader(
    "Фотографии опоры (можно пачкой) или видео облёта",
    type=sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS),
    accept_multiple_files=True,
)
if not uploaded:
    st.info("Загрузите один или несколько файлов, чтобы запустить анализ.")
    st.stop()

images = [f for f in uploaded if Path(f.name).suffix.lower() in IMAGE_EXTENSIONS]
videos = [f for f in uploaded if Path(f.name).suffix.lower() in VIDEO_EXTENSIONS]

# Отключённая ветка соединений: детектор гоняем с порогом 1.0, чтобы боксов не было.
effective_det_conf = det_conf if run_bolts else 0.999

results: list[inf.FrameResult] = []

if images:
    bar = st.progress(0.0, text=f"Обработка изображений: 0/{len(images)}")

    def report(done: float) -> None:
        bar.progress(done, text=f"Обработка изображений: {round(done * len(images))}/{len(images)}")

    results += inf.analyze_batch(images, detector, classifiers, effective_det_conf,
                                 thresholds, progress=report, segmenter=segmenter,
                                 seg_conf=seg_conf)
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
                result = inf.analyze_image(rgb, detector, classifiers, effective_det_conf,
                                           thresholds, source=video.name, keep_crops=False,
                                           segmenter=segmenter, seg_conf=seg_conf)
                result.frame_number = number
                result.time_sec = round(number / fps, 2) if fps else None
                results.append(result)
            number += 1
            if total:
                bar.progress(min(number / total, 1.0), text=f"Обработка видео {video.name}")
        capture.release()
        bar.empty()
    st.warning("Кадры видео обрабатываются независимо: дедупликации одного и того же "
               "соединения или очага между соседними кадрами нет, счётчики отражают "
               "срабатывания.")

summary = inf.summarize(results)
total_connections = sum(len(r.connections) for r in results)
defective = sum(len(r.defective) for r in results)

st.subheader("Итоги")
top = st.columns(5)
top[0].metric("Кадров", len(results))
top[1].metric("Соединений", total_connections)
top[2].metric("С дефектами", defective)
top[3].metric("Очагов ЛКП", summary["coating"])
top[4].metric("Площадь ЛКП, ср.", f"{inf.coating_share_overall(results) * 100:.2f}%")

rows = inf.rows_from_results(results)
coating = inf.coating_rows(results)

by_defect = pd.DataFrame(
    [{"Дефект": DEFECT_LABELS_RU[d], "Срабатываний": summary[d]} for d in BINARY_DEFECTS]
    + [{"Дефект": "Отсутствие болта (детектор)", "Срабатываний": summary["missing_bolt"]},
       {"Дефект": SEG_CLASS_LABEL_RU + " (сегментация)", "Срабатываний": summary["coating"]}]
)
st.dataframe(by_defect, width="stretch", hide_index=True)

bolts_tab, coating_tab = st.tabs(["Болтовые соединения", "Повреждения ЛКП"])

with bolts_tab:
    if not run_bolts:
        st.info("Ветка соединений отключена в боковой панели.")
    elif rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Скачать ведомость соединений (CSV)",
                           table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="bolts.csv", mime="text/csv")
    else:
        st.warning("Болтовые соединения не найдены — снизьте порог детектора.")

with coating_tab:
    if not run_coating:
        st.info("Ветка ЛКП отключена в боковой панели.")
    elif coating:
        table = pd.DataFrame(coating)
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Скачать ведомость ЛКП (CSV)",
                           table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="coating.csv", mime="text/csv")
        st.caption("Площадь считается как доля площади кадра, а не физическая площадь "
                   "поверхности: без телеметрии и масштаба перевести её в м² нельзя.")
    else:
        st.warning("Повреждения ЛКП не найдены — снизьте порог сегментации.")

frames_with_image = [r for r in results if r.frame_number is None]
if frames_with_image:
    st.subheader("Кадры")
    for result in frames_with_image:
        header = result.source or "кадр"
        with st.expander(
            f"{header} — соединений: {len(result.connections)}, "
            f"с дефектами: {len(result.defective)}, "
            f"очагов ЛКП: {len(result.coating)} ({result.coating_share * 100:.2f}% кадра)",
            expanded=len(frames_with_image) == 1,
        ):
            st.image(inf.annotate(result, show_connections=run_bolts,
                                  show_coating=run_coating), width="stretch")
            st.caption("Зелёный — норма, красный — дефект соединения, "
                       "оранжевый — отсутствие болта, синий — повреждение ЛКП.")
            if result.coating:
                st.markdown("**Крупнейшие очаги ЛКП:** " + ", ".join(
                    f"#{a.index} — {a.area_share * 100:.2f}% (conf {a.conf:.2f})"
                    for a in result.coating[:5]))
            if not result.connections:
                if run_bolts:
                    st.info("Болтовые соединения в кадре не найдены.")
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

st.divider()
st.subheader("Генерация технического отчёта")
st.caption("Отчёт формируется по шаблону Т2.xlsx с заполнением актов ревизии 1-5, "
           "заключения и фотоматериалов на основе проведённого анализа.")

with st.form("report_form"):
    col1, col2 = st.columns(2)
    with col1:
        object_number = st.text_input("Номер объекта", value="000000",
                                      help="Номер объекта для шифра отчёта AR-BS№...")
        report_date = st.text_input("Дата отчёта", value=rep.date.today().strftime("%d.%m.%Y"),
                                    help="Формат: ДД.ММ.ГГГГ")
        customer = st.text_input("Заказчик", value="",
                                help="Полное наименование организации-заказчика")
    with col2:
        address = st.text_input("Адрес объекта", value="",
                               help="Адрес расположения АМС")
        manager = st.text_input("Руководитель проекта", value="",
                               help="ФИО руководителя проекта")
        make_pdf = st.checkbox("Создать PDF", value=True,
                              help="Конвертация через LibreOffice или Excel COM")

    generate_button = st.form_submit_button("Сгенерировать отчёт", use_container_width=True)

if generate_button:
    if not frames_with_image:
        st.error("Нет обработанных кадров для генерации отчёта. Загрузите изображения и дождитесь завершения анализа.")
    else:
        meta = rep.ReportMeta(
            object_number=object_number,
            report_date=report_date,
            customer=customer,
            address=address,
            manager=manager,
        )

        with st.spinner("Генерация отчёта..."):
            try:
                outcome = rep.generate_report(
                    results=frames_with_image,
                    meta=meta,
                    make_pdf=make_pdf,
                    bolts_enabled=run_bolts,
                    coating_enabled=run_coating,
                )

                st.success("✅ Отчёт успешно сгенерирован!")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Шифр", meta.cipher)
                with col2:
                    st.metric("Фотографий", outcome.photo_count)
                with col3:
                    st.metric("Формат", "XLSX + PDF" if outcome.pdf else "XLSX")

                if outcome.warnings:
                    for warning in outcome.warnings:
                        st.warning(warning)

                st.markdown("**Файлы:**")
                with open(outcome.xlsx, "rb") as f:
                    st.download_button(
                        f"📥 Скачать {outcome.xlsx.name}",
                        data=f.read(),
                        file_name=outcome.xlsx.name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )

                if outcome.pdf and outcome.pdf.is_file():
                    with open(outcome.pdf, "rb") as f:
                        st.download_button(
                            f"📥 Скачать {outcome.pdf.name}",
                            data=f.read(),
                            file_name=outcome.pdf.name,
                            mime="application/pdf",
                        )

                st.info(f"Файлы сохранены в: `{outcome.xlsx.parent}`")

            except Exception as exc:
                st.error(f"❌ Ошибка при генерации отчёта: {exc}")
                import traceback
                with st.expander("Подробности ошибки"):
                    st.code(traceback.format_exc())
