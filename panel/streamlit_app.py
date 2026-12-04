"""Веб-панель: фото и видео -> детекция болтовых соединений -> классификация дефектов.

    .venv/bin/streamlit run streamlit_app.py      # из папки panel/
"""
import csv
import io
import os
import shutil
import tempfile
import zipfile

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import pipeline
import report
import video

IMAGE_EXT = ["jpg", "jpeg", "png", "bmp", "webp"]
VIDEO_EXT = ["mp4", "mov", "avi", "mkv", "m4v"]
MODES = {"single": "Одна модель", "ensemble": "Ансамбль"}
PROFILES = {"balanced": "Баланс", "precision": "Точность", "recall": "Полнота"}

st.set_page_config(page_title="Дефекты болтовых соединений", page_icon=":material/build:", layout="wide")
st.session_state.setdefault("run", None)


@st.cache_resource(show_spinner="Загрузка моделей детекции…")
def detector(mode):
    return pipeline.load_detector(mode)


@st.cache_resource(show_spinner="Загрузка моделей классификации…")
def classifier(mode):
    return pipeline.load_classifier(mode)


@st.cache_resource(show_spinner="Загрузка модели сегментации…")
def segmenter():
    return pipeline.load_segmenter()


def process(files, opts):
    """Прогон всех файлов; возвращает результаты по кадрам, сведения по видео и сообщения об ошибках."""
    det, clf = detector(opts["det_mode"]), classifier(opts["cls_mode"])
    det.profile, clf.profile = opts["det_profile"], opts["cls_profile"]
    seg = segmenter() if opts["coating"] else None
    results, videos, errors = [], [], []
    bar = st.progress(0.0, text="Подготовка…")
    for n, f in enumerate(files, 1):
        ext = os.path.splitext(f.name)[1].lower().lstrip(".")
        prefix = f"Файл {n} из {len(files)}: {f.name}"
        if ext in IMAGE_EXT:
            bar.progress((n - 1) / len(files), text=f"{prefix} — распознавание")
            try:
                img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                results.append(pipeline.analyze(img, f.name, det, clf, seg))
            except Exception as e:
                errors.append(f"{f.name}: {type(e).__name__}: {e}")
            continue
        tmp = tempfile.mkdtemp(prefix="panel_")
        try:
            path = os.path.join(tmp, "video." + ext)
            with open(path, "wb") as fh:
                fh.write(f.getbuffer())
            frames, measures, info = video.sample_frames(
                path, opts["period"], tmp, opts["candidates"] if opts["deblur"] else 1,
                lambda p: bar.progress(p, text=f"{prefix} — чтение кадров"))
            if opts["deblur"]:
                video.mark_blurry(frames, measures, opts["strictness"], opts["period"])
            keep = [fr for fr in frames if not fr.blurry]
            stem = os.path.splitext(f.name)[0]
            for k, fr in enumerate(keep):
                bar.progress(k / max(1, len(keep)), text=f"{prefix} — распознавание, кадр {k + 1} из {len(keep)}")
                img = Image.open(fr.path).convert("RGB")
                results.append(pipeline.analyze(img, f"{stem}_{fr.time:08.2f}s.jpg", det, clf, seg, f.name, fr.time, fr.sharpness))
            blurry = []
            for fr in frames:
                if fr.blurry:
                    img = Image.open(fr.path).convert("RGB")
                    img.thumbnail((480, 480))
                    blurry.append({"time": fr.time, "sharpness": fr.sharpness, "threshold": fr.threshold, "image": pipeline._jpeg(img)})
            videos.append({"name": f.name, **info, "blurry": blurry, "frames_table": pd.DataFrame(
                {"время, с": [fr.time for fr in frames], "резкость": [fr.sharpness for fr in frames],
                 "порог": [fr.threshold for fr in frames], "кадр": ["смазан" if fr.blurry else "оставлен" for fr in frames]})})
        except Exception as e:
            errors.append(f"{f.name}: {type(e).__name__}: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    bar.empty()
    pipeline.tracking.assign_tracks(results)
    return {"results": results, "videos": videos, "errors": errors, "opts": opts}


def table_csv(table):
    buf = io.StringIO()
    wr = csv.writer(buf, delimiter=";")
    wr.writerow(table.columns)
    wr.writerows(table.itertuples(index=False))
    return buf.getvalue().encode("utf-8-sig")


def archive(results, table):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("соединения.csv", table_csv(table))
        for r in results:
            z.writestr(f"кадры/{os.path.splitext(r.name)[0]}.jpg", r.preview)
    return buf.getvalue()


def select_frame(index):
    st.session_state.frame = index


with st.sidebar:
    st.header("Модели")
    det_mode = st.segmented_control("Детекция соединений", list(MODES), default="single", format_func=MODES.get, required=True,
                                    help="Ансамбль: RF-DETR Medium 1600, RF-DETR Large 1280 и D-FINE Large 1280. Одна модель — RF-DETR Medium 1600.")
    det_profile = st.segmented_control("Порог детекции", list(PROFILES), default="balanced", format_func=PROFILES.get, required=True,
                                       help="Точность — меньше ложных рамок, полнота — меньше пропущенных соединений.")
    cls_mode = st.segmented_control("Классификация дефектов", list(MODES), default="single", format_func=MODES.get, required=True,
                                    help="Одна модель — новая DINOv2 Base. Ансамбль — прежняя пара DINOv2 Large и Base, работает медленнее.")
    cls_profile = st.segmented_control("Порог классификации", list(PROFILES), default="balanced", format_func=PROFILES.get, required=True)
    coating = st.toggle("Сегментация коррозии и ЛКП", value=False, help="Отдельная модель U-Net с PVTv2-B2 (Apache-2.0); рабочая длинная сторона до 1536 px.")

    st.header("Видео")
    period = st.number_input("Период нарезки, с", min_value=0.1, max_value=60.0, value=1.0, step=0.5, help="Из каждого такого отрезка видео берётся один кадр.")
    deblur = st.toggle("Отсеивать смазанные кадры", value=True)
    candidates = st.slider("Кадров на проверку в отрезке", 2, 10, 5, disabled=not deblur,
                           help="Из проверенных кадров отрезка берётся самый резкий.")
    strictness = st.slider("Строгость отсева", 0.2, 0.9, 0.5, 0.05, disabled=not deblur,
                           help="Кадр отсеивается, если его резкость ниже этой доли от резкости соседних кадров той же сцены.")

st.title("Дефекты болтовых соединений")
st.caption("Фото обрабатываются целиком; видео нарезается на кадры с заданным периодом, смазанные кадры отсеиваются. "
           "Результат — предразметка для проверки человеком, а не заключение.")

files = st.file_uploader("Фото или видео", type=IMAGE_EXT + VIDEO_EXT, accept_multiple_files=True, max_upload_size=4096)
if st.button("Обработать", type="primary", icon=":material/play_arrow:", disabled=not files):
    opts = {"det_mode": det_mode, "det_profile": det_profile, "cls_mode": cls_mode, "cls_profile": cls_profile, "coating": coating,
            "period": float(period), "deblur": deblur, "candidates": int(candidates), "strictness": float(strictness)}
    st.session_state.run = process(files, opts)
    st.session_state.report = None
    select_frame(0)

run = st.session_state.run
if run is None:
    st.stop()

results, opts = run["results"], run["opts"]
for e in run["errors"]:
    st.error(f"Не удалось обработать {e}", icon=":material/error:")
if any(r.det_mode != opts["det_mode"] for r in results):
    st.warning("Ансамбль детекции не сработал, часть кадров обработана одной моделью.", icon=":material/warning:")
if any(r.cls_mode not in (None, opts["cls_mode"]) for r in results):
    st.warning("Ансамбль классификации не сработал, часть вырезок обработана одной моделью.", icon=":material/warning:")

connections = [c for r in results for c in r.connections]
unique = pipeline.tracking.unique_rows(results)
with st.container(horizontal=True):
    st.metric("Кадров обработано", len(results), border=True)
    st.metric("Болтовых соединений", sum(not c.missing for c in connections), border=True)
    st.metric("Соединений с дефектом", sum(c.defective and not c.missing for c in connections), border=True)
    st.metric("Отсутствие болта", sum(c.missing for c in connections), border=True)
    if run["videos"]:
        st.metric("Смазанных кадров отсеяно", sum(len(v["blurry"]) for v in run["videos"]), border=True)
        st.metric("Уникальных соединений в видео", len(unique), border=True,
                  help="Одно соединение на соседних кадрах считается один раз: кадры совмещаются по ключевым точкам.")

for v in run["videos"]:
    with st.expander(f"{v['name']}: {v['duration']:.1f} с, кадров взято {len(v['frames_table']) - len(v['blurry'])}, отсеяно {len(v['blurry'])}",
                     icon=":material/movie:"):
        if v["frames_table"].empty:
            st.caption("В видео не нашлось ни одного кадра.")
            continue
        base = alt.Chart(v["frames_table"]).encode(x=alt.X("время, с:Q"))
        chart = base.mark_line(color="#9aa0a6").encode(y=alt.Y("резкость:Q", scale=alt.Scale(type="log"))) + base.mark_point(filled=True, size=60).encode(
            y="резкость:Q", color=alt.Color("кадр:N", scale=alt.Scale(domain=["оставлен", "смазан"], range=["#38c860", "#ff3838"])),
            tooltip=["время, с", "резкость", "порог", "кадр"])
        if opts["deblur"]:
            chart += base.mark_line(strokeDash=[4, 4], color="#ff3838").encode(y="порог:Q")
        st.altair_chart(chart)
        st.caption("Резкость выбранных кадров по времени; пунктир — порог отсева, он считается по соседним кадрам той же сцены. "
                   "Где пунктира нет, сравнивать было не с чем и кадр оставлен.")
        if v["blurry"]:
            st.markdown("**Отсеянные кадры**")
            cols = st.columns(4)
            for i, b in enumerate(v["blurry"]):
                cols[i % 4].image(b["image"], caption=f"{b['time']:.2f} с — резкость {b['sharpness']:.0f} при пороге {b['threshold']:.0f}")

if not results:
    st.info("Нет кадров для показа.", icon=":material/info:")
    st.stop()

table = pd.DataFrame(pipeline.rows(results))
st.subheader("Найденные соединения")
if table.empty:
    st.caption("Болтовые соединения не найдены.")
else:
    st.dataframe(table, hide_index=True, height=280)
with st.container(horizontal=True):
    st.download_button("Таблица CSV", lambda: table_csv(table), "соединения.csv", "text/csv", icon=":material/download:", on_click="ignore")
    st.download_button("Архив с кадрами", lambda: archive(results, table), "результат.zip", "application/zip", icon=":material/folder_zip:", on_click="ignore")
    st.download_button("Архив для CVAT", lambda: pipeline.cvat_archive(results), "cvat_предразметка.zip", "application/zip",
                       icon=":material/upload_file:", on_click="ignore",
                       help="Кадры и разметка в формате «CVAT for images 1.1»; порядок импорта — в README.txt внутри архива.")
if unique:
    st.subheader("Уникальные соединения в видео")
    utable = pd.DataFrame([{k: v for k, v in u.items() if not k.startswith("_")} for u in unique])
    st.dataframe(utable, hide_index=True, height=240)
    st.caption("Вердикт взят с кадра, где детектор уверен больше всего. «Кадров с дефектом» показывает, насколько ответ "
               "классификатора устойчив между кадрами. Если камера резко сместилась, номер может начаться заново.")
    st.download_button("Уникальные соединения CSV", lambda: table_csv(utable), "уникальные_соединения.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")

st.subheader("Технический отчёт оператора")
st.caption("Шаблон заказчика из «Отчеты/Шаблоны» заполняется тем, что следует из моделей: дефекты болтовых соединений и ЛКП, "
           "мероприятия, заключение, критические недостатки и фотоматериалы со ссылками на номера фото. Вертикальность, "
           "оттяжки, заземление, толщину ЛКП и подписи заполняет инженер. Результат — предразметка отчёта для проверки.")
template_key = st.segmented_control("Оператор", list(report.TEMPLATES), default="mts", required=True,
                                    format_func=lambda k: report.TEMPLATES[k].title, key="report_template")
tpl = report.TEMPLATES[template_key]
with st.form(f"report_form_{template_key}"):
    cols = st.columns(2)
    header = {k: cols[i % 2].text_input(label, value=default, key=f"report_{template_key}_{k}") for i, (k, label, default) in enumerate(tpl.fields)}
    make = st.form_submit_button("Сформировать отчёт", type="primary", icon=":material/description:")
if make:
    with st.spinner("Формирование отчёта…"):
        st.session_state.report = report.generate(template_key, header, results, bool(opts["coating"]))
if st.session_state.get("report"):
    data, preview, n_photos, fname = st.session_state.report
    st.dataframe(pd.DataFrame(preview).drop(columns=["дефект"]) if preview else pd.DataFrame([{"выявлено": "Дефекты не выявлены"}]),
                 hide_index=True)
    st.download_button(f"Скачать {fname} ({n_photos} фото)", data, fname,
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/download:", on_click="ignore")

st.subheader("Кадры")
only_defects = st.toggle("Только кадры с дефектами", value=False, key="only_defect_frames")
shown = [i for i, r in enumerate(results) if not only_defects or any(c.defective for c in r.connections)]
if not shown:
    st.caption("Кадров с дефектами нет.")
    st.stop()
if st.session_state.get("frame") not in shown:
    select_frame(shown[0])
labels = [f"{i}. {r.name} — соединений {len(r.connections)}, с дефектом {sum(c.defective for c in r.connections)}"
          for i, r in enumerate(results, 1)]
pick = st.selectbox("Кадр", shown, format_func=labels.__getitem__, key="frame", required=True)
position = shown.index(pick)
with st.container(horizontal=True, vertical_alignment="center", gap="xxsmall"):
    st.button("←", key="prev_frame", help="Предыдущий кадр", disabled=position == 0,
              on_click=select_frame, args=(shown[max(0, position - 1)],))
    st.button("→", key="next_frame", help="Следующий кадр", disabled=position == len(shown) - 1,
              on_click=select_frame, args=(shown[min(len(shown) - 1, position + 1)],))
    st.caption(f"{position + 1} из {len(shown)}")
r = results[pick]
left, right = st.columns([3, 2])
with left:
    st.image(r.preview, width="stretch")
    note = "Зелёная рамка — норма, красная — дефект, оранжевая — отсутствие болта"
    st.caption(note + (f", сиреневая заливка — дефект ЛКП ({r.coating_pct:.2f}% кадра, пятен {r.coating_blobs})." if r.coating_pct is not None else "."))
with right:
    if not r.connections:
        st.caption("На этом кадре соединения не найдены.")
    for c in r.connections:
        with st.container(border=True):
            a, b = st.columns([1, 3], vertical_alignment="center")
            if c.crop:
                a.image(c.crop)
            color = "orange" if c.missing else "red" if c.defective else "green"
            b.markdown(f"**№ {c.index}** :{color}-badge[{c.verdict}]")
            b.caption(f"Уверенность детектора {c.score:.2f}" + ("" if c.missing else ". " + ", ".join(
                f"{pipeline.RU[h]} {p:.2f}" for h, p in c.probs.items())))
