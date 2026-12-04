# pomorkom: предразметка дефектов (коррозия / повреждение ЛКП)

Карта проекта и быстрый старт — [README.md](README.md).

Один класс `defect`. С 04.12.2026 рабочие модели — на энкодере PVTv2 (Apache-2.0): CLI — `models/defect_pvt2b3_3072.pt`
(IoU 0,636), панель — `models/defect_pvt2b2_1536.pt` (0,570); `Пайплайны/Сравнение моделей/коммерческий_сегментатор_2026-12-04.md`.
Прежняя модель CLI — `models/defect_final.pt`: U-Net с основой MiT-B2, рабочее разрешение 3072 px по
длинной стороне, большие кадры считаются фрагментами 1024 px. Обучена в Modal на `Фото для сегментации/` + `labels_pre/`
(YOLO-seg полигоны, координаты в кадре после применения EXIF-поворота, как в CVAT). Исходные фото и `labels_pre/`
скрипты не изменяют. Прежняя модель (ResNet34, 1536 px) — `models/defect_unet_clean_all.pt`.

Подробное описание пайплайна, лицензий и шагов воспроизведения — `Пайплайны/сегментация_коррозии_и_ЛКП.md`.
Объяснение устройства с примерами (архитектура, сложные места, обоснование выбора) — `Пайплайны/сегментация_коррозии_и_ЛКП_объяснение.md`.
Новые пайплайны описывать в той же папке: в начале файла — для чего пайплайн и ограничения по использованию.
Графики обучения и оценки сегментации, детекции и классификации — `Пайплайны/Графики обучения/README.md`.
Там же скрипт пересборки из сохранённых артефактов, без обучения и распознавания.
Сравнение с весами из `DIPLOM/pomorcom`, включая пересечения выборок, — `Пайплайны/Сравнение моделей/README.md`.

- **Лицензия:** энкодер MiT-B2 (код в smp и веса) — NVIDIA Source Code License, только исследования и оценка.
  `defect_final.pt` и `defect_mitb2_1536.pt` нельзя использовать коммерчески; рабочие модели на PVTv2 — можно
  (остаточный вопрос — предобучение на ImageNet и модель сцены на ADE20K).
- **Данные** лежат в `Датасеты/сегментация/` (`Фото для сегментации/`, `labels_pre/`); пути по умолчанию заданы в
  `common.py` (`IMAGES`, `LABELS`).

## Окружение

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Команды (запускать из `autolabel/`)

```bash
# предразметка новой папки фото -> predictions/<папка>/{labels, preview, cvat_masks.zip, cvat_yolo_seg.zip, summary.csv}
../.venv/bin/python predict.py "/путь/к/фото" --label defect

# упаковать готовые YOLO-seg лейблы в архивы для CVAT
../.venv/bin/python cvat_export.py "../Датасеты/сегментация/Фото для сегментации" "../Датасеты/сегментация/labels_clean" --out ../predictions/labels_clean --label defect

# локальное переобучение прежней модели ResNet34/1536 (около 1 ч 15 мин на M5); итоговая модель учится в Modal, см. ниже
rm -rf ../runs/cache ../runs/scene ../runs/oof_clean   # runs/scene привязан к номерам фото, без удаления возьмутся чужие карты
../.venv/bin/python clean_labels.py          # -> Датасеты/сегментация/labels_clean/, runs/cleaning.csv, runs/cleaning/
for f in 0 1 2 3 all; do ../.venv/bin/python train.py --fold $f; done
../.venv/bin/python evaluate.py              # runs/metrics_clean.json, runs/review_clean.csv, runs/review_clean/, порог -> в модель
```

`train.py --raw-labels` и `evaluate.py --tag asis` — то же на разметке без чистки фона.

## Импорт в CVAT

- `cvat_masks.zip` — формат «Segmentation mask 1.1» (маски, правка кистью; каждое пятно — отдельный объект).
- `cvat_yolo_seg.zip` — формат «Ultralytics YOLO Segmentation 1.0» (полигоны).
- Имя метки в задаче должно совпадать с `--label`.
- Если CVAT не находит кадры с «Й» в имени (БИЛАЙН…), пересоздать архивы с `--nfc`.

## Обучение в Modal (GPU L4)

Вход: `~/.modal.toml` (`modal token new`). Данные лежат в томе `pomorkom-defects`: `data.tar` (photos/, labels_pre/,
scene/, meta.json из `runs/cache`) и `extra.tar` (открытые наборы ext/, карты фона scene_large/). После изменения фото
или разметки: `clean_labels.py`, затем `pack_data.py` и `modal volume put --force pomorkom-defects ../runs/data.tar /data.tar`.

```bash
CFG='{"arch":"unet","encoder":"mit_b2","max_side":3072,"scale":[0.6,2.4]}'
../.venv/bin/modal run modal_app.py --name myexp --cfg "$CFG"               # 4 прогона по площадкам -> runs/exp/myexp/oof
../.venv/bin/python exp_eval.py myexp --base final_cv                        # IoU и интервал разницы по площадкам
../.venv/bin/modal run modal_app.py --name myexp --cfg "$CFG" --folds all    # модель на всех данных -> том, models/myexp_all.pt
../.venv/bin/modal volume get pomorkom-defects models/myexp_all.pt ../models/defect_final.pt   # затем записать порог в ck["thr"]
```

Одно обучение MiT-B2/3072 — около 7 минут и 0,15–0,2 $; расходы: `modal billing summary --for "this month"`
(собственный учёт в `runs/exp/ledger.jsonl` занижает на 10–30%).

## Что проверено (IoU на невиденных площадках, 298 фото, с постобработкой; шум между запусками около ±0,01)

| Вариант | IoU |
|---|---|
| ResNet34, 1536 px (локально / Modal) | 0,517 / 0,536 |
| 60 эпох вместо 30 | 0,536 |
| ConvNeXt-T: UPerNet / U-Net | 0,536 / 0,543 |
| разрешение 2304 / 3072 | 0,568 / 0,577 |
| MiT-B2, 1536 px | 0,567 |
| MiT-B2, 3072 px (итог; повторный запуск дал то же) | 0,605 |
| + открытые наборы по коррозии (30% фрагментов), ResNet34/3072 | 0,576 — без прироста |
| MiT-B2/1536 + dacl10k, SIFT-Bolt или MaVeCoDD (15–30% фрагментов, `ext_set`) | 0,556–0,573 против 0,580 — без прироста |
| MiT-B2/3072 и MiT-B4/3072 + все внешние наборы | без прироста; разброс между seed на 3072 px ±0,02 — сравнивать по 2+ seed |
| PVTv2-B2 / B3 (`tu-pvt_v2_b2`, `tu-pvt_v2_b3`), Apache-2.0, 3072 px, 2 seed | 0,618 / **0,636** против 0,614 у MiT-B2 |
| PVTv2-B2, 1536 px, 2 seed | 0,570 против 0,580 у MiT-B2; ConvNeXt-S, EfficientNetV2-S, RegNetY-032, CAFormer-S18 хуже |
| PVTv2-B2/1536 + аугментация `aug: photo / color / оба` (JPEG, шум, смаз; оттенок) | 0,552 / 0,556 / 0,519 против 0,570 — хуже, выключено |
| чистка фона моделью сцены upernet-convnext-large вместо tiny | без измеримой разницы |

## Заметки

- Разбиение на фолды — по площадкам (`site_of` в `common.py`), иначе качество завышается.
- `predict.py` берёт разрешение и порог из файла модели; `--min-area` задаётся в масштабе 1536 px. После модели убираются
  мелкие пятна и пятна, лежащие на фоне (`--no-bg-filter` отключает).
- Локальный `train.py` учит только при 1536 px; другие разрешения — через `modal_app.py`.
- Чистка фона (`scene.py`) — модель `openmmlab/upernet-convnext-tiny` (ADE20K); фон = небо, растительность, земля, человек.
  Разметка убирается при вероятности фона ≥ 0.9, при 0.5–0.9 не учитывается в обучении. Итоговая модель обучена на масках,
  очищенных вариантом large (`runs/scene_large`, `_mc2.npy`); по проверке это равноценно.
- Внешние наборы подключаются ключами `ext_share` и `ext_set` (`EXT_SETS` в `modal_app.py`); собираются в томе `modal_ext.py --what dacl|sift|mavecodd`.
  Скачанные копии — `Датасеты/Открытые наборы/`. Итоги — `Пайплайны/Сравнение моделей/внешние_наборы_2026-12-03.md`.
- `Датасеты/Открытые наборы/` — VT Corrosion Condition State (CC0), Corrosion in Industrial Complexes in Ostrava (CC BY 4.0).
- Не выводить содержимое `.env` в терминал (в т.ч. через `source`).

## Детекция болтовых соединений (`bolts/`)

Описание, лицензии и шаги воспроизведения — `Пайплайны/детекция_болтовых_соединений.md`. Объяснение устройства
с примерами — `Пайплайны/детекция_болтовых_соединений_объяснение.md`; при изменении моделей или порогов править оба файла. Своё окружение: `bolts/.venv`
(`uv pip install -r bolts/requirements.txt`), команды запускаются из `bolts/`.

- Распознавание: `.venv/bin/python predict.py "/путь/к/фото" [--mode ensemble|single] [--profile balanced|precision|recall]`.
  По умолчанию ансамбль (RF-DETR Medium 1600 + RF-DETR Large 1280 + D-FINE Large 1280); при сбое ансамбля работает одна
  модель `models/bolts_final.pth`. Состав и пороги — `models/bolts.json`.
- Проверка после правок кода распознавания: `.venv/bin/python check_test.py ensemble balanced` (точность 0,919,
  полнота 0,798) и `check_test.py single balanced` (0,890 / 0,802).
- После переобучения: `export_dfine.py` (веса D-FINE в папку), `run_split.py` (предсказания на valid),
  `thresholds.py` (пороги в `bolts.json`), затем `check_test.py`.
- Обучение — `modal_bolts.py` в Modal на L40S (эпоха в 2,8 раза быстрее L4 и дешевле); данные — `bolts.tar` в томе.
- Фото без файла разметки в `Датасеты/БолтовыеСоединения` — не пустые кадры, в обучение как фон их не брать.
- Лицензии: только модели с Apache-2.0 (RF-DETR N–L, D-FINE на COCO); Ultralytics YOLO (AGPL) не использовать.
- `rfdetr` закреплён на 1.9.4: версии 1.10+ требуют предрелизный пакет `torch-hungarian`.

## Классификация дефектов болтовых соединений (`cls/`)

Описание, лицензии и шаги воспроизведения — `Пайплайны/классификация_дефектов_болтов.md`. Разбор архитектуры и примеры —
`Пайплайны/классификация_дефектов_болтов_объяснение.md`. Своё окружение: `cls/.venv`
(`uv pip install -r cls/requirements.txt`), команды запускаются из `cls/`.

- **Коммерческое использование разрешено** (разрешено решением владельца проекта 04.12.2026; до этого было запрещено). Веса DINOv2 — Apache-2.0.
- **На локальной машине ничего не обучать** (требование владельца): обучение и сравнение сетей — только
  `modal_cls.py` в Modal на T4. Локально допустимы подготовка данных, подсчёт метрик и распознавание.
- Распознавание: `.venv/bin/python classify.py "/папка" [--boxes labels_детектора] [--mode ensemble|single] [--profile …]`.
  По умолчанию новая DINOv2 Base, она же запасная модель для прежнего ансамбля Large + Base. Состав и пороги — `models/cls.json`.
- Проверка после правок кода распознавания: `.venv/bin/python check_test.py single balanced` — числа должны
  совпасть с записанными в `cls.json` (выводятся в скобках).
- Одна картинка может лежать в нескольких папках-классах: задача — пять независимых «да/нет», не выбор одного класса.
- Готовое деление `train/val` в `Датасеты/Классификация` не использовать (пересекается); деление — `prep.py` по площадкам.
- Постановочные фото `IMG_####.jpeg` (ослабленный болт) — только в обучение, не в проверку.
- Внешние вырезки: `modal_cls.py::ext` (SDNET 2025 -> том `cls_ext/`), в обучение — `cfg {"ext": true, "ext_share": …}`;
  метка -1 = признак неизвестен. 03.12.2026 прироста не дали. Разброс между seed около ±0,01 F1 — сравнивать рецепты по 2–3 seed.
- `modal_cls.py::cv|final --gpu L4` — быстрее T4 (эпоха 12 с против 17 с) почти по той же цене запуска.
- При упаковке данных для Modal исключать `._*` (`COPYFILE_DISABLE=1 tar --exclude='._*'`).

## Веб-панель (`panel/`)

Описание, алгоритм отсева смазанных кадров и ограничения — `Пайплайны/веб_панель.md`. Своё окружение `panel/.venv`
(`uv pip install -r panel/requirements.txt`): зависимости детектора, классификатора и сегментации вместе со Streamlit.

- Запуск из корня: `bash start-panel.sh`.
- Одиночная DINOv2 Base и сегментация `models/defect_mitb2_1536.pt` для панели выбраны в эксперименте от 30.11.2026:
  `Пайплайны/Сравнение моделей/лёгкие_модели_2026-11-30.md`.
- `tracking.py` — слежение за соединениями между кадрами видео; `pipeline.cvat_archive` — архив «CVAT for images 1.1».
- `pipeline.py` импортирует `bolts/predict.py`, `cls/classify.py`, `autolabel/common.py` как есть; пороги и
  постобработку менять там, а не в панели.
- Проверка после правок: `streamlit.testing.v1.AppTest` с загрузкой фото и видео через `file_uploader[0].set_value`.
- Коммерческое использование разрешено с 04.12.2026 (классификатор — решение владельца, PVTv2 и детектор — Apache-2.0).
