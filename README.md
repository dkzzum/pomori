# pomorcom

Автоматизированная система обнаружения и классификации дефектов болтовых
соединений на металлических опорах операторов сотовой связи.

На вход подаётся фотография опоры — на выходе список найденных болтовых
соединений и, для каждого, набор обнаруженных дефектов (мультилейбл: на одном
соединении может быть несколько дефектов одновременно, либо «норма»).

## Архитектура

Каскад: детекция (1 модель) → классификация (ансамбль из 5 бинарных моделей).

```
Фото → [Модель 1: Детекция] → bbox болтовых соединений
                                     │
                             [кроп каждого bbox]
                                     │
        [Модель 2: ансамбль 5 бинарных «дефект-X vs норма»] → набор дефектов
```

### Модель 1 — Детекция (YOLO26n)
Находит болтовые соединения на полном кадре и возвращает bounding box каждого.
Два класса:

| id | Класс |
|----|-------|
| 0  | Болтовое соединение |
| 1  | Отсутствие болта |

### Модель 2 — Классификация: ансамбль бинарных моделей (YOLO26n-cls)
Вместо одной 6-классовой модели — **5 отдельных бинарных классификаторов**, по одному
на дефект, каждый решает простую задачу «дефект-X vs норма». На инференсе кроп
прогоняется через все 5; срабатывают те, чья вероятность ≥ порога (мультилейбл). Если
не сработал ни один — соединение считается «нормой». Пять дефектов:

| Класс (бинарная модель) | Описание |
|-------------------------|----------|
| `bolt_corrosion`       | Коррозия болта |
| `nut_corrosion`        | Коррозия гайки |
| `insufficient_threads` | Недостаточно витков |
| `loose_bolt`           | Незатянутый болт (мало данных — экспериментальный) |
| `missing_lock_nut`     | Отсутствие контргайки |

Бинарная декомпозиция устойчивее на малых несбалансированных данных и естественно
поддерживает несколько дефектов на одном соединении. Старый один 6-классовый
классификатор остаётся доступен флагом `--multiclass`.

> **Риск (документирован):** негативы каждой модели — только `normal`, поэтому кроп
> чужого дефекта для модели вне обучающего распределения и возможен cross-firing
> (особенно общая «ржавчина» между `bolt_corrosion` и `nut_corrosion`). Измеряется
> матрицей cross-firing в `--eval-binary`; лечится подбором порога или сменой состава
> негативов (`EXTRA_NEGATIVE_DEFECTS` в `src/util/make_binary_datasets.py`).

## Стек технологий

| Компонент | Технология |
|-----------|------------|
| ML-фреймворк | PyTorch 2.12 |
| Архитектура  | Ultralytics YOLO26 (n/s) |
| Инференс     | MPS (Apple Silicon) / CUDA / CPU |
| Язык         | Python 3.14 |
| Аугментация  | Pillow, NumPy |

Устройство выбирается автоматически (`src/config.py` → `get_device()`):
MPS → CUDA → CPU.

## Структура проекта

```
pomorcom/
├── main.py                  # справка по командам
├── requirements.txt
├── src/
│   ├── config.py            # пути, авто-выбор устройства, гиперпараметры
│   ├── train_detection.py   # обучение Модели 1 (детекция соединений)
│   ├── train_classify.py    # обучение Модели 2 (--binary: ансамбль / иначе 6 классов)
│   ├── train_pipeline.py    # последовательный запуск обучения обеих моделей
│   ├── test_cascade.py      # каскадный инференс, оценка каскада, --eval-binary
│   └── util/                # утилиты подготовки данных
│       ├── make_binary_datasets.py# dataset_classif → бинарные датасеты (симлинки)
│       ├── yolo_to_classif.py    # YOLO bbox → папки классификации
│       ├── restructure_classif.py# реструктуризация в YOLO-cls формат
│       ├── split_classif.py      # стратифицированный train/val сплит классификации
│       ├── split_train_test.py   # train/test сплит YOLO-датасета
│       ├── stratified_split.py   # стратифицированный сплит
│       ├── augment.py            # примитивы аугментации (шум и т.п.)
│       ├── augment_classif.py    # балансировка классов аугментацией
│       ├── equal.py              # вспомогательная обработка меток
│       └── cut_new.py            # нарезка новых кропов
├── weights/                 # предобученные веса YOLO (.pt)
├── datasets/                # датасеты (не в git)
│   ├── dataset_soed_bolt/   # Модель 1: детекция соединений (YOLO формат)
│   ├── dataset_classif/     # Модель 2: классификация (папки по классам)
│   ├── dataset_binary/      # Модель 2: бинарные датасеты (симлинки на dataset_classif)
│   └── for_test/            # фото для проверки каскада
└── outputs/
    └── runs/                # артефакты обучения
        ├── soed_bolt_detect-*/    # модель детекции
        └── bolt_binary_<defect>/  # бинарные классификаторы (по одному на дефект)
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Использование

### Каскадный инференс (мультилейбл, бинарный ансамбль по умолчанию)
```bash
python -m src.test_cascade --source datasets/for_test/
python -m src.test_cascade --source photo.jpg --threshold 0.4            # единый порог
python -m src.test_cascade --source photo.jpg --thresholds loose_bolt=0.7 nut_corrosion=0.45
python -m src.test_cascade --source photo.jpg --multiclass               # старый 6-классовый
```
По умолчанию используются веса:
- детекция: последний прогон `outputs/runs/soed_bolt_detect*`
- классификация: последние прогоны `outputs/runs/bolt_binary_<defect>*` (все 5)

Детекция переопределяется `--det-model`; корень бинарных весов — `--binary-dir`.
Пороги срабатывания на дефект — в `src/config.py` (`BINARY_THRESHOLDS`).

### Подготовка бинарных датасетов

Из готового `dataset_classif` (папки по классам) собираются 5 двухклассовых
датасетов «дефект-X vs норма» симлинками (папка `normal` переиспользуется):

```bash
python -m src.util.make_binary_datasets                    # все дефекты
python -m src.util.make_binary_datasets --defects loose_bolt
```

### Обучение

```bash
# Бинарный ансамбль (все 5 моделей)
python -m src.train_classify --binary
python -m src.train_classify --binary --epochs 5           # короткий smoke
python -m src.train_classify --binary --defects nut_corrosion

# Детекция
python -m src.train_detection --epochs 150 --batch 8

# Старый один 6-классовый классификатор
python -m src.train_classify --epochs 150 --batch 8
```

Гиперпараметры по умолчанию (`src/config.py`): классификатор `epochs=150`,
`imgsz=640`; детекция `imgsz=1280`. Batch подбирается под устройство.

### Оценка качества

```bash
# Честные per-defect P/R/F1 классификатора + свип порога + матрица cross-firing
python -m src.test_cascade --eval-binary

# Сквозная оценка каскада (детекция по IoU + распределение дефектов)
python -m src.test_cascade --eval datasets/dataset_soed_bolt
```

`--eval-binary` считает метрики на размеченных кропах `dataset_classif/val` — это
единственный источник честной оценки классификатора (в каскадной оценке GT по
дефектам нет). Свип печатает готовый словарь `BINARY_THRESHOLDS` для вставки в конфиг.

## Датасеты

### `dataset_soed_bolt` — детекция (Модель 1)
YOLO-формат: `images/{train,test}`, `labels/{train,test}`, списки в
`train.txt` / `test.txt`, конфиг `data.yaml`. ~432 train / 86 val.

### `dataset_classif` — классификация (Модель 2)
Папки по классам внутри `train/` и `val/`. Распределение:

| Класс | train | val |
|-------|------:|----:|
| missing_lock_nut     | 184 | 28 |
| normal               | 130 | 14 |
| bolt_corrosion       |  90 | 19 |
| insufficient_threads |  57 |  7 |
| nut_corrosion        |  49 |  9 |
| loose_bolt           |  13 |  4 |

> Датасет несбалансирован; `loose_bolt` сильно недопредставлен. Для
> балансировки используется `src/util/augment_classif.py`.

## Примечания

- `datasets/`, `weights/`, `outputs/` и `.venv/` исключены из git (см.
  `.gitignore`) из-за размера.
- Индекс положительного класса каждой бинарной модели определяется на инференсе
  из `model.names` (`_positive_index` в `src/test_cascade.py`), а не хардкодится:
  ultralytics нумерует классы по алфавиту имён папок, поэтому для `{bolt_corrosion,
  normal}` позитив = 0, а для `{normal, nut_corrosion}` позитив = 1.
- `dataset_binary/` — симлинки на `dataset_classif/`; пересобирается скриптом
  `make_binary_datasets`, в git не хранится.
