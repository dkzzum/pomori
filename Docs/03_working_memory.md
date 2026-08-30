# Рабочая память

Этот файл нужно обновлять при любых переделках проекта.

## Что это за проект

- Каскад для детекции и классификации дефектов болтовых соединений.
- Первый этап - детекция соединений.
- Второй этап - классификация дефектов на кропах.
- По умолчанию классификация мульти-лейбл через 5 бинарных моделей.

## Источник правды

- `src/config.py` - пути, пороги, модели, гиперпараметры, выбор устройства.
- `src/train_detection.py` - обучение детекции.
- `src/train_classify.py` - обучение классификации.
- `src/test_cascade.py` - инференс и оценка.

## Важные пути

- `datasets/dataset_soed_bolt` - датасет детекции.
- `datasets/dataset_classif` - датасет классификации.
- `datasets/dataset_binary` - бинарные датасеты one-vs-rest.
- `datasets/for_test` - картинки для проверки каскада.
- `weights/` - базовые веса YOLO.
- `outputs/runs/` - результаты обучения.

## Команды, которые чаще всего нужны

```bash
python -m src.train_detection
python -m src.train_classify --binary
python -m src.test_cascade --source datasets/for_test/
python -m src.test_cascade --eval-binary
python -m src.util.make_binary_datasets
python -m src.util.split_train_test datasets/dataset_soed_bolt
python -m src.util.split_classif datasets/dataset_classif
```

## Конфигурация, которую нельзя ломать без проверки

- Пороги бинарных моделей в `BINARY_THRESHOLDS`.
- Логика поиска последних весов через `latest_run_weights()`.
- Автовыбор устройства `MPS -> CUDA -> CPU`.
- Альбументации и патч label smoothing в `src/util/albu_classify.py`.

## Риски и хвосты

- `loose_bolt` сильно недопредставлен, у него повышенный риск переобучения.
- Негативы бинарных моделей по умолчанию состоят только из `normal`, поэтому возможен cross-firing.
- `src/util/yolo_to_classif.py` использует отдельный путь `datasets/dataset_bolt`, его надо перепроверять перед применением.
- `augment_classif.py` и `augment.py` - старые статические аугментации, основной путь сейчас - аугментация на лету.

## Как обновлять эту память после правок

После изменения проекта сюда нужно дописывать:

- что поменялось в архитектуре;
- какие скрипты стали основными, а какие устарели;
- какие команды теперь правильные;
- какие параметры в `src/config.py` были изменены;
- какие датасеты/пути появились или исчезли;
- какие риски или ограничения появились.

## Краткий статус

- Основной путь сейчас: `split_*` -> `make_binary_datasets` -> `train_*` -> `test_cascade`.
- Рабочий режим по умолчанию: бинарный ансамбль + каскадный инференс.

