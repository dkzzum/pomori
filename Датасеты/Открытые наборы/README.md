# Открытые наборы

Скачаны для проверки, помогают ли внешние данные нашим моделям. Исходные архивы не изменялись;
подготовка (маски, вырезки) повторяется скриптами `autolabel/modal_ext.py` и `cls/modal_cls.py::ext`
прямо в томе Modal `pomorkom-defects`. Результаты проверок —
[`Пайплайны/Сравнение моделей/внешние_наборы_2026-12-03.md`](../../Пайплайны/Сравнение%20моделей/внешние_наборы_2026-12-03.md).

| Папка / файл | Набор и источник | Лицензия | Что используется |
|---|---|---|---|
| `vt_corrosion.zip` | [Corrosion Condition State Semantic Segmentation](https://data.lib.vt.edu/articles/dataset/Corrosion_Condition_State_Semantic_Segmentation_Dataset/16624663), 440 фото мостов | CC0 | маски коррозии, `ext_set: ext` |
| `ostrava.zip` | [Corrosion in Industrial Complexes in Ostrava](https://zenodo.org/records/11235637), 105 фото | CC BY 4.0 | маски коррозии, `ext_set: ext` |
| `dacl10k_rust/ext_dacl.tar` | [dacl10k](https://github.com/phiyodr/dacl10k-toolkit) через зеркало [Voxel51/dacl10k](https://huggingface.co/datasets/Voxel51/dacl10k): 3915 фото с классом `Rust`, уже с масками (Rust = 1, Weathering = 255), до 1536 px | CC BY-NC 4.0 | `ext_set: dacl_rust`, `dacl_rust_metal` |
| `SIFT-Bolt/surface_defects.zip` | [SIFT-Bolt](https://github.com/JunlongCode/SIFT-Bolt), «Surface defects»: 5167 фото стальных мостов, полигоны YOLO (0 — коррозия, 1 — трещина, 2 — отслоение покрытия) | только исследования и обучение | 1083 фото с коррозией или отслоением, `ext_set: sift`, `sift_spalling` |
| `MaVeCoDD/` | [MaVeCoDD](https://data.mendeley.com/datasets/ry392rp8cj/1): корпуса судов, `raw/` и `labeled/` (непочернённая часть — коррозия) | CC BY 4.0 | 73 пары, `ext_set: mavecodd` |
| `SDNET2025/Dataset.zip` | [SDNET 2025](https://data.mendeley.com/datasets/cxnj6cp4rb/1): болтовые соединения, рамки ослабленных и отсутствующих болтов (SHA-256 сверен) | CC BY 4.0 | 521 вырезка ослабленных болтов для классификатора, `cfg: {"ext": true}` |

Не скачаны: «Bolt object detection» и «Bolt segmentation» из SIFT-Bolt (85 и 33 ГБ; рамки отдельных
болтов, а наш детектор ищет соединения), Bolt rotation (10,6 ГБ лабораторных фото без нужной разметки),
SAFE-Net (только рамки, без масок), наборы Roboflow (нужен ключ API) и metal-dacl (ссылка на данные не найдена).
