"""
Разбивает датасет на train/val для 5 бинарных классификаторов:
  дефект vs норма

Структура выхода:
  dataset_split/<имя_модели>/
      train/
          defect/
          normal/
      val/
          defect/
          normal/
"""

import shutil
import random
from pathlib import Path

SEED = 42
VAL_RATIO = 0.2
SOURCE = Path(__file__).parent
OUTPUT = SOURCE / "dataset_split"

NORMAL_CLASS = "Нормальныне"

DEFECT_CLASSES = [
    "Коррозия болта",
    "Коррозия гайки",
    "Недостаточно витков",
    "Незатянутый болт",
    "Отсутствие контргайки",
]

EXCLUDE = {"Не понятно", "Неправильно обрезанные", "dataset_split", ".mimocode"}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def collect_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMG_EXTS
    )


def split_and_copy(
    defect_name: str,
    defect_images: list[Path],
    normal_images: list[Path],
):
    random.shuffle(defect_images)
    random.shuffle(normal_images)

    n_defect_val = max(1, int(len(defect_images) * VAL_RATIO))
    n_normal_val = max(1, int(len(normal_images) * VAL_RATIO))

    defect_val = defect_images[:n_defect_val]
    defect_train = defect_images[n_defect_val:]
    normal_val = normal_images[:n_normal_val]
    normal_train = normal_images[n_normal_val:]

    model_dir = OUTPUT / defect_name

    for split, defect_imgs, normal_imgs in [
        ("train", defect_train, normal_train),
        ("val", defect_val, normal_val),
    ]:
        defect_dst = model_dir / split / "defect"
        normal_dst = model_dir / split / "normal"
        defect_dst.mkdir(parents=True, exist_ok=True)
        normal_dst.mkdir(parents=True, exist_ok=True)

        for img in defect_imgs:
            shutil.copy2(img, defect_dst / img.name)
        for img in normal_imgs:
            shutil.copy2(img, normal_dst / img.name)

    return len(defect_train), len(defect_val), len(normal_train), len(normal_val)


def main():
    random.seed(SEED)

    normal_dir = SOURCE / NORMAL_CLASS
    normal_images = collect_images(normal_dir)

    if not normal_images:
        print(f"Ошибка: в папке '{NORMAL_CLASS}' нет изображений")
        return

    print(f"Нормальные изображения: {len(normal_images)}")
    print("=" * 60)

    for defect_name in DEFECT_CLASSES:
        defect_dir = SOURCE / defect_name
        if not defect_dir.exists():
            print(f"[ПРОПУСК] '{defect_name}' — папка не найдена")
            continue

        defect_images = collect_images(defect_dir)
        if not defect_images:
            print(f"[ПРОПУСК] '{defect_name}' — нет изображений")
            continue

        dt, dv, nt, nv = split_and_copy(defect_name, defect_images, normal_images)
        print(
            f"[OK] {defect_name}: "
            f"defect(train={dt}, val={dv}), "
            f"normal(train={nt}, val={nv})"
        )

    print("=" * 60)
    print(f"Готово! Результат в: {OUTPUT}")


if __name__ == "__main__":
    main()
