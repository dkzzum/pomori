"""
Удаляет дубликаты фото по имени файла из папок датасета.

При совпадении имён файлов в нескольких папках оставляет первую найденную копию,
остальные перемещает в указанную папку (или удаляет).

Использование:
  python remove_duplicates.py                     # переместить дубли в ./duplicates
  python remove_duplicates.py --dest /path/to/dir # переместить дубли в указанную папку
  python remove_duplicates.py --delete            # удалить дубли без перемещения
"""

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE = Path(__file__).parent

CLASS_DIRS = [
    "Коррозия болта",
    "Коррозия гайки",
    "Недостаточно витков",
    "Незатянутый болт",
    "Нормальныне",
    "Отсутствие контргайки",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def collect_files() -> dict[str, list[tuple[str, Path]]]:
    """Группирует файлы по имени. Возвращает {имя: [(папка, путь), ...]}."""
    by_name: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for folder_name in CLASS_DIRS:
        folder = SOURCE / folder_name
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                by_name[f.name].append((folder_name, f))
    return by_name


def main():
    parser = argparse.ArgumentParser(description="Удаление дубликатов по имени файла")
    parser.add_argument(
        "--dest", type=str, default=str(SOURCE / "duplicates"),
        help="Папка для перемещения дубликатов (по умолчанию ./duplicates)",
    )
    parser.add_argument(
        "--delete", action="store_true",
        help="Удалять дубликаты вместо перемещения",
    )
    args = parser.parse_args()

    by_name = collect_files()

    duplicates = {name: paths for name, paths in by_name.items() if len(paths) > 1}
    unique = {name: paths for name, paths in by_name.items() if len(paths) == 1}

    if not duplicates:
        print("Дубликатов не найдено.")
        print(f"Всего уникальных файлов: {sum(len(v) for v in unique.values())}")
        return

    dest = Path(args.dest)
    if not args.delete:
        dest.mkdir(parents=True, exist_ok=True)

    removed = 0
    for name, entries in sorted(duplicates.items()):
        # Оставляем первый файл, остальные — дубли
        keep_folder, keep_path = entries[0]
        dups = entries[1:]

        for folder_name, dup_path in dups:
            if args.delete:
                dup_path.unlink()
                action = "удалён"
            else:
                # Добавляем имя папки-источника к имени, чтобы избежать коллизий
                dest_name = f"{folder_name}__{name}"
                shutil.move(str(dup_path), str(dest / dest_name))
                action = "перемещён"
            removed += 1
            print(f"[{action}] {folder_name}/{name} → дубль файла из {keep_folder}/")

    print("=" * 60)
    print(f"Дубликатов найдено: {removed}")
    print(f"Уникальных файлов осталось: {sum(len(v) for v in unique.values()) + len(duplicates)}")


if __name__ == "__main__":
    main()
