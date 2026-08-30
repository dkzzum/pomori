"""
Двухэтапная предразметка ржавчины на вышках сотовой связи.

Этап 1: маска вышки (исключаем небо, зелень, фон)
Этап 2: маска ржавчины внутри маски вышки (по цвету)

На выходе:
  - YOLO-совместимые аннотации в папке labels/
  - Визуализации для проверки в папке viz/
"""

import cv2
import numpy as np
import os
import argparse
from pathlib import Path


# ============================================================
# КОНФИГУРАЦИЯ — вот что можно крутить
# ============================================================

# --- Этап 1: маска вышки ---

# Небо: высокая яркость (V), низкая насыщенность (S), сине-голубые тона (H)
SKY_LOWER = np.array([85, 0, 140])
SKY_UPPER = np.array([140, 90, 255])

# Растительность: зелёные тона
GREEN_LOWER = np.array([30, 20, 15])
GREEN_UPPER = np.array([90, 255, 255])

# Серый металл вышки: низкая насыщенность, не слишком тёмный
METAL_LOWER = np.array([0, 0, 50])
METAL_UPPER = np.array([180, 55, 255])

# Canny-пороги для рёбер (решётчатая структура вышки)
CANNY_LOW = 50
CANNY_HIGH = 150

# Размер ядра для «раздувания» рёбер (чем больше, тем шире захват структуры)
EDGE_DILATE_KERNEL = 15
EDGE_DILATE_ITER = 1

# Морфология для очистки маски вышки
TOWER_CLOSE_KERNEL = 5
TOWER_OPEN_KERNEL = 5


# --- Этап 2: маска ржавчины ---

# Оранжево-коричневый диапазон ржавчины в HSV
RUST_LOWER = np.array([5, 60, 40])
RUST_UPPER = np.array([22, 255, 220])

# Минимальная площадь связной области ржавчины (в пикселях)
# Всё что меньше — шум, отбрасываем
RUST_MIN_AREA = 50


# ============================================================
# ЛОГИКА
# ============================================================

def build_tower_mask(img: np.ndarray) -> np.ndarray:
    """
    Этап 1: построить маску вышки.
    Идея: вышка = серый металл + высокая плотность рёбер,
    но НЕ небо и НЕ зелень.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Что НЕ вышка
    sky = cv2.inRange(hsv, SKY_LOWER, SKY_UPPER)
    green = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

    # Что МОЖЕТ быть вышкой
    metal = cv2.inRange(hsv, METAL_LOWER, METAL_UPPER)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    kernel = np.ones((EDGE_DILATE_KERNEL, EDGE_DILATE_KERNEL), np.uint8)
    edge_dense = cv2.dilate(edges, kernel, iterations=EDGE_DILATE_ITER)

    # Объединяем: металл ИЛИ рёбра
    tower = cv2.bitwise_or(metal, edge_dense)

    # Вычитаем небо и зелень
    tower = cv2.bitwise_and(tower, cv2.bitwise_not(sky))
    tower = cv2.bitwise_and(tower, cv2.bitwise_not(green))

    # Морфологическая очистка
    k_close = np.ones((TOWER_CLOSE_KERNEL, TOWER_CLOSE_KERNEL), np.uint8)
    k_open = np.ones((TOWER_OPEN_KERNEL, TOWER_OPEN_KERNEL), np.uint8)
    tower = cv2.morphologyEx(tower, cv2.MORPH_CLOSE, k_close)
    tower = cv2.morphologyEx(tower, cv2.MORPH_OPEN, k_open)

    return tower


def build_rust_mask(img: np.ndarray, tower_mask: np.ndarray) -> np.ndarray:
    """
    Этап 2: найти ржавчину внутри маски вышки.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Цветовой порог
    rust = cv2.inRange(hsv, RUST_LOWER, RUST_UPPER)

    # Ограничиваем маской вышки
    rust = cv2.bitwise_and(rust, rust, mask=tower_mask)

    # Убираем мелкий шум
    rust = cv2.morphologyEx(rust, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Убираем слишком мелкие связные области
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(rust, connectivity=8)
    clean = np.zeros_like(rust)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= RUST_MIN_AREA:
            clean[labels == lbl] = 255

    return clean


def mask_to_yolo_polygons(mask: np.ndarray, img_w: int, img_h: int) -> list[list[float]]:
    """
    Конвертировать бинарную маску в список YOLO-полигонов.
    Каждый полигон: [x1, y1, x2, y2, ...] в нормализованных координатах (0..1).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        # Упрощаем контур (сокращает число точек в ~3-5 раз)
        epsilon = 0.002 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            continue
        poly = []
        for pt in approx:
            x, y = pt[0]
            poly.append(x / img_w)
            poly.append(y / img_h)
        polygons.append(poly)
    return polygons


def save_yolo_label(polygons: list[list[float]], out_path: str, class_id: int = 0):
    """
    Сохранить полигоны в YOLO segmentation формате:
    class_id x1 y1 x2 y2 ... xn yn
    """
    with open(out_path, 'w') as f:
        for poly in polygons:
            line = f"{class_id} " + " ".join(f"{v:.6f}" for v in poly)
            f.write(line + "\n")


def draw_overlay(img_rgb: np.ndarray, tower_mask: np.ndarray, rust_mask: np.ndarray) -> np.ndarray:
    """Нарисовать визуализацию: tower (синий) + rust (красный)."""
    overlay = img_rgb.copy()
    # Tower — синий
    overlay[tower_mask > 0] = (overlay[tower_mask > 0] * 0.7 + np.array([255, 100, 0]) * 0.3).astype(np.uint8)
    # Rust — красный
    overlay[rust_mask > 0] = [255, 0, 0]
    return cv2.addWeighted(img_rgb, 0.5, overlay, 0.5, 0)


def process_one(img_path: str, out_labels: str, out_viz: str, save_viz: bool = True):
    """
    Обработать одно изображение: маска вышки → маска ржавчины → YOLO + визуализация.
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"  [SKIP] Не удалось прочитать: {img_path}")
        return None

    h, w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Этап 1
    tower = build_tower_mask(img)

    # Этап 2
    rust = build_rust_mask(img, tower)

    # Конвертация в полигоны
    polygons = mask_to_yolo_polygons(rust, w, h)

    # Сохранение YOLO-лейбла
    stem = Path(img_path).stem
    save_yolo_label(polygons, os.path.join(out_labels, stem + ".txt"))

    # Визуализация
    if save_viz:
        viz = draw_overlay(img_rgb, tower, rust)
        viz_bgr = cv2.cvtColor(viz, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_viz, stem + ".jpg"), viz_bgr)

    stats = {
        "filename": os.path.basename(img_path),
        "tower_pct": 100 * np.count_nonzero(tower) / (w * h),
        "rust_pct": 100 * np.count_nonzero(rust) / (w * h),
        "polygons": len(polygons),
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Предразметка ржавчины на вышках")
    parser.add_argument("--input", default="Фото для датастеа", help="Папка с исходными фото")
    parser.add_argument("--labels", default="labels_pre", help="Куда сохранять YOLO-лейблы")
    parser.add_argument("--viz", default="viz_pre", help="Куда сохранять визуализации")
    parser.add_argument("--no-viz", action="store_true", help="Не сохранять визуализации")
    parser.add_argument("--ext", default=".jpg,.jpeg,.png,.JPG,.JPEG,.PNG", help="Расширения через запятую")
    args = parser.parse_args()

    os.makedirs(args.labels, exist_ok=True)
    os.makedirs(args.viz, exist_ok=True)

    exts = tuple(args.ext.split(","))
    files = sorted([
        f for f in os.listdir(args.input)
        if f.endswith(exts) and not f.startswith(".")
    ])

    print(f"Найдено изображений: {len(files)}")
    print(f"Лейблы → {args.labels}/")
    print(f"Визуализации → {args.viz}/")
    print()

    total_rust = 0
    total_empty = 0

    for i, fname in enumerate(files):
        path = os.path.join(args.input, fname)
        result = process_one(path, args.labels, args.viz, save_viz=not args.no_viz)

        if result is None:
            continue

        total_rust += result["rust_pct"]
        if result["polygons"] == 0:
            total_empty += 1

        if (i + 1) % 50 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {fname[:50]}... "
                  f"tower={result['tower_pct']:.1f}% rust={result['rust_pct']:.2f}% polys={result['polygons']}")

    print()
    print(f"Готово. Обработано: {len(files)}")
    print(f"Средний % ржавчины: {total_rust/len(files):.2f}%")
    print(f"Изображений без ржавчины: {total_empty}")

    # Подсказка
    print()
    print("=" * 60)
    print("ЧТО ДАЛЬШЕ:")
    print("1. Просмотри viz_pre/ — проверь, что маски адекватны")
    print("2. Подкрути конфиг в начале скрипта (SKY_LOWER и т.д.)")
    print("3. Перенеси лейблы в свой YOLO-датасет")
    print("4. Разметь вручную то, что OpenCV пропустил или напутал")
    print("=" * 60)


if __name__ == "__main__":
    main()
