import os
from PIL import Image

IMAGES_DIR = '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/новые соединения/Фото'
LABELS_DIR = '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/новые соединения/Лейблы/task_2312879_annotations_2026_06_08_23_09_48_ultralytics yolo detection 1.0/labels/train'
OUTPUT_DIR = '/Users/danila/PycharmProjects/DIPLOM/pomorcom/datasets/новые соединения/новые болты'

os.makedirs(OUTPUT_DIR, exist_ok=True)

for file in os.listdir(LABELS_DIR):
    if not file.endswith('.txt'):
        continue

    base_name = os.path.splitext(file)[0]

    # Ищем соответствующее изображение
    image_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
        candidate = os.path.join(IMAGES_DIR, base_name + ext)
        if os.path.exists(candidate):
            image_path = candidate
            break

    if image_path is None:
        print(f"Изображение не найдено для {file}")
        continue

    with open(os.path.join(LABELS_DIR, file), 'r') as f:
        lines = f.readlines()

    crop_index = 0
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue

        label = parts[0]
        if label != '0':
            continue

        # YOLO: x_center y_center width height (нормализованные 0–1)
        x_center = float(parts[1])
        y_center = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])

        with Image.open(image_path) as img:
            img_w, img_h = img.size

            # Переводим в пиксели
            abs_x = x_center * img_w
            abs_y = y_center * img_h
            abs_w = w * img_w
            abs_h = h * img_h

            left = max(0, int(abs_x - abs_w / 2))
            top = max(0, int(abs_y - abs_h / 2))
            right = min(img_w, int(abs_x + abs_w / 2))
            bottom = min(img_h, int(abs_y + abs_h / 2))

            if left >= right or top >= bottom:
                print(f"Пустая обрезка для {file}, пропускаем")
                continue

            cropped = img.crop((left, top, right, bottom)).convert('RGB')
            out_name = f"{base_name}_crop_{crop_index}.jpg"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            cropped.save(out_path)
            print(f"Сохранено: {out_path}")
            crop_index += 1
