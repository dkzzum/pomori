#!/usr/bin/env python3
"""
pomorcom — Каскадная система детекции дефектов болтовых соединений.

Модели:
  1. Детекция болтового соединения (YOLO26n)
  2. Классификация дефектов (YOLO26n-cls)

Запуск обучения:
  python -m src.train_pipeline                  # обе модели
  python -m src.train_detection                 # только детекция
  python -m src.train_classify                  # только классификация

Конвертация данных:
  python -m src.util.yolo_to_classif            # YOLO bbox → classif folders
"""


def main():
    print("pomorcom — Детекция дефектов болтовых соединений")
    print()
    print("Запуск обучения:")
    print("  python -m src.train_pipeline          # обе модели")
    print("  python -m src.train_detection         # только детекция")
    print("  python -m src.train_classify          # только классификация")
    print()
    print("Конвертация данных:")
    print("  python -m src.util.yolo_to_classif")


if __name__ == "__main__":
    main()
