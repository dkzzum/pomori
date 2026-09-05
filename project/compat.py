"""Регистрация классов, запиканных в веса классификаторов.

Бинарные модели обучались в Colab-ноутбуке, где кастомные классы жили в
`__main__`. Pickle внутри чекпойнта ссылается на них по этому пути, поэтому без
регистрации `YOLO(...)` падает с AttributeError.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AlbumentationsTransform:
    """Callable-обёртка над albumentations.Compose из обучающего ноутбука."""

    def __init__(self, train: bool = False, imgsz: int = 640,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        self.train = train
        self.imgsz = int(imgsz)
        self.transform = A.Compose([
            A.Resize(self.imgsz, self.imgsz),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])

    def __call__(self, img):
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return self.transform(image=arr)["image"]


class AlbumentationsClassificationDataset:
    pass


class AlbumentationsClassificationTrainer:
    pass


class LabelSmoothingClassificationLoss:
    label_smoothing = 0.1

    def __call__(self, preds, batch):
        import torch.nn.functional as F

        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean",
                               label_smoothing=self.label_smoothing)
        return loss, loss.detach()


_REGISTERED = (
    AlbumentationsTransform,
    AlbumentationsClassificationDataset,
    AlbumentationsClassificationTrainer,
    LabelSmoothingClassificationLoss,
)


def register_custom_classes() -> None:
    """Кладёт классы в `__main__`, чтобы unpickle весов проходил.

    Streamlit подменяет `sys.modules["__main__"]` на модуль скрипта уже после
    импортов, поэтому регистрацию нужно повторять непосредственно перед каждой
    загрузкой весов, а не один раз при импорте.
    """
    main = sys.modules.get("__main__")
    if main is None:
        return
    for cls in _REGISTERED:
        setattr(main, cls.__name__, cls)
