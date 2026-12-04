"""Сохранить обученные веса D-FINE (.pt из Modal) в папку для predict.py: python export_dfine.py models/dfine_l1280.pt models/dfine_l1280"""
import sys

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

BASE = "ustc-community/dfine-large-coco"


def main(src, dst):
    model = AutoModelForObjectDetection.from_pretrained(BASE, num_labels=2, id2label={0: "bolt", 1: "missing_bolt"},
                                                        label2id={"bolt": 0, "missing_bolt": 1}, ignore_mismatched_sizes=True)
    model.load_state_dict(torch.load(src, map_location="cpu"), strict=True)
    model.save_pretrained(dst)
    AutoImageProcessor.from_pretrained(BASE).save_pretrained(dst)
    print("сохранено:", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
