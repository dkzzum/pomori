from types import MethodType

import cv2
import numpy as np
import torch

MODEL_ID = "openmmlab/upernet-convnext-tiny"
BACKGROUND = {"sky", "tree", "grass", "plant", "earth", "person", "road", "sidewalk", "mountain", "field", "sand",
              "path", "dirt track", "hill", "rock", "land", "flower", "palm"}
SIDE = 640
_state = {}


def _mps_pool(layer, x):
    size = layer.output_size
    if isinstance(size, int):
        size = (size, size)
    # MPS only implements adaptive pooling when the input divides evenly.
    if any(out and dim % out for dim, out in zip(x.shape[-2:], size)):
        return torch.nn.functional.adaptive_avg_pool2d(x.cpu(), size).to(x.device)
    return torch.nn.functional.adaptive_avg_pool2d(x, size)


def load_background(device="cpu"):
    from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

    device = torch.device(device)
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = UperNetForSemanticSegmentation.from_pretrained(MODEL_ID).to(device).eval()
    if device.type == "mps":
        for layer in model.modules():
            if isinstance(layer, torch.nn.AdaptiveAvgPool2d):
                layer.forward = MethodType(_mps_pool, layer)
    names = model.config.id2label
    missing = BACKGROUND - set(names.values())
    assert not missing, missing
    return {"proc": proc, "model": model, "bg": [i for i, n in names.items() if n in BACKGROUND], "device": device}


@torch.no_grad()
def background_prob(img, state=None):
    """Вероятность того, что пиксель — фон (небо, растительность, земля, человек), в размере img."""
    if state is None:
        if not _state:
            _state.update(load_background())
        state = _state
    k = min(1.0, SIDE / max(img.shape[:2]))
    small = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    inputs = state["proc"](images=small, return_tensors="pt", do_resize=False).to(state["device"])
    logits = state["model"](**inputs).logits
    p = logits.softmax(1)[0, state["bg"]].sum(0).cpu().numpy()
    return cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
