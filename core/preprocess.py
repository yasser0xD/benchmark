import cv2
import numpy as np
import time


def preprocess_for_model(face, model_name):
    configs = {
        "mobilefacenet": {"size": (112, 112), "format": "nchw", "mean": 0.0, "std": 1.0},
        "facenet": {"size": (160, 160), "format": "nhwc", "mean": 127.5, "std": 127.5},
        "arcface": {"size": (112, 112), "format": "nhwc", "mean": 0.0, "std": 1.0},
    }
    cfg = configs.get(model_name, configs["mobilefacenet"])
    size = cfg["size"]
    mean, std, fmt = cfg["mean"], cfg["std"], cfg["format"]

    t0 = time.perf_counter()
    resized = cv2.resize(face, size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = ((rgb.astype(np.float32) - mean) / std).astype(np.float32)

    if fmt == "nchw":
        tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
    else:
        tensor = normalized[np.newaxis, ...]

    return tensor, (time.perf_counter() - t0) * 1000
