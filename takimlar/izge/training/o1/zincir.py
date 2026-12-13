"""Kartta CPU üzerinde sadece dedektörün gerçekten bulduğu kırpımları sınıflandır."""

import argparse
import json
import hashlib
import sys
from pathlib import Path
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from durus import Durus
from yama import patch


def run(source, images, model):
    cv2.setNumThreads(1)
    raw = json.loads(source.read_text())
    runtime = Durus(model)
    classes = {}
    times = []
    for key, boxes in raw["pred"].items():
        if not (key.startswith("Z1-") and key[3:].isdigit()):
            raise ValueError("Kimlik")
        im = cv2.imread(str(images / (key + ".jpg")))
        if im is None:
            raise ValueError("Eksik açık görüntü")
        classes[key] = []
        for *box, score in boxes:
            start = time.perf_counter_ns()
            p = runtime.predict(patch(im, box))
            times.append((time.perf_counter_ns() - start) / 1e6)
            classes[key].append(int(p.argmax()))
    result = dict(
        posture_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        detector_file_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        detector_sha256=raw["meta"]["sha256"],
        providers=runtime.providers,
        crops=len(times),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        classes=classes,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("source", "images", "model"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.source, a.images, a.model)
