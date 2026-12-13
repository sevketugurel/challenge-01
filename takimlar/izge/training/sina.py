"""Donmuş ONNX modeli için tüm kutular ve gruplar bazında test."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from durus import Durus, scores
from egit import load_data
from envanter import read, save


def test(data, model, track, out, training):
    runtime = Durus(model)
    arr = load_data(data, "test")
    run = read(track)["run"]
    if (
        run["data_hash"] != hashlib.sha256(training.read_bytes()).hexdigest()
        or read(data / "manifest.json")["manifest_sha256"] != read(training)["manifest_sha256"]
    ):
        raise ValueError("Manifest değişti")
    pred = np.array([int(runtime.predict(img).argmax()) for img in arr["x"]])
    y = arr["y"]
    ratio, sign = run["geometry"]
    by_group = {}
    for g in sorted(np.unique(arr["group"])):
        idx = arr["group"] == g
        by_group[str(g)] = scores(y[idx], pred[idx])
    report = dict(
        cnn=scores(y, pred), shape=scores(y, (arr["ratio"] - ratio) * sign > 0), by_group=by_group
    )
    save(out, report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("track", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("training_manifest", type=Path)
    a = p.parse_args()
    test(a.data, a.model, a.track, a.out, a.training_manifest)
