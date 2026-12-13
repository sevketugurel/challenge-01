"""ONNX Runtime'da INT8 duyarlılık deneyi. TI derlemesi veya kart ölçümü değildir."""

import argparse
from pathlib import Path

import numpy as np
from durus import Durus, scores
from envanter import save
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from tidl import inspect


class TrainReader(CalibrationDataReader):
    def __init__(self, images):
        self.images = iter(images)

    def get_next(self):
        x = next(self.images, None)
        return {"gray": x[None]} if x is not None else None


def check(model, data, out):
    _, calibration = inspect(model, data)
    out.mkdir(parents=True, exist_ok=True)
    quant = out / "cpu-qdq.onnx"
    quantize_static(
        str(model),
        str(quant),
        TrainReader(calibration),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    with np.load(data / "val.npz", allow_pickle=False) as ar:
        x, y = ar["x"], ar["y"]

    def predict(path):
        runtime = Durus(path)
        return np.asarray([runtime.predict(gray).argmax() for gray in x])

    a, b = predict(model), predict(quant)
    report = dict(
        provider="ORT_CPU_not_TIDL",
        fp32=scores(y, a),
        int8=scores(y, b),
        bytes=quant.stat().st_size,
        flips=int((a != b).sum()),
        calibration=len(calibration),
    )
    save(out / "quant.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "data", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    check(a.model, a.data, a.out)
