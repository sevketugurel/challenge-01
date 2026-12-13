"""Merkez dedektörünün işlemci için QDQ karşılaştırması. Açık doğrulama dışında seçim yok."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, QuantFormat, quantize_static
from int8_kontrol import TrainReader
from kucuk_tespit import load, evaluate
from paket import sha


def convert(root, calib, dest):
    meta = json.loads((calib / "manifest.json").read_text())
    net = calib / "merkez.onnx"
    data = calib / "merkez.npy"
    item = meta["models"]["merkez"]
    if (
        meta["source"] != "10.5281/zenodo.20426189"
        or meta["split"] != "train"
        or item["sha256"] != sha(net)
        or item["inputs"] != sha(data)
    ):
        raise ValueError("Kaynak veya model farkı")
    v = load(root / "veri/acik/zenodo-v1.json", root / "envanter/paths.json", "val")
    x = np.load(data, allow_pickle=False)
    dest.mkdir(parents=True)
    target = dest / "merkez-qdq.onnx"
    quantize_static(
        str(net),
        str(target),
        TrainReader(x),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    model = ort.InferenceSession(str(target), opt, providers=["CPUExecutionProvider"])
    y = [model.run(None, {"gray": im[None, None]})[0][0] for _, im, _ in v]
    result = dict(
        source=meta["source"],
        sha256=sha(target),
        parent=sha(net),
        bytes=target.stat().st_size,
        calibration_n=len(x),
        val=evaluate(y, [r[2] for r in v], 0.35),
    )
    (dest / "int8.json").write_text(json.dumps(result, indent=2))
    print(result["val"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "calib", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    convert(a.root, a.calib, a.dest)
