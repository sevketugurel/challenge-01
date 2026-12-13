"""Önceden hazırlanmış açık kalibrasyonu Linux x86 TI 11.0 ortamında derle."""

import argparse
import json
import hashlib
import os
import platform
from pathlib import Path
import numpy as np
import onnxruntime as ort


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compile_one(root, name, dest):
    from tidl import compile_model

    cfg = json.loads((root / "manifest.json").read_text())
    item = cfg["models"][name]
    model = root / (name + ".onnx")
    xfile = root / (name + ".npy")
    if cfg["source"] != "10.5281/zenodo.20426189" or cfg["split"] != "train":
        raise ValueError("Yalnız açık eğitim örnekleri")
    if sha(model) != item["sha256"] or sha(xfile) != item["inputs"]:
        raise ValueError("Model veya kalibrasyon dosyası değişti")
    x = np.load(xfile, allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (32, *item["shape"][1:]) or not np.isfinite(x).all():
        raise ValueError("Kalibrasyon biçimi")
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    cpu = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    if cpu.get_inputs()[0].shape != item["shape"] or cpu.get_inputs()[0].name != "gray":
        raise ValueError("Model imzası uyuşmuyor")
    for sample in x:
        out = cpu.run(None, {"gray": sample[None]})
        if not all(np.isfinite(y).all() for y in out):
            raise RuntimeError("Sonlu olmayan çıkış")
    tool = os.environ.get("TIDL_TOOLS_PATH")
    check = dict(
        linux_x86_64=platform.system() == "Linux" and platform.machine() == "x86_64",
        target_am67a=os.environ.get("SOC", "").lower() == "am67a",
        tools_configured=bool(tool) and Path(tool).is_dir(),
        provider="TIDLCompilationProvider" in ort.get_available_providers(),
    )
    summary = dict(
        onnx_sha256=item["sha256"],
        model=name,
        shape=item["shape"],
        calibration_train_only=len(x),
        verified_cpu=len(x),
        prerequisites=check,
        compiled=False,
        requested_release=cfg["release"],
    )
    if dest:
        compile_model(model, x, dest, summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["durus", "merkez"])
    p.add_argument("--compile", type=Path)
    a = p.parse_args()
    compile_one(Path(__file__).resolve().parent, a.name, a.compile)
