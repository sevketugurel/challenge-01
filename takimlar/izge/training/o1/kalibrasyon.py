"""Salt açık eğitimden sabit kalibrasyon ve üretim paketi, kartta kurulum yapmaz."""

import argparse
import json
from pathlib import Path
import shutil
from collections import Counter

import cv2
import numpy as np
import onnx
from paket import sha, SHA, manifest, TEAM
from acik_kare import HASH, rows
from tidl import inspect
from merkez import resize


def build(local, center, dest):
    src = local / "sonuclar/model/durus.onnx"
    data = local / "veri/egitim"
    train = json.loads((data / "manifest.json").read_text())
    if sha(src) != SHA or train["manifest_sha256"] != HASH:
        raise ValueError("Duruş kaynağı")
    info = json.loads((center / "merkez.json").read_text())
    if (
        info["manifest_sha256"] != HASH
        or info["sha256"] != sha(center / "merkez.onnx")
        or info["source"] != train["source"]
    ):
        raise ValueError("Merkez kaynağı")
    _, posture = inspect(src, data)
    train_only = rows(local, "train")
    rng = np.random.default_rng(17)
    bygroup = {}
    for r in train_only:
        bygroup.setdefault(r["group"], []).append(r)
    for items in bygroup.values():
        rng.shuffle(items)
    selected = []
    while len(selected) < 32:
        for k in sorted(bygroup):
            if bygroup[k] and len(selected) < 32:
                selected.append(bygroup[k].pop())
    mapping = json.loads((local / "envanter/paths.json").read_text())
    gray = []
    for r in selected:
        ref = mapping[r["id"]]
        path = Path(ref["path"])
        if ref["source"] != "Z1" or sha(path) != r["sha256"]:
            raise ValueError("Açık eğitim örneği değişmiş")
        gray.append(resize(cv2.imread(str(path), 0)))
    dest.mkdir(parents=True)
    result = dict(
        release="11_00_08_00",
        source=train["source"],
        split="train",
        seed=17,
        tensor_bits=8,
        calibration_iterations=3,
        classes=["ayakta", "yatiyor"],
        models={},
    )
    for name, model, arr in [
        ("durus", src, posture),
        ("merkez", center / "merkez.onnx", np.stack(gray)[:, None]),
    ]:
        net = onnx.load(model)
        onnx.checker.check_model(net)
        p = dest / (name + ".npy")
        np.save(p, arr, allow_pickle=False)
        shutil.copyfile(model, dest / model.name)
        result["models"][name] = dict(
            sha256=sha(model),
            inputs=sha(p),
            n=len(arr),
            shape=[1, *arr.shape[1:]],
            opset=net.opset_import[0].version,
            ir=net.ir_version,
            outputs=[
                (v.name, [d.dim_value for d in v.type.tensor_type.shape.dim])
                for v in net.graph.output
            ],
            operators=dict(Counter(v.op_type for v in net.graph.node)),
        )
    result["models"]["durus"]["class_counts"] = [16, 16]
    result["models"]["merkez"]["groups"] = dict(Counter(r["group"] for r in selected))
    (dest / "manifest.json").write_text(json.dumps(result, indent=2))
    for p in [
        TEAM / "training/tidl.py",
        TEAM / "src/yama.py",
        Path(__file__).with_name("derle.py"),
        data / "ATIF.txt",
        TEAM / "LICENSE",
    ]:
        shutil.copyfile(p, dest / p.name)
    print(manifest(dest), "dosya")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("local", "center", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    build(a.local, a.center, a.dest)
