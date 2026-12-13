"""Açık Z1 eğitimiyle üretilen küçük dedektörü dondur ve gerçek val ile eşleştir."""

from pathlib import Path
import argparse
from collections import Counter
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from kucuk_tespit import detector, load, evaluate, WIDTH, HEIGHT
from acik_kare import HASH
from paket import sha


def export(root, dest):
    mf = root / "veri/acik/zenodo-v1.json"
    checkpoint = root / "sonuclar/kucuk/best.pt"
    c = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if sha(mf) != HASH or tuple(c["identity"]) != (HASH, 17, "mps", 12):
        raise ValueError("Bu sürüm yalnız bağımsız açık eğitim deneyi içindir")
    net = detector().eval()
    net.load_state_dict(c["net"], strict=True)
    torch.set_num_threads(3)
    val = load(mf, root / "envanter/paths.json", "val")
    x = np.stack([i[1] for i in val])[:, None]
    dest.mkdir(parents=True)
    out = dest / "merkez.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            net,
            torch.zeros(1, 1, HEIGHT, WIDTH),
            str(out),
            opset_version=13,
            input_names=["gray"],
            output_names=["grid"],
            dynamo=False,
        )
        ref = net(torch.from_numpy(x)).numpy()
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    ort_cpu = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
    outputs = np.concatenate([ort_cpu.run(None, {"gray": sample[None]})[0] for sample in x])
    delta = float(np.abs(ref - outputs).max())
    measured = evaluate(outputs, [r[2] for r in val], c["val"]["threshold"])
    if delta > 0.001 or measured != c["val"]:
        raise ValueError("ONNX ile özgün model ayrıştı")
    result = dict(
        source="10.5281/zenodo.20426189",
        manifest_sha256=HASH,
        split="val",
        seed=17,
        checkpoint=sha(checkpoint),
        bytes=out.stat().st_size,
        sha256=sha(out),
        opset=13,
        checks=measured,
        onnx_max_abs=delta,
        ops=dict(Counter(n.op_type for n in model.graph.node)),
    )
    (dest / "merkez.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.root, a.output)
