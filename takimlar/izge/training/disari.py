"""En iyi açık veri kontrol noktasını sabit şekilli ONNX'e aktar ve sayısal eşliği sına."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from egit import infer, load_data, model, scores
from envanter import save
from yama import SIZE, tensor


def export(checkpoint, data, folder):
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net = model()
    net.load_state_dict(ck["model"])
    net.eval()
    val = load_data(data, "val")
    x = tensor(val["x"])
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "durus.onnx"
    inp = torch.from_numpy(x[:1])
    torch.onnx.export(
        net,
        inp,
        path,
        opset_version=13,
        input_names=["gray"],
        output_names=["logits"],
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    shape = [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim]
    operators = Counter(node.op_type for node in graph.graph.node)
    if shape != [1, 1, SIZE, SIZE] or set(operators) - {
        "Conv",
        "Relu",
        "AveragePool",
        "Flatten",
        "Gemm",
    }:
        raise RuntimeError("Statik imza veya beklenmeyen işleç")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    pred = np.concatenate([sess.run(None, {"gray": z[None]})[0] for z in x])
    ref = infer(net, torch.from_numpy(x), 64, "cpu")
    maxdiff = float(np.abs(pred - ref).max())
    if not np.allclose(pred, ref, rtol=1e-4, atol=3e-5) or not np.array_equal(
        pred.argmax(1), ref.argmax(1)
    ):
        raise ValueError("ONNX çıkışı uyuşmuyor")
    report = dict(
        epoch=ck["epoch"],
        opset=graph.opset_import[0].version,
        ir_version=graph.ir_version,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        graph=dict(operators),
        shape=shape,
        onnx_max_abs=maxdiff,
        val=scores(val["y"], pred.argmax(1)),
        tidl="not_compiled",
        hardware="host_cpu",
    )
    save(folder / "export.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    export(a.checkpoint, a.data, a.out)
