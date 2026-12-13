"""Sabit ONNX, yerel sayısal eşdeğerlik, 32 açık eğitim karesi ve ayrı TIDL girdileri."""

import argparse
import shutil
import os
import time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from egit01 import config, dataset, digest, require
from kucuk_tespit import detector
from agirlik import candidates
from olcum01 import score, compare
from ortak01 import write, table


def calibration(data):
    group = sorted(set(r["group"] for r in data))
    ranked = {}
    for g in group:
        pool = sorted(
            [i for i, r in enumerate(data) if r["group"] == g],
            key=lambda i: len(data[i]["boxes"]),
        )
        order = [
            len(pool) // 2,
            0,
            -1,
            len(pool) // 4,
            3 * len(pool) // 4,
            *range(len(pool)),
        ]
        ranked[g] = list(dict.fromkeys(pool[i] for i in order))
    selected = []
    while len(selected) < 32:
        for k in group:
            if ranked[k] and len(selected) < 32:
                selected.append(ranked[k].pop(0))
        require(any(ranked.values()) or len(selected) == 32)
    require(
        len(set(selected)) == 32 and {data[i]["group"] for i in selected} == set(group)
    )
    return selected


def export(folder, training, dest, arm, src, *, exploratory_epoch=None):
    cfg = config(folder)
    width = cfg["arms"][arm][0]
    obj = torch.load(training / arm / "last.pt", map_location="cpu", weights_only=True)
    epoch = cfg["epochs"]
    if exploratory_epoch is not None:
        require((arm, exploratory_epoch) in (("control", 5), ("ema", 5)))
        require(not (dest / arm).exists())
        epoch = exploratory_epoch
    require(
        len(obj["history"]) == epoch
        and obj["history"][-1]["epoch"] == epoch
        and obj["experiment"][:4]
        == [digest(folder / "train_config.json"), arm, width, cfg["seed"]]
    )
    net = detector()
    net.load_state_dict(obj["model"])
    net.eval()
    x, lab = dataset(folder, cfg, "train", width)
    val, items = dataset(folder, cfg, "val", width)
    cal = calibration(lab)
    example = torch.from_numpy(x[cal[0]][None, None])
    root = dest / arm
    root.mkdir(parents=True, exist_ok=True)
    model = root / "merkez.onnx"
    torch.onnx.export(
        net,
        example,
        model,
        input_names=["gray"],
        output_names=["grid"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load(model)
    onnx.checker.check_model(graph, full_check=True)
    ops = Counter(n.op_type for n in graph.graph.node)
    require(ops == {"Relu": 9, "Conv": 10})
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    signature = [1, 1, width // 2, width]
    require(
        sess.get_inputs()[0].shape == signature
        and sess.get_outputs()[0].shape == [1, 5, width // 16, width // 8]
    )
    with torch.inference_mode():
        ref = torch.cat(
            [net(u) for u in torch.from_numpy(val[:, None]).split(12)]
        ).numpy()
    pred = {}
    timings = []
    diff = []
    for row, sample, truth in zip(items, val, ref):
        t = time.perf_counter_ns()
        out = sess.run(["grid"], {"gray": sample[None, None]})[0][0]
        timings.append((time.perf_counter_ns() - t) / 1e6)
        diff.append(float(np.max(np.abs(out - truth))))
        require(np.allclose(out, truth, atol=0.0002, rtol=0.0001))
        pred[row["id"]] = candidates(out)
    shape = score(items, pred)
    calibration_file = root / "merkez.npy"
    np.save(calibration_file, x[cal, None].astype("float32"), allow_pickle=False)
    summary = dict(
        arm=arm,
        onnx=digest(model),
        operators=ops,
        opset=13,
        shape=signature,
        output=[1, 5, width // 16, width // 8],
        max_abs_error=max(diff),
        verified_items=len(items),
        host_median_ms=float(np.median(timings[1:])),
        host_p95_ms=float(np.percentile(timings[1:], 95)),
        first_ms=timings[0],
        calibration_groups=Counter(str(lab[i]["group"]) for i in cal),
        metrics=shape,
        by_group=compare(items, pred),
        actual_tidl=False,
    )
    if exploratory_epoch is not None:
        summary.update(selection="posthoc validation only", epoch=epoch, replace=False)
    write(root / "verification.json", summary)
    write(
        root / "manifest.json",
        dict(
            source=cfg["source"],
            release="11_00_08_00",
            split="train",
            models=dict(
                merkez=dict(
                    sha256=summary["onnx"],
                    shape=signature,
                    inputs=digest(calibration_file),
                )
            ),
            indices=cal,
            groups=summary["calibration_groups"],
        ),
    )
    for name in ("derle.py", "tidl.py", "yama.py"):
        shutil.copyfile(src / name, root / name)
    shutil.copyfile(folder / "ATIF.txt", root / "ATIF.txt")
    with (root / "SHA256SUMS").open("w") as f:
        for p in sorted(root.glob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                f.write(digest(p) + "  " + p.name + "\n")
    print(arm, shape["tp"], shape["fp"], shape["f1"], "max", summary["max_abs_error"])
    return dict(
        arm=arm,
        **shape,
        median_host=summary["host_median_ms"],
        p95_host=summary["host_p95_ms"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    for n in ("data", "training", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    records = [
        export(a.data, a.training, a.out, arm, a.data) for arm in config(a.data)["arms"]
    ]
    table(a.out / "compare.csv", records)
