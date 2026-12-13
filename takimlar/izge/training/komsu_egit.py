"""Açık veride iki eşlenmiş koşu. Ağır örtüşen ve yatan örneklere hücre bazlı ağırlık."""

import argparse
from pathlib import Path
import hashlib
import json
import os
import random

import cv2
import numpy as np
import torch
from kucuk_tespit import detector, sample, criterion, decode
from tespit import pairs
from merkez import iou


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_fold(base, fold, meta):
    data = base / (fold + ".npz")
    if digest(data) != meta[fold]["sha256"]:
        raise ValueError("Girdiler değişmiş")
    with np.load(data, allow_pickle=False) as arrays:
        images = arrays["x"].astype(np.float32) / 127.5 - 1.0
        labels = arrays["labels"]
        offsets = arrays["offsets"]
        groups = arrays["group"].tolist()
        if len(images) != meta[fold]["n"] or sorted(set(groups)) != meta[fold]["groups"]:
            raise ValueError("Bölüm uyumsuzluğu")
        if len(offsets) != len(images) + 1 or offsets[0] != 0 or offsets[-1] != len(labels):
            raise ValueError("Etiket hizası")
        if (
            labels.shape != (meta[fold]["boxes"], 5)
            or not np.isfinite(labels).all()
            or not np.isin(labels[:, 0], [0, 1]).all()
            or not (np.diff(offsets) >= 0).all()
            or not (labels[:, 1:] >= 0).all()
            or not (labels[:, 1:] <= 1).all()
            or not (labels[:, 3:] > labels[:, 1:3]).all()
        ):
            raise ValueError("Etiket koordinatı veya sınıfı geçersiz")
        boxes = [labels[a:b].tolist() for a, b in zip(offsets, offsets[1:])]
        return images, boxes, groups


def measure(outputs, data):
    _, labels, groups = data
    tally = {}
    for i, gt in enumerate(labels):
        det = decode(outputs[i], 0.35)
        hit = {j for _, j, _ in pairs(det, gt)}
        for g in ("all", str(groups[i])):
            s = tally.setdefault(
                g,
                dict(
                    objects=0,
                    predictions=0,
                    tp=0,
                    lying=0,
                    lying_tp=0,
                    standing=0,
                    standing_tp=0,
                    crowded=0,
                    crowded_tp=0,
                ),
            )
            s["objects"] += len(gt)
            s["predictions"] += len(det)
            s["tp"] += len(hit)
            for j, b in enumerate(gt):
                cls = "lying" if b[0] else "standing"
                s[cls] += 1
                s[cls + "_tp"] += int(j in hit)
                if any(k != j and iou(b[1:], z[1:]) >= 0.10 for k, z in enumerate(gt)):
                    s["crowded"] += 1
                    s["crowded_tp"] += int(j in hit)
    for s in tally.values():
        s["f1"] = 2 * s["tp"] / max(1, s["objects"] + s["predictions"])
        for k in ["lying", "standing", "crowded"]:
            s[k + "_recall"] = s[k + "_tp"] / max(1, s[k])
    return tally


def write(dst, data):
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(dst)


def fit(base, out, arm, device, epochs=4, limit=None):
    meta = json.loads((base / "experiment.json").read_text())
    if (
        epochs != meta["epochs"]
        or meta["threshold"] != 0.35
        or meta["seed"] != 29
        or (limit is not None and not 1 <= limit <= epochs)
    ):
        raise ValueError("Sabit deney ayarlarını kontrol edin")
    if meta["source"] != "10.5281/zenodo.20426189" or set(meta["train"]["groups"]) & set(
        meta["val"]["groups"]
    ):
        raise ValueError("Veri kaynağı veya grup sızıntısı")
    seed = meta["seed"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    x, y, _ = read_fold(base, "train", meta)
    val = read_fold(base, "val", meta)
    init = base / "start.pt"
    if digest(init) != meta["initial"]:
        raise ValueError("Başlangıç özeti")
    exp = (digest(base / "experiment.json"), arm, epochs, seed)
    net = detector()
    net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00035, weight_decay=0.0005)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    history = []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["experiment"] != exp:
            raise ValueError("Farklı deneyden devam edilemez")
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        history = saved["history"]
    for epoch in range(len(history), min(epochs, limit or epochs)):
        net.train()
        rng = np.random.default_rng(seed + epoch)
        losses = []
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 12))):
            imgs, target = zip(*(sample(x[i], y[i], rng, weighted=arm == "weighted") for i in idx))
            inp, truth = (torch.from_numpy(np.stack(v)).float().to(device) for v in (imgs, target))
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(inp[:, None]), truth)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Geçersiz kayıp")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.inference_mode():
            raw = torch.cat(
                [net(z.to(device)).cpu() for z in torch.from_numpy(val[0][:, None]).split(12)]
            ).numpy()
        scores = measure(raw, val)
        history.append(dict(epoch=epoch + 1, loss=float(np.mean(losses)), scores=scores))
        torch.save(
            dict(net=net.state_dict(), opt=opt.state_dict(), experiment=exp, history=history),
            out / "last.tmp",
        )
        (out / "last.tmp").replace(last)
        write(
            out / "track.json",
            dict(
                arm=arm,
                seed=seed,
                device=device,
                torch=str(torch.__version__),
                inputs=exp[0],
                history=history,
            ),
        )
        print(
            arm,
            epoch + 1,
            round(scores["all"]["f1"], 4),
            round(scores["all"]["lying_recall"], 4),
            flush=True,
        )
    if len(history) == epochs:
        net.to("cpu").eval()
        path = out / "merkez.onnx"
        if not path.exists():
            torch.onnx.export(
                net,
                torch.zeros(1, 1, 192, 384),
                str(out / "export.tmp"),
                input_names=["gray"],
                output_names=["grid"],
                opset_version=13,
                dynamo=False,
            )
            (out / "export.tmp").replace(path)
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        z = np.concatenate([s.run(None, {"gray": v[None, None]})[0] for v in val[0]])
        with torch.inference_mode():
            ref = net(torch.from_numpy(val[0][:, None])).numpy()
        error = float(np.max(np.abs(z - ref)))
        if error > 1e-3:
            raise RuntimeError("ONNX dönüşüm sapması")
        scores = measure(z, val)
        write(
            out / "export.json",
            dict(
                onnx=digest(path),
                opset=13,
                max_abs=error,
                val=scores,
                train_only=True,
                no_test_access=True,
            ),
        )
    return history


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--arm", choices=["plain", "weighted", "both"], default="both")
    a = p.parse_args()
    for mode in ["plain", "weighted"] if a.arm == "both" else [a.arm]:
        fit(a.input, a.output / mode, mode, a.device, limit=a.limit)
