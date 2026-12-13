"""97 açık kareden doğrulanmış kırpım sırasını yeniden kur. Sınıflar yerelde kalır."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter_ns

import cv2
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(local, dest):
    from acik_kare import rows
    from paket import manifest

    items = rows(local, "test")
    if len(items) != 97 or sum(len(i["boxes"]) for i in items) != 979:
        raise ValueError("Eksik test")
    data = [dict(id=i["id"], sha256=i["sha256"], crops=[b[1:] for b in i["boxes"]]) for i in items]
    dest.mkdir(parents=True)
    (dest / "crops.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    (dest / "tam_test.py").write_bytes(Path(__file__).read_bytes())
    manifest(dest)


def run(team, pictures, input_file, output, qdq=None, exact=None):
    sys.path.insert(0, str(team / "src"))
    from durus import Durus
    from yama import patch, tensor

    cv2.setNumThreads(1)
    images = json.loads(input_file.read_text())
    start = perf_counter_ns()
    crops = []
    for item in images:
        if not re.fullmatch("Z1-[0-9]+", item["id"]):
            raise ValueError("Açık test kimliği bekleniyor")
        path = pictures / (item["id"] + ".jpg")
        if sha(path.read_bytes()) != item["sha256"]:
            raise ValueError("Görüntü özeti uyuşmuyor")
        rgb = cv2.imread(str(path))
        crops.extend(patch(rgb, box) for box in item["crops"])
    if len(images) != 97 or len(crops) != 979:
        raise ValueError("Test sayısı")
    if exact:
        cache = {}
        for f in (team / "test-seti/goruntuler").glob("*/z1-*.png"):
            px = cv2.imread(str(f), 0)
            cache[sha(px.tobytes())] = px
        with np.load(exact, allow_pickle=False) as delta:
            for i, px in zip(delta["idx"], delta["pixels"]):
                crops[i] = px
            if len(delta["hashes"]) != len(crops):
                raise ValueError("Karşılaştırma dizisi uyuşmuyor")
            for i, h in enumerate(delta["hashes"]):
                if sha(crops[i].tobytes()) != h:
                    crops[i] = cache[h]
    x = tensor(crops)
    report = dict(
        n=len(x),
        frames=len(images),
        input_sha256=sha(x.tobytes()),
        prepare_ms=(perf_counter_ns() - start) / 1e6,
        models={},
    )
    report["fixed_preprocessing"] = bool(exact)
    output.mkdir(parents=True)
    models = {"fp32": team / "model/durus.onnx"}
    if qdq:
        models["qdq"] = qdq
    for name, path in models.items():
        runtime = Durus(path)
        if runtime.providers != ["CPUExecutionProvider"]:
            raise RuntimeError("CPU gerekli")
        sess = runtime.session
        for _ in range(20):
            sess.run(["logits"], {"gray": x[:1]})
        latencies, logits = [], []
        for z in x:
            start = perf_counter_ns()
            raw = sess.run(["logits"], {"gray": z[None]})[0]
            latencies.append((perf_counter_ns() - start) / 1e6)
            logits.append(raw[0].copy())
        if not np.isfinite(logits).all():
            raise ValueError("Sonlu olmayan çıkış")
        np.save(output / (name + ".npy"), np.array(logits), allow_pickle=False)
        report["models"][name] = dict(
            sha256=sha(path.read_bytes()),
            providers=runtime.providers,
            ms=dict(zip(("median", "p95", "p99"), np.percentile(latencies, [50, 95, 99]).tolist())),
        )
    (output / "test.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["n"], report["input_sha256"])


def grade(local, ref, remote, output, native=False):
    from durus import scores
    from yama import tensor

    test = local / "veri/test/test.npz"
    if sha(test.read_bytes()) != "029d0322e36d4614a34d14e92015266e4e5187c59b7823e3ae104ca5b9f808f1":
        raise ValueError("Donmuş test değişti")
    with np.load(test, allow_pickle=False) as data:
        inputs = sha(tensor(data["x"]).tobytes())
        y, groups = data["y"], data["group"]
    a, b = [json.loads((p / "test.json").read_text()) for p in (ref, remote)]
    if a["input_sha256"] != inputs or (not native and b["input_sha256"] != inputs):
        raise ValueError("Kırpım veya sıra uyuşmuyor")
    out = {
        "n": len(y),
        "frames": 97,
        "inputs": inputs,
        "identical_inputs": b["input_sha256"] == inputs,
        "source": "published_unverified",
        "board": b,
    }
    baseline = None
    for name, info in b["models"].items():
        if info["sha256"] != a["models"][name]["sha256"]:
            raise ValueError("Model farkı")
        x, z = [np.load(p / (name + ".npy"), allow_pickle=False) for p in (ref, remote)]
        if any(u.shape != (979, 2) or not np.isfinite(u).all() for u in (x, z)):
            raise ValueError("Logit hatası")
        pred = z.argmax(1)
        cm = scores(y, pred)
        cm.update(
            recall=[row[k] / sum(row) for k, row in enumerate(cm["confusion"])],
            groups={str(g): scores(y[groups == g], pred[groups == g]) for g in np.unique(groups)},
            host_max_abs=float(np.abs(x - z).max()),
            host_same=int(np.sum(x.argmax(1) == pred)),
        )
        if name == "fp32":
            baseline = z
        elif baseline is not None:
            cm["same_fp32"] = int(np.sum(baseline.argmax(1) == pred))
            cm["max_abs_fp32"] = float(np.abs(baseline - z).max())
            cm["mean_abs_fp32"] = float(np.abs(baseline - z).mean())
        out[name] = cm
        print(
            name,
            cm["confusion"],
            cm["balanced"],
            cm["host_same"],
            cm["host_max_abs"],
            cm.get("same_fp32"),
        )
    with output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    for name, params in [
        (prepare, ("local", "dest")),
        (run, ("team", "pictures", "input_file", "output")),
        (grade, ("local", "ref", "remote", "output")),
    ]:
        child = sub.add_parser(name.__name__)
        for key in params:
            child.add_argument(key, type=Path)
        if name == run:
            child.add_argument("--qdq", type=Path)
            child.add_argument("--exact", type=Path)
        if name == grade:
            child.add_argument("--native", action="store_true")
    args = vars(p.parse_args())
    {"prepare": prepare, "run": run, "grade": grade}[args.pop("action")](**args)
