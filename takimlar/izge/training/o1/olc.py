"""Sabit girdilerde O1 ve ana makine için tek iş parçacıklı, salt çıkarım ölçümü."""

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from durus import Durus, scores
from yama import CLASSES, tensor


def ms():
    return time.perf_counter_ns() * 1e-6


def stats(x):
    a = np.asarray(x, dtype=np.float64)
    return dict(
        n=len(a),
        **{
            key: round(float(v), 6)
            for key, v in zip(
                ("mean", "median", "p95", "p99", "max"),
                [a.mean(), *np.percentile(a, (50, 95, 99)), a.max()],
            )
        },
    )


def rss():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
        3,
    )


def run(root, out, artifacts=None, warm=20, repeat=100):
    cv2.setNumThreads(1)
    model = root / "model/durus.onnx"
    test = root / "test-seti"
    source = [
        (y, p)
        for y, k in enumerate(CLASSES)
        for p in sorted((test / "goruntuler" / k).glob("*.png"))
    ]
    if len(source) != 500 or tuple((test / "siniflar.txt").read_text().splitlines()) != CLASSES:
        raise ValueError("Beklenen açık prova kümesi yok")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if artifacts and json.loads((artifacts / "izge.json").read_text())["onnx_sha256"] != digest:
        raise ValueError("TIDL derlemesi farklı modele ait")
    meta = dict(
        model=digest,
        machine=platform.machine(),
        os=platform.system(),
        python=platform.python_version(),
        cv2=cv2.__version__,
        numpy=np.__version__,
        ort=ort.__version__,
        available=ort.get_available_providers(),
        threads=1,
        unit="ms",
        warmup=warm,
        repeated=repeat,
        rss_before_mib=rss(),
    )
    x = tensor([cv2.imread(str(source[0][1]), 0)])
    t = ms()
    runtime = Durus(model, artifacts)
    sess = runtime.session
    meta.update(init=round(ms() - t, 6), providers=runtime.providers, rss_init_mib=rss())
    stamps, dsp = [], []

    def call(v):
        t0 = ms()
        z = sess.run(["logits"], {"gray": v})[0][0]
        dt = ms() - t0
        if artifacts:
            dsp.append(runtime.profile.read(sess))
            stamps.append(runtime.profile.last)
        return z, dt

    meta["first"] = round(call(x)[1], 6)
    meta["warmup_stats"] = stats([call(x)[1] for _ in range(warm)])
    fixed = [call(x)[1] for _ in range(repeat)]
    meta["fixed_input"] = stats(fixed)
    read_ms, pre, fwd, post, total, logits, y = [], [], [], [], [], [], []
    input_hash = hashlib.sha256()
    cpu = time.process_time()
    clock = ms()
    for label, path in source:
        t = ms()
        gray = cv2.imread(str(path), 0)
        a = ms()
        x = tensor([gray])
        b = ms()
        z, dt = call(x)
        c = ms()
        exp = np.exp(z - z.max())
        q = exp / exp.sum()
        predicted = int(np.argmax(q))
        d = ms()
        if not np.isfinite(q).all() or predicted not in (0, 1):
            raise ValueError("Geçersiz sonuç")
        read_ms.append(a - t)
        pre.append(b - a)
        fwd.append(dt)
        post.append(d - c)
        total.append(d - t)
        input_hash.update(x.tobytes())
        y.append(label)
        logits.append(z.copy())
    elapsed = ms() - clock
    m = scores(y, np.argmax(logits, 1))
    cm = np.asarray(m["confusion"])
    m["recall"] = dict(zip(CLASSES, np.round(cm.diagonal() / cm.sum(1), 7).tolist()))
    meta.update(
        read=stats(read_ms),
        pre=stats(pre),
        infer=stats(fwd),
        post=stats(post),
        total=stats(total),
        rss_peak_mib=rss(),
        cpu_s=round(time.process_time() - cpu, 5),
        elapsed_ms=round(elapsed, 5),
        throughput=round(500000 / elapsed, 4),
        inference_per_s=round(500000 / sum(fwd), 4),
        inputs=input_hash.hexdigest(),
        metrics=m,
    )
    if artifacts:
        if not stamps[0] or min(dsp) <= 0 or len(set(stamps)) != len(stamps):
            raise RuntimeError("TIDL yürütme için güncellenen alt grafik kanıtı yok")
        meta["tidl"] = dict(
            subgraphs=len(stamps[0]), distinct=len(set(stamps)), ms=stats(dsp[-500:])
        )
    out.mkdir(parents=True)
    np.save(out / "logits.npy", np.array(logits), allow_pickle=False)
    (out / "olcum.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "providers",
                    "init",
                    "first",
                    "infer",
                    "throughput",
                    "rss_peak_mib",
                    "metrics",
                )
            }
        )
    )


def compare(left, right, qdq=False):
    a, b = [json.loads((p / "olcum.json").read_text()) for p in (left, right)]
    if a["inputs"] != b["inputs"]:
        raise ValueError("Ön işleme veya giriş sırası farklı")
    same_platform = all(a[k] == b[k] for k in ("machine", "os", "ort", "threads"))
    if qdq:
        if (
            not same_platform
            or a["model"] != "9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37"
            or b["model"] != "874c120ba445da0f183f41f403b56ff95400f4e227ce972bdb490a2d4b1eacd9"
            or any(x["providers"] != ["CPUExecutionProvider"] for x in (a, b))
        ):
            raise ValueError("Sabit CPU FP32 ve QDQ çifti bekleniyor")
    elif a["model"] != b["model"]:
        raise ValueError("Farklı model veya girdiler")
    x, y = [np.load(p / "logits.npy", allow_pickle=False) for p in (left, right)]
    if x.shape != (500, 2) or y.shape != x.shape or not np.isfinite([x, y]).all():
        raise ValueError("Çıktı boyutu")
    return dict(
        n=500,
        max_abs_logit=float(np.abs(x - y).max()),
        mean_abs_logit=float(np.abs(x - y).mean()),
        same=int((x.argmax(1) == y.argmax(1)).sum()),
        delta_balanced=b["metrics"]["balanced"] - a["metrics"]["balanced"],
        comparison="cpu_qdq" if qdq else "same_model",
        providers=[a["providers"], b["providers"]],
        median_ratio=a["infer"]["median"] / b["infer"]["median"] if same_platform else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("team", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tidl", type=Path)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--qdq", action="store_true")
    opt = p.parse_args()
    if (opt.qdq and not opt.compare) or (opt.tidl and opt.compare):
        p.error("Karşılaştırma kipinde --tidl kullanılamaz. --qdq için --compare gerekir")
    if opt.compare:
        print(json.dumps(compare(opt.team, opt.output, opt.qdq), indent=2))
    else:
        run(opt.team, opt.output, opt.tidl)
