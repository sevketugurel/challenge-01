"""İzge açık veri dedektörü. CPU veya doğrulanmış TIDL alt grafiği."""

import argparse
from pathlib import Path
import sys
import json
import resource
import hashlib
import time

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from merkez import resize, decode


def now():
    return time.perf_counter_ns() / 1e6


class Merkez:
    def __init__(self, model, confidence=0.35, threads=1, artifacts=None):
        self.score = confidence
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        tic = now()
        self.profile = None
        if artifacts:
            from ti_uyum import Profil, session

            self.sess = session(ort, so, model, artifacts)
            self.profile = Profil()
        else:
            self.sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        init = now() - tic
        if not artifacts and self.sess.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("CPU sağlayıcısı bekleniyor")
        self.meta = dict(
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            name="izge-merkez",
            threads=threads,
            providers=self.sess.get_providers(),
            init_ms=init,
            score=confidence,
            input=[1, 1, 192, 384],
            ort=ort.__version__,
        )

    def detect(self, img):
        t = now()
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        x = resize(img)[None, None]
        a = now()
        (y,) = self.sess.run(["grid"], {"gray": x})
        b = now()
        if not np.isfinite(y).all():
            raise ValueError("Geçersiz merkez ızgarası")
        boxes = [[*box, conf] for conf, *box in decode(y[0], self.score)]
        detail = dict(pre=a - t, detector=b - a, post=now() - b)
        if self.profile:
            detail["dsp"] = self.profile.read(self.sess)
            self.meta.update(verified_calls=self.profile.calls, subgraphs=len(self.profile.last))
        return boxes, detail


def run(folder, model, target, artifacts=None):
    cv2.setNumThreads(1)
    d = Merkez(model, artifacts=artifacts)
    paths = sorted(folder.glob("Z1-*.jpg"))
    frame = cv2.imread(str(paths[0]), 0)
    first = d.detect(frame)[1]
    for _ in range(20):
        d.detect(frame)
    timings = []
    pred = {}
    for i in range(max(100, len(paths))):
        path = paths[i % len(paths)]
        im = cv2.imread(str(path), 0)
        boxes, stats = d.detect(im)
        if path.stem in pred and pred[path.stem] != boxes:
            raise ValueError("Aynı karede farklı çıktı")
        pred[path.stem] = boxes
        timings.append(stats)
    result = dict(
        meta=d.meta,
        n=len(paths),
        pred=pred,
        first=first,
        warmup=20,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024 ** (2 if sys.platform == "darwin" else 1)),
        measured={
            k: dict(
                zip(
                    ("median", "p95", "p99"),
                    np.percentile([v[k] for v in timings], [50, 95, 99]).tolist(),
                )
            )
            for k in first
        },
        repeats=len(timings),
    )
    with target.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print(len(paths), result["measured"]["detector"], result["peak_mib"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "model", "target"):
        p.add_argument(k, type=Path)
    p.add_argument("--tidl", type=Path)
    a = p.parse_args()
    run(a.folder, a.model, a.target, a.tidl)
