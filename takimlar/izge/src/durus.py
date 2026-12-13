"""Kırpılmış hayvanda ikili duruş alt görevi ve çevrimdışı çıkarım."""

import time

import cv2
import numpy as np
from yama import CLASSES, SIZE, tensor


class Durus:
    def __init__(self, model, artifacts=None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.profile = None
        if artifacts is None:
            self.session = ort.InferenceSession(
                str(model), opts, providers=["CPUExecutionProvider"]
            )
        else:
            from ti_uyum import Profil, session

            self.session = session(ort, opts, model, artifacts)
            self.profile = Profil()
        self.providers = self.session.get_providers()
        if self.session.get_inputs()[0].shape != [1, 1, SIZE, SIZE] or self.session.get_outputs()[
            0
        ].shape != [1, len(CLASSES)]:
            raise ValueError("Beklenmeyen ONNX imzası")

    def predict(self, gray):
        z = self.session.run(["logits"], {"gray": tensor([gray])})[0][0]
        if self.profile is not None:
            self.profile.read(self.session)
        if not np.all(np.isfinite(z)):
            raise ValueError("Geçersiz logits")
        exp = np.exp(z - np.max(z))
        return exp / exp.sum()


def evaluate(folder, model, artifacts=None):
    labels = tuple((folder / "siniflar.txt").read_text().strip().splitlines())
    if labels != CLASSES:
        raise ValueError("Sınıf sırası hatalı")
    runtime = Durus(model, artifacts)
    truth, pred, latency = [], [], []
    cv2.setNumThreads(1)
    start = time.perf_counter()
    for c, name in enumerate(labels):
        files = sorted((folder / "goruntuler" / name).glob("*.png"))
        if not files:
            raise ValueError("Sınıf veya test resmi eksik")
        for f in files:
            tic = time.perf_counter_ns()
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != (SIZE, SIZE):
                raise ValueError("Geri okunamayan veya yanlış boyutlu örnek")
            p = runtime.predict(img)
            truth.append(c)
            pred.append(int(p.argmax()))
            latency.append((time.perf_counter_ns() - tic) / 1e6)
    seconds = time.perf_counter() - start
    m = scores(truth, pred)
    return (
        dict(
            metrik_adi="Kırpılmış sığır duruşu dengeli doğruluk",
            metrik_degeri=m["balanced"],
            fps=round(len(pred) / seconds, 3),
            gecikme_ort_ms=round(float(np.mean(latency)), 6),
            gecikme_p95_ms=round(float(np.percentile(latency, 95)), 6),
            ornek_sayisi=len(pred),
            ek_metrikler=dict(makro_f1=m["macro_f1"], dogruluk=m["accuracy"]),
        ),
        m,
        runtime.providers,
    )


def scores(y, p):
    c = np.bincount(2 * np.asarray(y, dtype=int) + np.asarray(p, dtype=int), minlength=4).reshape(
        2, 2
    )
    rec = c.diagonal() / np.maximum(1, c.sum(1))
    f1 = 2 * c.diagonal() / np.maximum(1, c.sum(1) + c.sum(0))
    return dict(
        n=int(c.sum()),
        confusion=c.tolist(),
        accuracy=round(float(c.trace() / max(1, c.sum())), 5),
        balanced=round(float(rec.mean()), 5),
        macro_f1=round(float(f1.mean()), 5),
    )
