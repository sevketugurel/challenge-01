"""Kartta kurulu COCO YOLOX Nano veya S modelini değiştirmeden çalıştır."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import onnxruntime as ort
import yaml

NANO = Path("/opt/model_zoo/ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416")


LARGE = Path("/opt/model_zoo/ONR-OD-8220-yolox-s-lite-mmdet-coco-640x640")


def now():
    return time.perf_counter_ns() / 1e6


def desc(vals):
    if not vals:
        return {"n": 0}
    return dict(
        n=len(vals),
        **{
            key: round(float(v), 5)
            for key, v in zip(
                ("mean", "median", "p95", "p99", "max"),
                [np.mean(vals), *np.percentile(vals, (50, 95, 99)), max(vals)],
            )
        },
    )


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def prepare(img, size=416):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    a, b = round(w * scale), round(h * scale)
    src = cv2.resize(img, (a, b), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:b, :a] = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), a, b


def decode(raw, a, b, cow, score, *, dynamic=False):
    det, lab = raw
    n = det.shape[0] if dynamic and det.ndim == 2 else 200
    if (
        det.shape != (n, 5)
        or lab.shape != (n,)
        or not np.isfinite(det).all()
        or not np.isfinite(lab).all()
    ):
        raise RuntimeError("Model çıkış sözleşmesi değişti")
    valid = det[(lab == cow) & (det[:, 4] >= score)]
    if not len(valid):
        return []
    boxes = np.clip(valid[:, :4] / [a, b, a, b], 0, 1)
    ok = np.all(boxes[:, 2:] - boxes[:, :2] > 0, axis=1)
    return np.c_[boxes[ok], valid[ok, 4]].round(7).tolist()


class Detector:
    def __init__(self, confidence=0.1, large=False):
        zoo = LARGE if large else NANO
        self.size = 640 if large else 416
        start = now()
        param = yaml.safe_load((zoo / "param.yaml").read_text())
        meta = yaml.safe_load((zoo / "dataset.yaml").read_text())
        prep = param["preprocess"]
        if not (
            prep["reverse_channels"]
            and prep["resize_with_pad"] == [True, "corner"]
            and prep["resize"] == self.size
            and prep["pad_color"] == [114] * 3
            and not param["postprocess"]["normalized_detections"]
        ):
            raise ValueError("Model ön işlemesi değişti")
        (cow_id,) = [x["id"] for x in meta["categories"] if x["name"] == "cow"]
        (self.cow,) = [
            int(k) for k, v in param["metric"]["label_offset_pred"].items() if v == cow_id
        ]
        if (self.cow, cow_id) != (
            19,
            21,
        ) or "TIDLExecutionProvider" not in ort.get_available_providers():
            raise ValueError("COCO veya TIDL yapılandırması")
        self.score = confidence
        (model,) = (zoo / "model").glob("*.onnx")
        artifacts = zoo / "artifacts"
        ep = ["TIDLExecutionProvider", "CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        provider_opts = dict(artifacts_folder=str(artifacts), debug_level=0, tidl_tools_path="/usr")
        sess = ort.InferenceSession(
            str(model), sess_options=opts, providers=ep, provider_options=[provider_opts, {}]
        )
        sess.disable_fallback()
        (v,) = sess.get_inputs()
        if (
            sess.get_providers()[0] != ep[0]
            or v.type != "tensor(uint8)"
            or v.shape != [1, 3, self.size, self.size]
        ):
            raise RuntimeError("Sağlayıcı veya girdi hatası")
        self.init_ms = now() - start
        self.meta = dict(
            name=zoo.name,
            sha256=digest(model),
            ort=ort.__version__,
            artifacts={p.name: digest(p) for p in artifacts.glob("*.bin")},
            providers=sess.get_providers(),
            input=v.shape,
            type=v.type,
            cow_label=self.cow,
            category=cow_id,
            score=self.score,
            preprocessing="RGB corner 114 NCHW uint8",
            init_ms=self.init_ms,
        )
        self.sess, self.name = sess, v.name
        self.last_stamp = None
        self.runs = 0

    def detect(self, image):
        start = now()
        x, a, b = prepare(image, self.size)
        t = now()
        raw = self.sess.run(["dets", "labels"], {self.name: x})
        stop = now()
        pred = decode(raw, a, b, self.cow, self.score)
        end = now()
        ti = self.sess.get_TI_benchmark_data()
        parts = [k for k in ti if k.startswith("ts:subgraph_") and k.endswith("_proc_start")]
        stamps = tuple(ti[k] for k in parts)
        dsp = sum(ti[k[:-5] + "end"] - ti[k] for k in parts) / 1e6
        if not parts or dsp <= 0 or stamps == self.last_stamp:
            raise RuntimeError("Güncel DSP alt grafik kanıtı yok")
        self.runs += 1
        self.last_stamp = stamps
        self.meta.update(subgraphs=len(parts), verified_calls=self.runs)
        return pred, dict(pre=t - start, detector=stop - t, post=end - stop, dsp=dsp)


def evaluate(images, score, repeats, large=False):
    cv2.setNumThreads(1)
    d = Detector(score, large)
    files = sorted(images.glob("Z1-*.jpg"))
    if not files:
        raise ValueError("Açık tam kare girdisi yok")
    image = cv2.imread(str(files[0]))
    first = d.detect(image)[1]
    for i in range(20):
        d.detect(image)
    timing = []
    pred = {}
    for i in range(max(len(files), repeats)):
        p = files[i % len(files)]
        frame = cv2.imread(str(p))
        boxes, stats = d.detect(frame)
        if p.stem in pred and boxes != pred[p.stem]:
            raise RuntimeError("Aynı girdide farklı kutular")
        pred[p.stem] = boxes
        timing.append(stats)
    result = dict(
        meta=d.meta,
        first=first,
        warmup=20,
        measured={k: desc([x[k] for x in timing]) for k in first},
        n=len(files),
        cows=sum(map(len, pred.values())),
        pred=pred,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print("IZGE_RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("--score", type=float, default=0.1)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--large", action="store_true")
    a = p.parse_args()
    evaluate(a.images, a.score, a.repeats, a.large)
