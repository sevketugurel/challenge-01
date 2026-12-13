"""Aynı piksel sözleşmesinde mevcut hibrit ile ikinci merkez geçişini çalıştır."""

import hashlib
from time import perf_counter as clock
from pathlib import Path
import cv2
import numpy as np
from algila import Detector
from yerel_ti import Yolo, suppress, EMBEDDED
from merkez import resize
from merkez_olc import Merkez
from durus import Durus
from yama import patch
from politika import policy, predict
from uzlasma import configs, vote

CHECKS = {
    "merkez.onnx": "9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a",
    "durus.onnx": "9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37",
}
# Yalnız 61 açık doğrulama karesinde denenmiş, prototipe ait ayrı dosyalar.
RESEARCH = {
    "ema5.onnx": "d2df7cb2bf79d57f8031e1bf40221bee986efba05862baf497206cc681adb668",
    "control5.onnx": "ee1a0bb7f6b7b44f86b4e1ac06bd472ebb3c327124f2a12ff5cd4e2b39d83429",
}
POLICIES = ["base", *configs()]


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Pipeline:
    def __init__(self, center, posture, ti=None, artifacts=None, post_artifacts=None):
        cv2.setNumThreads(1)
        fixed = CHECKS["merkez.onnx"]
        name = Path(center).name
        self.center_sha = digest(center)
        if (
            self.center_sha != RESEARCH.get(name, fixed)
            or digest(posture) != CHECKS["durus.onnx"]
        ):
            raise ValueError("Model kaynağı")
        if self.center_sha != fixed and artifacts is not None:
            raise ValueError("Araştırma modeli için eski merkez derlemesi kullanılamaz")
        self.board = ti is None
        start = clock()
        self.y = Detector(0.40, True) if self.board else Yolo(ti)
        if self.board and self.y.meta["sha256"] != EMBEDDED:
            raise ValueError("TI sürümü")
        self.c = Merkez(center, artifacts=artifacts)
        self.pose = Durus(posture, post_artifacts)
        self.init_ms = 1000 * (clock() - start)
        self.n = 0
        self.c_calls = 0
        self.pose_calls = 0

    def profile(self):
        return dict(
            init_ms=self.init_ms,
            ti_on_board=self.board,
            ti_onnx=EMBEDDED,
            onnx={**CHECKS, "merkez.onnx": self.center_sha},
            detections=self.n,
            center_calls=self.c_calls,
            posture_calls=self.pose_calls,
            ti_dsp_calls=self.y.runs if self.board else 0,
            ti_partitions=self.y.meta.get("subgraphs") if self.board else None,
            center_dsp_calls=self.c.profile.calls if self.c.profile else 0,
            posture_dsp_calls=self.pose.profile.calls if self.pose.profile else 0,
        )

    def run(self, img, name):
        cfg = policy() if name == "base" else configs()[name]
        t0 = clock()
        if self.board:
            y, d = self.y.detect(img)
        else:
            y, d = suppress(self.y.detect(img)), {}
        t1 = clock()
        views = {}
        wide = img.shape[1] / img.shape[0] > 2.5
        for which in cfg["views"] if wide or not cfg.get("wide_only") else ["full"]:
            is_flip = which == "flip"
            gray = cv2.cvtColor(
                cv2.flip(img, 1) if is_flip else img, cv2.COLOR_BGR2GRAY
            )
            grid = self.c.sess.run(["grid"], {"gray": resize(gray)[None, None]})[0][0]
            if self.c.profile:
                self.c.profile.read(self.c.sess)
            if not np.isfinite(grid).all():
                raise ValueError("Geçersiz ızgara")
            self.c_calls += 1
            views[which] = dict(
                grid=grid,
                tr=(1, 0, -1, 1) if is_flip else (0, 0, 1, 1),
                y=y if not is_flip else [],
            )
        t2 = clock()
        boxes = (vote if "single" in cfg else predict)(views, cfg, wide)
        t3 = clock()
        poses = []
        for box in boxes:
            poses.append(int(np.argmax(self.pose.predict(patch(img, box[:4])))))
            self.pose_calls += 1
        t4 = clock()
        self.n += 1
        stages = dict(
            yolox_ms=1000 * (t1 - t0),
            center_ms=1000 * (t2 - t1),
            merge_ms=1000 * (t3 - t2),
            posture_crops_ms=1000 * (t4 - t3),
            wall_ms=1000 * (t4 - t0),
        )
        if "dsp" in d:
            stages["yolox_dsp_ms"] = d["dsp"]
        return boxes, poses, stages


def arguments(p):
    p.add_argument("center", type=Path)
    p.add_argument("posture", type=Path)
    p.add_argument(
        "--host-ti", type=Path, help="Yalnız yerel CPU. Kartta boş bırakılır."
    )
    p.add_argument("--center-artifacts", type=Path)
    p.add_argument("--posture-artifacts", type=Path)
    p.add_argument("--policy", choices=POLICIES, default="base")


def load(a):
    return Pipeline(
        a.center, a.posture, a.host_ti, a.center_artifacts, a.posture_artifacts
    )
