"""TIDL YOLOX-S ve CPU merkez dedektörü. Örtüşen ikinci teklifleri teke indir."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algila import Detector, desc, now
from merkez import iou
from merkez_olc import Merkez


def combine(yolox, center):
    return list(yolox) + [box for box in center if all(iou(box[:4], b[:4]) < 0.50 for b in yolox)]


class Hybrid:
    def __init__(self, center, threads=1, parallel=False):
        self.first = Detector(0.40, True)
        self.second = Merkez(center, 0.35, threads)
        self.worker = ThreadPoolExecutor(max_workers=1) if parallel else None
        self.meta = dict(
            parallel=parallel,
            name="YOLOX-S + Izge Merkez",
            first=self.first.meta,
            second=self.second.meta,
            sha256=self.first.meta["sha256"] + "+" + self.second.meta["sha256"],
            score=0.35,
            priority="YOLOX-S",
            duplicate_iou=0.50,
        )

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=True)

    def detect(self, image):
        job = self.worker.submit(self.second.detect, image) if self.worker else None
        a, ti = self.first.detect(image)
        b, cpu = job.result() if job else self.second.detect(image)
        tick = now()
        result = combine(a, b)
        return result, {**ti, **{"cpu_" + k: v for k, v in cpu.items()}, "merge": now() - tick}


def run(args):
    cv2.setNumThreads(1)
    detector = Hybrid(args.center, args.threads)
    paths = sorted(args.images.glob("Z1-*.jpg"))
    preds = {}
    timings = defaultdict(list)
    for p in paths:
        x = cv2.imread(str(p))
        t = now()
        boxes, d = detector.detect(x)
        timings["combined"].append(now() - t)
        for k, v in d.items():
            timings[k].append(v)
        preds[p.stem] = boxes
    result = dict(
        n=len(paths),
        pred=preds,
        meta=detector.meta,
        measured={k: desc(v) for k, v in timings.items()},
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print("IZGE_RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("images", type=Path)
    a.add_argument("center", type=Path)
    a.add_argument("--threads", type=int, choices=(1, 2), default=1)
    run(a.parse_args())
