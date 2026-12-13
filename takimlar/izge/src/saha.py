"""Gerçek kareler için tek geçişli akış. İnceleme adayları doğrulanmış olay değildir."""

import argparse
import json
import math
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from akis import Akis, Ayar, ilerle
from gozlem import Gozlemci


def cached(folder):
    times = json.loads((folder / "index.json").read_text())["times"]
    for i, t in enumerate(times):
        frame = cv2.imread(str(folder / f"{i:06}.jpg"))
        if frame is None:
            raise OSError(f"Eksik hazırlanmış kare {i}")
        yield t, frame


def opencv_frames(path, audit, hz=2.0):
    """Yalnız yerel kayıt. OpenCV gerçek sunum zamanı sağlamıyorsa süre uydurma."""
    if not Path(path).is_file() or not math.isfinite(hz) or hz <= 0:
        raise ValueError("Okunabilir yerel video ve pozitif örnekleme hızı gerekli")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Yerel video çözülemedi")
    audit.update(
        backend=capture.getBackendName(),
        decoded=0,
        samples=0,
        invalid_pts=0,
        missing_pts=0,
        gaps=0,
        max_gap=0.0,
        failed_read=0,
    )
    first = last = None
    due = bad = 0
    try:
        while capture.grab():
            audit["decoded"] += 1
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(now) or (last is not None and now <= last):
                audit["invalid_pts" if math.isfinite(now) else "missing_pts"] += 1
                bad += 1
                if bad >= 8:
                    raise ValueError("Çözücü artan zaman damgası vermiyor")
                continue
            if first is None:
                first = now
            if last is not None:
                delta = now - last
                audit["gaps"] += int(delta > 0.25)
                audit["max_gap"] = max(audit["max_gap"], round(delta, 6))
            last = now
            bad = 0
            t = round(now - first, 6)
            audit["end"] = t
            if t + 1e-7 < due / hz:
                continue
            due = math.floor(t * hz + 1e-7) + 1
            ok, frame = capture.retrieve()
            audit["samples"] += 1
            if not ok or frame is None:
                audit["failed_read"] += 1
                yield t, None
            elif frame.shape[1] * 9 != frame.shape[0] * 16:
                raise ValueError("Bölge kalibrasyonu 16:9 görüntü gerektirir")
            else:
                yield t, cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    finally:
        capture.release()


class Kamera:
    def __init__(self, camera, regions, cfg=None):
        self.name = camera
        self.record = regions["record"]
        self.cfg = cfg or Ayar()
        self.warm = float(regions["calibration_end"])
        self.vision = Gozlemci(regions["zones"], self.cfg.gap)
        self.alarm = Akis(self.cfg)
        self.last = None

    def update(self, t, frame):
        ilerle(self.last, t)
        self.last = t
        if t <= self.warm:
            return [], {"t": t, "camera_state": "calibration", "obs": {}, "states": {}}
        obs, detail = self.vision.update(t, frame)
        events, states = [], {}
        for zone, measurement in obs.items():
            alarms, status = self.alarm.update(self.name, self.record, zone, t, measurement)
            events.extend(alarms)
            states[zone] = status
        return events, dict(t=t, camera_state=detail.pop("state"), obs=obs, states=states, **detail)


def rss_mib():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        2,
    )


def run(source, camera, regions, dest, cfg=None, mode="cached", log=True):
    """Kaynak yineleyicisinden sonraki kareyi istemeden önce olayları günlüğe gönder."""
    stream = Kamera(camera, regions, cfg)
    nzone = len(regions["zones"])
    target = dest / stream.record
    target.mkdir(parents=True, exist_ok=True)
    counts, states, signals = Counter(), Counter(), Counter()
    times, spans = [], []
    valid = observed = usable = 0.0
    last = None
    shift, all_motion = [], []
    start = time.perf_counter()
    previous = set()
    with (
        (target / "events.jsonl").open("w", buffering=1) as out,
        (target / "observations.jsonl").open("w") as trace,
    ):
        for idx, (t, bgr) in enumerate(source):
            tic = time.perf_counter_ns()
            alarms, item = stream.update(t, bgr)
            duration = (time.perf_counter_ns() - tic) / 1e6
            times.append(duration)
            for a in alarms:
                a["index"] = idx
                out.write(json.dumps(a, allow_nan=False) + "\n")
                signals[a["signal"]] += 1
            if log:
                trace.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")
            counts[item["camera_state"]] += 1
            states.update(item["states"].values())
            current = {k for k, state in item["states"].items() if state == "valid"}
            if last is not None and t - last <= stream.cfg.gap:
                dt = t - last
                observed += dt
                valid += dt * len(current & previous) / nzone
                if current & previous:
                    usable += dt
            elif last is not None:
                spans.append([last, t])
            previous = current
            last = t
            if item.get("shift") is not None:
                shift.append(item["shift"])
            if "global_motion" in item:
                all_motion.append(item["global_motion"])
    elapsed = time.perf_counter() - start
    if last is None:
        raise ValueError("Boş akış")

    def quant(vals):
        return [round(float(x), 5) for x in np.percentile(vals, [50, 95, 99])] if vals else []

    results = dict(
        camera=camera,
        record=stream.record,
        mode=mode,
        origin="auto_unverified",
        config=asdict(stream.cfg),
        zones=nzone,
        calibration_end=stream.warm,
        frames=len(times),
        end=last,
        gaps=spans,
        observed_s=round(observed, 4),
        valid_camera_s=round(usable, 4),
        valid_zone_mean_s=round(valid, 4),
        coverage=round(valid / max(last, 1e-9), 5),
        camera_states=dict(counts),
        zone_states=dict(states),
        candidates=sum(signals.values()),
        signals=dict(signals),
        per_valid_hour=round(sum(signals.values()) * 3600 / usable, 3) if usable else None,
        suppressed=sum(t.suppressed for t in stream.alarm.tracks.values()),
        shift_px=quant(shift),
        global_motion=quant(all_motion),
        elapsed_s=round(elapsed, 3),
        fps=round(len(times) / elapsed, 3),
        latency_ms=quant(times),
        mean_ms=round(float(np.mean(times)), 4),
        rss_mib=rss_mib(),
    )
    (target / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(
        stream.record,
        results["frames"],
        "kapsama",
        results["coverage"],
        "olay",
        dict(signals),
        "ms",
        results["mean_ms"],
        "fps",
        results["fps"],
        flush=True,
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("regions", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("records", nargs="+", help="anonim kamera=kayıt")
    p.add_argument("--config", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--opencv", action="store_true", help="Yerel yol eşlemesi, yalnız OpenCV ve NumPy"
    )
    mode.add_argument(
        "--raw",
        action="store_true",
        help="Girdi, kimlik ve izinli yol eşlemesidir. PyAV gerektirir.",
    )
    arg = p.parse_args()
    cv2.setNumThreads(1)
    cfg = Ayar(**json.loads(arg.config.read_text())) if arg.config else Ayar()
    for key in arg.records:
        cam, rec = key.split("=")
        if not cam.isalnum() or not rec.replace("-", "").isalnum():
            raise ValueError("Hatalı anonim kimlik")
        calib = json.loads((arg.regions / (rec + ".json")).read_text())
        if calib["record"] != rec:
            raise ValueError("Bölge-kayıt uyuşmazlığı")
        if arg.opencv or arg.raw:
            decoder = {}
            path = json.loads(arg.folder.read_text())[rec]["path"]
            if arg.raw:
                from ornekle import frames

                source = frames(path, audit=decoder)
            else:
                source = opencv_frames(path, decoder)
        else:
            source = cached(arg.folder / rec)
        name = "raw" if arg.raw else "opencv" if arg.opencv else "cached"
        run(source, cam, calib, arg.dest, cfg, name)
        if arg.raw or arg.opencv:
            (arg.dest / rec / "decode.json").write_text(json.dumps(decoder))
