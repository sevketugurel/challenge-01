"""PTS'ye göre oynatılan açık HEVC kıyası. Duruş yalnız yardımcı gözlemdir."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import resource
import sys
import time
from threading import Lock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algila import Detector, now, desc
from coz import Hardware
from durus import Durus
from yama import patch, tensor, CLASSES
from iliskiler import Iliski


def one(
    stream,
    idx,
    detector,
    posture,
    lock,
    rate,
    shrink,
    seconds,
    delay,
    aspect,
    audit,
    skip_stale,
    frames_per_still=None,
    regions=None,
):
    camera = "bench-" + str(idx)
    event_engine = Iliski(camera, "public_sequence", delay=delay, regions=regions)
    timings = defaultdict(list)
    counts = Counter()
    events = []
    audit_rows = []
    snapshots = []
    last_image = None
    pts0, previous = None, None
    start = now()
    due = 0
    for pts, sample in stream:
        if pts0 is None:
            pts0 = pts
            counts["first_wait_ms"] = round(now() - start, 3)
        elapsed = pts - pts0
        if elapsed + 1e-7 >= seconds:
            break
        if previous is not None and abs(pts - previous - 0.04) > 0.001:
            raise ValueError("Kesintili PTS")
        previous = pts
        counts["decoded"] += 1
        if elapsed + 1e-7 < due / rate:
            continue
        due += 1
        received = now()
        target = stream.ref + pts * 1e3
        age = received - target
        timings["age_on_pull"].append(age)
        if age > 1000 / rate:
            counts["late_before"] += 1
            if skip_stale:
                # Bayat kareler gözlenmiş bir düzelme olarak değerlendirilmez.
                counts["skipped_late"] += 1
                event_engine.stream.interrupt(camera, "public_sequence", elapsed)
                continue
        frame = stream.frame(sample, small=shrink)
        if aspect is not None:
            # Yalnız yeniden boyutlandırmada bilinen siyah kenarlıkları çıkar.
            height, width = frame.shape[:2]
            use = min(height, int(round(width / aspect)))
            start_y = (height - use) // 2
            frame = frame[start_y : start_y + use]
        ready = now()
        timings["to_bgr"].append(ready - received)
        with lock:
            timings["lock"].append(now() - ready)
            infer_start = now()
            boxes, detail = detector.detect(frame)
            timings["detector_wall"].append(now() - infer_start)
        for key, value in detail.items():
            timings[key].append(value)
        measured = []
        visible = [b[:4] for b in boxes]
        tic = now()
        for *box, _ in boxes:
            t = now()
            try:
                x = tensor([patch(frame, box)])
            except ValueError:
                counts["uncroppable"] += 1
                continue
            prep = now()
            z = posture.session.run(["logits"], {"gray": x})[0][0]
            inf = now()
            if not np.isfinite(z).all():
                raise ValueError("Duruş sayısal hatası")
            label = CLASSES[int(z.argmax())]
            measured.append(label)
            counts[label] += 1
            timings["crop_pre"].append(prep - t)
            timings["posture"].append(inf - prep)
            timings["posture_out"].append(now() - inf)
        next_stage = now()
        # Duruş etiketi geometrik incelemeyi hiçbir koşulda bastırmaz.
        image_index = round(elapsed * 25) // frames_per_still if frames_per_still else None
        cut = bool(frames_per_still and last_image is not None and image_index != last_image)
        last_image = image_index
        counts["source_cuts"] += int(cut)
        notices, pairs = event_engine.update(elapsed, visible, cut=cut)
        for view in event_engine.latest.values():
            counts["unobserved_regions"] += int(view["flag"] is None)
            counts["observed_regions"] += int(view["flag"] is not None)
        for ev in notices:
            ev.update(
                benchmark=True, scene_time="replayed_stills", at_emit_ms=round(now() - target, 4)
            )
            events.append(ev)
        end = now()
        if audit:
            audit_rows.append([round(elapsed, 6), boxes])
        timings["all_animals"].append(next_stage - tic)
        timings["relations"].append(end - next_stage)
        timings["processing"].append(end - received)
        timings["pts_to_result"].append(end - target)
        counts["late_results"] += int(end - target > 1000 / rate)
        counts["boxes"] += len(visible)
        counts["classified"] += len(measured)
        counts["empty"] += int(not visible)
        counts["pair_frames"] += int(pairs > 0)
        counts["selected"] += 1
        if len(snapshots) * 10 <= elapsed:
            snapshots.append(
                dict(
                    pts=round(elapsed, 3),
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    active_tracks=len(event_engine.tracks),
                    live_pairs=len(event_engine.stream.timers),
                    backlog_ms=round(age, 3),
                )
            )
    if not counts["decoded"] or not timings["posture"]:
        raise RuntimeError("Geçerli duruş çıkarımı yok")
    wall = (now() - start) / 1000
    duration = min(seconds, counts["decoded"] / 25.0)
    return dict(
        camera=camera,
        source=stream.detail,
        wall_s=wall,
        media_s=duration,
        stream_fps=counts["selected"] / wall,
        media_fps=counts["selected"] / duration,
        missing_source_frames=round(seconds * 25) - counts["decoded"],
        missing_samples=round(seconds * rate) - counts["selected"],
        stats=dict(counts),
        timing_ms={k: desc(v) for k, v in timings.items()},
        tracks=event_engine.index,
        reused=event_engine.reused,
        events=events,
        audit=audit_rows,
        snapshots=snapshots,
        backlog_end_ms=timings["age_on_pull"][-1],
    )


def benchmark(a):
    cv2.setNumThreads(1)
    if a.center:
        from birlesim import Hybrid

        d = Hybrid(a.center, a.threads, a.parallel)
    else:
        d = Detector(0.4 if a.large else 0.5, a.large)
    model = Durus(a.model)
    if model.providers != ["CPUExecutionProvider"]:
        raise RuntimeError("Duruş yolu CPU olmalı")
    scaled = (640, 360) if a.resize in ("msc", "dma") else None
    inputs = [Hardware(a.path, True, scaled, dma=a.resize == "dma") for _ in range(a.streams)]
    regions = json.loads(a.regions.read_text()) if a.regions else None
    lock = Lock()
    cpu = time.process_time()
    start = now()
    with ThreadPoolExecutor(max_workers=a.streams) as pool:
        pending = [
            pool.submit(
                one,
                source,
                i,
                d,
                model,
                lock,
                a.rate,
                a.resize == "cpu",
                a.seconds,
                a.delay,
                a.active_aspect,
                a.audit,
                a.skip_stale,
                a.frames_per_still,
                regions,
            )
            for i, source in enumerate(inputs)
        ]
        result = [r.result() for r in pending]
    wall = (now() - start) / 1000
    if a.center:
        d.close()
    report = dict(
        detector=d.meta,
        posture=model.providers,
        cpu_percent=100 * (time.process_time() - cpu) / wall,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        wall_s=wall,
        rate=a.rate,
        duplicate_streams=a.streams > 1,
        delay=a.delay,
        variant=a.resize,
        calibrated_regions=len(regions) if regions else 0,
        skip_stale=a.skip_stale,
        active_aspect=a.active_aspect,
        streams=result,
        frames_per_still=a.frames_per_still,
        origin="public_images_hevc_replay",
    )
    print("IZGE_RESULT " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--streams", type=int, default=1, choices=[1, 2])
    p.add_argument("--resize", choices=["native", "cpu", "msc", "dma"], default="cpu")
    p.add_argument("--rate", type=int, choices=[1, 2, 5, 10], default=2)
    p.add_argument("--seconds", type=int, choices=range(2, 121), default=20)
    p.add_argument("--delay", type=float, default=10.0)
    p.add_argument("--large", action="store_true")
    p.add_argument("--center", type=Path)
    p.add_argument("--parallel", action="store_true")
    p.add_argument("--threads", type=int, choices=(1, 2), default=1)
    p.add_argument("--active-aspect", type=float)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--skip-stale", action="store_true")
    p.add_argument(
        "--regions",
        type=Path,
        help="Çıktı kadrajındaki anonim, kalibre edilmiş ikili veya üçlü konumlar",
    )
    p.add_argument(
        "--frames-per-still", type=int, help="Her bağımsız açık fotoğrafın oynatıldığı kare sayısı"
    )
    args = p.parse_args()
    if args.frames_per_still is not None and args.frames_per_still < 1:
        p.error("Her fotoğrafta en az bir kare gerekir")
    if args.active_aspect is not None and not (1 <= args.active_aspect <= 6):
        p.error("Geçersiz kalibrasyon oranı")
    benchmark(args)
