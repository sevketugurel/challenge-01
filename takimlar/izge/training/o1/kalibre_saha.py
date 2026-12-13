"""Gerçek PTS, önbellekli kutular ve 640 piksel saha kareleriyle nedensel tekrar."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import bisect
import json
import os
from time import perf_counter

import av
import cv2
import numpy as np
from aday import lines
from durus import Durus
from iliskiler import Iliski
from yama import patch
from birlesim import combine
from yerel_ti import suppress, EMBEDDED
from saha_aktarim import read, SHA
from paket import sha, SHA as POSTURE


def detected(source):
    row = None
    with source.open() as f:
        for line in f:
            value = json.loads(line)
            if value["side"] != "L":
                continue
            if value["method"] == "center":
                row = value
            elif value["method"] == "yolo":
                if row is None or row["id"] != value["id"] or row["t"] != value["t"]:
                    raise ValueError("Önbellek sırası bozuk")
                yield row["id"], row["t"], combine(suppress(value["boxes"]), row["boxes"])
                row = None


def annotate(image, latest, age, now, moment):
    h, w = image.shape[:2]
    if age <= 2.6:
        for box, _ in latest["selected"]:
            x, y, u, v = np.rint(np.array(box) * [w, h, w, h]).astype(int)
            cv2.rectangle(image, (x, y), (u, v), (40, 188, 248), 2)
    flag = latest["flag"] if age <= 2.6 else None
    text = {True: "ORTUSME", False: "AYRI", None: "BELIRSIZ"}[flag]
    view = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(29, 36, 46))
    cv2.putText(
        view,
        f"t {now:.2f}s  {text}  son ornek {age:.2f}s  " + ("ADAY" if now >= moment else ""),
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def clips(dest, folder, times, observed, selected):
    stamps = [row["t"] for row in observed]
    frames = 0
    for slot in selected:
        path = dest / (slot["id"] + ".mp4")
        before = bisect.bisect_left(times, slot["start"])
        after = bisect.bisect_right(times, slot["end"])
        local = times[before:after]
        if not local or any(b - a > 0.8 for a, b in zip(local, local[1:])):
            slot["clip"] = "gap"
            continue
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=2)
            stream.options = {"crf": "19", "preset": "veryfast"}
            for i, t in enumerate(local, before):
                item = observed[bisect.bisect_right(stamps, t + 1e-7) - 1]
                if item["t"] > t + 0.0001:
                    raise RuntimeError("Gelecek gözlem")
                im = cv2.imread(str(folder / f"{i:06}.jpg"))
                view = annotate(im, item, t - item["t"], t, slot["emitted"])
                if i == before:
                    stream.height, stream.width = view.shape[:2]
                    stream.pix_fmt = "yuv420p"
                for pkt in stream.encode(av.VideoFrame.from_ndarray(view, format="bgr24")):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        with av.open(str(path)) as check:
            count = sum(1 for f in check.decode(video=0) if not f.is_corrupt)
        if count != len(local):
            raise RuntimeError("Çıktı klibi bozuk")
        frames += count
        slot["clip"] = path.name
    return frames


def run(local, raw, control, dest):
    cv2.setNumThreads(1)
    cfg = local / "ornek01/ozel"
    data = read(cfg / "deney.json")
    record, camera = data["record"], data["camera"]
    manifest = read(raw / "ozet.json")
    model = local / "sonuclar/model/durus.onnx"
    if (
        read(local / "envanter/ayrim_v1.json")[record] != "gelistirme"
        or manifest["model"] != SHA
        or manifest["ti_model"] != EMBEDDED
        or sha(model) != POSTURE
    ):
        raise ValueError("Geliştirme kümeleri ve donmuş ağlar gerekli")
    source = local / "veri/kare" / record
    times = read(source / "index.json")["times"]
    motion = lines(local / "sonuclar/ham" / record / "observations.jsonl")
    anchors = read(cfg / "anchor.json")
    engine = Iliski(
        camera, record, delay=10, max_gap=2.6, regions={k: anchors[k] for k in ("L", "R")}
    )
    posture = Durus(model)
    dest.mkdir(parents=True)
    private = dest / "ozel"
    private.mkdir()
    observations = []
    events = []
    cnt = Counter()
    overhead = []
    pose = []
    for key, t, pred in detected(raw / "ozel/gozlem.jsonl"):
        i = int(key[1:])
        if abs(t - times[i]) > 0.0001 or abs(motion[i]["t"] - t) > 0.0001:
            raise ValueError("Kayıt saati uyumsuzluğu")
        image = cv2.imread(str(source / f"{i:06}.jpg"))
        if image is None or image.shape[:2] != (360, 640):
            raise ValueError("Örnek görüntü uyumsuz")
        boxes = [p[:4] for p in pred]
        begin = perf_counter()
        labels = []
        for box in boxes:
            try:
                crop = patch(image, box)
            except ValueError:
                labels.append(None)
                cnt["uncroppable"] += 1
                continue
            labels.append(float(posture.predict(crop)[0]))
            cnt["posture_calls"] += 1
        pose.append((perf_counter() - begin) * 1000)
        begin = perf_counter()
        msg, _ = engine.update(t, boxes)
        overhead.append((perf_counter() - begin) * 1000)
        left = engine.latest["L"]
        if engine.latest["R"]["flag"] is None:
            cnt["triple_unknown"] += 1
        pairs = [(boxes[j], labels[j]) for j in left["ids"]]
        if left["flag"] is None:
            cnt["unknown"] += 1
        else:
            cnt["observed"] += 1
        if left["flag"] is True:
            cnt["projection"] += 1
            if pairs[1][1] is not None and pairs[1][1] >= 0.50:
                cnt["lower_standing"] += 1
        row = dict(
            t=t,
            flag=left["flag"],
            score=left["score"],
            selected=pairs,
            motion=motion[i].get("global_motion"),
        )
        observations.append(row)
        for event in msg:
            if event["zone"] == "L" and pairs[1][1] is not None and pairs[1][1] >= 0.5:
                cnt["notices_lower_standing"] += 1
            events.append(dict(**event, motion=row["motion"]))
    baseline = [e for e in read(control / "ozel/events.json") if e["camera"] == "hybrid"]
    fields = ("zone", "onset", "threshold_at", "emitted")
    if len(observations) != 813 or [[e[k] for k in fields] for e in events] != [
        [e[k] for k in fields] for e in baseline
    ]:
        raise RuntimeError("Artımlı ve bağımsız tekrar farklı")
    # Sıralama ve bağlam klipleri yalnızca çevrimdışı incelemede üretilir.
    valid = [
        v["global_motion"]
        for v in motion
        if v.get("camera_state") == "ok" and v.get("global_motion") is not None
    ]
    low, high = np.percentile(valid, [25, 90])
    ranked = sorted(events, key=lambda e: (-e["fraction"], e["emitted"]))
    for i, e in enumerate(ranked, 1):
        e.update(
            id=f"GEO{i:02}",
            start=max(0, e["onset"] - 8),
            end=min(times[-1], e["emitted"] + 12),
            quality="two_projected_boxes",
            reason="persistent_projection",
            score_role="overlap_only",
        )
        e["duration_s"] = e["end"] - e["start"]
        cnt["low_motion"] += int(e["motion"] is not None and e["motion"] <= low)
        cnt["below_p90"] += int(e["motion"] is not None and e["motion"] < high)
    n = clips(private, source, times, observations, ranked)
    (private / "aday.json").write_text(json.dumps(ranked, allow_nan=False, indent=2))
    (private / "gozlem.json").write_text(json.dumps(observations, allow_nan=False))
    summary = dict(
        origin="local_real_video_cached_detections",
        detection_input="2560x1440",
        posture_input="640x360 cached jpeg",
        host="cpu",
        frames=len(observations),
        counters=dict(cnt),
        matched_temporal_replay=True,
        notices=len(events),
        clips=sum(e["clip"] != "gap" for e in ranked),
        clip_frames=n,
        median_relation_ms=float(np.median(overhead)),
        median_frame_posture_ms=float(np.median(pose)),
        posture_gate=False,
        verified_alerts=0,
    )
    (dest / "ozet.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    for name in ("local", "raw", "control", "dest"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
