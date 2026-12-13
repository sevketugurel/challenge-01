"""Kapalı hareket incelemesi. Özgün HEVC zamanına göre 5 Hz, sessiz ve dar kadrajlı kesitler."""

import argparse
import os
import random
import json
from pathlib import Path
import cv2
import av
from dondur import BASE, A, read, check, sha
from ortak01 import write
from ikinci import canonical


def cut(path, target, times, row):
    first, last = row["first"], row["last"]
    for _ in range(8):
        if first > 0 and times[first] - times[first - 1] < 0.75:
            first -= 1
        if last < len(times) - 1 and times[last + 1] - times[last] < 0.75:
            last += 1
    left, right = times[first], times[last]
    n = 0
    delays = []
    with av.open(str(path)) as source, av.open(str(target), "w") as media:
        inp = source.streams.video[0]
        inp.thread_count = 3
        base = next(source.decode(inp)).pts
        source.seek(base + int(left / float(inp.time_base)), stream=inp, backward=True)
        video = media.add_stream("libx264", rate=5)
        video.width, video.height, video.pix_fmt = 640, 680, "yuv420p"
        video.options = {"crf": "19", "preset": "veryfast", "threads": "2"}
        for frame in source.decode(inp):
            if frame.is_corrupt or frame.pts is None:
                continue
            pts = float((frame.pts - base) * frame.time_base)
            due = left + n / 5
            if due > right + 0.0001:
                break
            if pts + 1e-6 < due:
                continue
            check(pts - due < 0.18, "Zaman kesintisi")
            delays.append(pts - due)
            img = frame.to_ndarray(format="bgr24")[250:1440, 244:1364]
            image = cv2.resize(img, (640, 680), interpolation=cv2.INTER_AREA)
            for packet in video.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                media.mux(packet)
            n += 1
        for packet in video.encode():
            media.mux(packet)
    check(n >= 98, "Eksik kesit")
    with av.open(str(target)) as media:
        check(
            len(media.streams) == 1 and sum(1 for _ in media.decode(video=0)) == n, "Tekrar çözme"
        )
    return dict(sha256=sha(target), from_s=left, to_s=right, frames=n, max_lateness=max(delays))


def run(work, output):
    cv2.setNumThreads(1)
    rec = read(A / "deney.json")["record"]
    check(read(BASE / "envanter/ayrim_v1.json")[rec] == "gelistirme", "Kaynak bölümü")
    path = read(BASE / "envanter/paths.json")[rec]["path"]
    times = read(BASE / "veri/kare" / rec / "index.json")["times"]
    picks = read(work / "pencereler.json")
    random.Random(81).shuffle(picks)
    output.mkdir(parents=True, exist_ok=True)
    check(not (work / "gizli.json").exists(), "Kesit eşlemesi kilitli")
    entries = {}
    for i, v in enumerate(picks, 1):
        uid = f"T{i:02}"
        target = output / (uid + ".mp4")
        part = target.with_suffix(".part.mp4")
        info = cut(path, part, times, v)
        part.replace(target)
        entries[uid] = dict(v, **info)
        print(uid, info["frames"], flush=True)
    batch = canonical(entries)[:16]
    write(work / "gizli.json", dict(batch=batch, entries=entries))
    role = ["üstteki" if v["role"] == 0 else "alttaki" for v in entries.values()]
    html = (
        Path(__file__)
        .with_name("klip.html")
        .read_text()
        .replace("__ID__", batch)
        .replace("__REGION__", json.dumps(role))
    )
    (output / "index.html").write_text(html)
    print(
        "Klip",
        len(picks),
        "yeniden çözülen kare",
        sum(r["frames"] for r in entries.values()),
        flush=True,
    )


def join(work, labels, out):
    m = read(work / "gizli.json")
    d = read(labels)
    check(
        m["batch"] == canonical(m["entries"])[:16] == d["batch"]
        and set(d["labels"]) == set(m["entries"]),
        "Klip eşleşmesi",
    )
    result = {}
    for k, v in m["entries"].items():
        y = d["labels"][k]
        check(
            y in ("rest", "feeding", "grooming", "ordinary", "effort", "other", "uncertain"),
            "Etiket",
        )
        result[k] = dict(
            human=y, proxy=v["signal"], bursts=v["bursts"], motion=v["motion"], net=v["net"]
        )
    check(not out.exists(), "Sonuç dosyası mevcut")
    write(out, result)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--labels", type=Path)
    a = p.parse_args()
    if a.labels:
        join(a.work, a.labels, a.out)
    else:
        run(a.work, a.out)
