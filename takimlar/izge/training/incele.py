"""Çevrimdışı inceleme. Özel yollar HTML'ye girmez. Kaynak dosyalar okunur."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from aday import lines
from envanter import read, save
from poz import path


def rect(img, b, color, txt=None):
    h, w = img.shape[:2]
    x, y, u, v = [round(d * s) for d, s in zip(b, (w, h, w, h))]
    cv2.rectangle(img, (x, y), (u, v), color, 2)
    if txt:
        cv2.putText(
            img, txt, (x, max(17, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA
        )


def text(img, caption):
    cv2.rectangle(img, (0, 0), (img.shape[1], 27), (17, 30, 38), -1)
    cv2.putText(
        img, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 235, 235), 1, cv2.LINE_AA
    )


def load(p):
    im = cv2.imread(str(p))
    if im is None:
        raise ValueError("Hazırlanmış kare eksik")
    return im


def put(p, im):
    if not cv2.imwrite(str(p), im):
        raise IOError("Çıktı yazılamadı")


def contact(tiles, ncol, out, width=430):
    h = round(360 * width / 640)
    grid = np.full((((len(tiles) + ncol - 1) // ncol) * h, ncol * width, 3), 23, np.uint8)
    for i, img in enumerate(tiles):
        j, k = divmod(i, ncol)
        grid[j * h : (j + 1) * h, k * width : (k + 1) * width] = cv2.resize(
            img, (width, h), interpolation=cv2.INTER_AREA
        )
    put(out, grid)


def video(event, root, dest):
    idx = read(root / "kare" / event["record"] / "index.json")["times"]
    target = dest / (event["id"] + ".mp4")
    # Değişken PTS aralıklarını koru. Çıktı sabit 2 Hz, en yakın ölçüm, sessiz.
    times = np.arange(event["start"], event["end"], 0.5)
    frames = [int(np.argmin(np.abs(np.asarray(idx) - t))) for t in times]
    args = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "640x360",
        "-r",
        "2",
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        "-y",
        str(target),
    ]
    process = subprocess.Popen(args, stdin=subprocess.PIPE)
    key = []
    try:
        for i, j in enumerate(frames):
            t = idx[j]
            frame = load(root / "kare" / event["record"] / f"{j:06}.jpg")
            if abs(t - times[i]) > 0.6:
                frame.fill(0)
                text(frame, "VERI KESINTISI")
            else:
                state = (
                    "ONCESI" if t < event["onset"] else "IZLEME" if t < event["emitted"] else "ADAY"
                )
                if event["rank"] is None:
                    state = "KARSILASTIRMA"
                color = (112, 220, 242) if state == "ADAY" else (191, 220, 86)
                rect(frame, event["box"], color, event["zone"])
                text(
                    frame,
                    f"{event['id']}   {event['camera']}   {event['record']}   {t:07.2f} s   {state}   {event['signal']}",
                )
            process.stdin.write(frame.tobytes())
            if i in (0, len(frames) // 2, len(frames) - 1):
                key.append(frame.copy())
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise OSError("Yerel video kodlama başarısız")
    contact(key, 3, dest / (event["id"] + ".jpg"), 360)
    return len(frames)


def sheets(data, result, dest):
    album = []
    for folder in sorted((result / "ham").glob("R1-*")):
        record = folder.name
        observations = lines(folder / "observations.jsonl")
        config = read(data / "bolge" / (record + ".json"))
        valid = [(i, v) for i, v in enumerate(observations) if v["camera_state"] == "ok"]
        tiles = []
        if not valid:
            continue
        count = min(4, len(valid) // 2)
        for i in range(count):
            part = valid[i * len(valid) // count : (i + 1) * len(valid) // count]

            def local(x):
                return max([f[0] for f in x[1]["obs"].values() if f] or [0.0])

            sel = sorted(part, key=local)
            for name, (idx, row) in zip(
                ["low", "mid", "high"], (sel[0], sel[len(sel) // 2], sel[-1])
            ):
                im = load(data / "kare" / record / f"{idx:06}.jpg")
                for key, r in config["zones"].items():
                    rect(im, r["box"], (42, 196, 253), key)
                text(im, f"{record}   {row['t']:07.2f} s   {name}   local {local((idx, row)):.3f}")
                tiles.append(im)
        contact(tiles, 3, dest / (record + ".jpg"))
        album.append(record)
    groups = read(data / "kanallar.json")
    ann = {r["id"]: r for r in read(data / "pseudo-v1.json")["samples"]}
    for group, d in groups.items():
        tiles = []
        for k in d["selected"]:
            img = load(path(data, k))
            boxes = ann[k]["boxes"]
            for _s, *b in boxes:
                rect(img, b, (52, 213, 234))
            text(
                img,
                f"{group}   {k}   boxes {len(boxes)}   " + ("mono" if ann[k]["mono"] else "color"),
            )
            tiles.append(img)
        contact(tiles, 4, dest / (group + ".jpg"), 400)
        album.append(group)
    pose = read(result / "poz.json", {})
    for group in sorted({v["group"] for v in pose.values()}):
        tiles = []
        for k, v in pose.items():
            if v["group"] != group:
                continue
            img = load(path(data, k))
            for row, (_, *box) in zip(v["poses"], ann[k]["boxes"]):
                rect(img, box, (155, 163, 151))
                xy = np.rint(np.array(row["xy"]) * [640, 360]).astype(int)
                for p, good in zip(xy, row["good"]):
                    if good:
                        cv2.circle(img, tuple(p), 3, (50, 206, 240), -1)
                if row["axis_deg"] is not None:
                    cv2.line(img, tuple(xy[3]), tuple(xy[4]), (210, 240, 58), 2)
            text(img, group + "   " + k + "   AP10K - unverified")
            tiles.append(img)
        contact(tiles, 2, dest / ("pose_" + group + ".jpg"), 540)
        album.append("pose_" + group)
    return album


def page(dest, subset, album):
    subset = [dict(e, zoom=(dest / "yakin" / (e["id"] + ".mp4")).is_file()) for e in subset]
    tpl = Path(__file__).with_name("incele.html").read_text()

    def pack(obj):
        return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")

    content = tpl.replace("__EVENTS__", pack(subset)).replace("__ALBUM__", pack(album))
    (dest / "index.html").write_text(content)


def build(data, result, dest):
    selected = read(dest / "review.json")
    subset = [x for x in selected["events"] + selected["comparisons"] if x["review"]]
    folder = dest / "media"
    folder.mkdir(exist_ok=True)
    frames = {}
    for event in subset:
        frames[event["id"]] = video(event, data, folder)
    album = sheets(data, result, folder)
    page(dest, subset, album)
    save(dest / "render.json", dict(frames=frames, album=album))
    print(len(subset), "klip", sum(frames.values()), "kare", len(album), "sayfa")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for key in ("data", "results", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--page-only", action="store_true")
    a = p.parse_args()
    if a.page_only:
        selected = read(a.out / "review.json")
        subset = [x for x in selected["events"] + selected["comparisons"] if x["review"]]
        page(a.out, subset, read(a.out / "render.json")["album"])
    else:
        build(a.data, a.results, a.out)
