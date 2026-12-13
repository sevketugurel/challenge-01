"""Sabit gözlem alanını kaynak çözünürlüğünde sınar. Görüntü ve notlar yereldir."""

import argparse
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
from envanter import read, save
from incele import load, put, rect, text

WIDTH, HEIGHT = 960, 640
DETAIL = set()  # Özel görüntü kimlikleri çıkarıldı.


def geometry(box, width=WIDTH, height=HEIGHT):
    x, y, u, v = np.asarray(box) * [2560, 1440, 2560, 1440]
    left = int(np.clip(round((x + u - width) / 8) * 4, 0, 2560 - width))
    top = int(np.clip(round((y + v - height) / 8) * 4, 0, 1440 - height))
    inner = [(x - left) / width, (y - top) / height, (u - left) / width, (v - top) / height]
    if any(c < 0 or c > 1 for c in inner):
        raise ValueError("Bölge kırpıma sığmadı")
    return left, top, inner


def source_frames(path, stamps):
    """Sunum zamanına göre konumlanır. Arama atladıysa kalanları sıralı çözer."""
    pending = sorted(set(stamps))
    with av.open(path) as cont:
        s = cont.streams.video[0]
        s.thread_count = 4
        t0 = next(cont.decode(s)).pts
        base = float(s.time_base)
        for sequential in (False, True):
            if not pending:
                break
            if sequential:
                cont.seek(t0, stream=s, backward=True, any_frame=False)
            current = iter(cont.decode(s))
            last = -100.0
            missing = []
            for target in pending:
                if not sequential and target - last > 2.8:
                    try:
                        cont.seek(
                            t0 + round(target / base), stream=s, backward=True, any_frame=False
                        )
                        current = iter(cont.decode(s))
                    except (ValueError, EOFError, OSError):
                        missing.append(target)
                        continue
                for frame in current:
                    if frame.pts is None or frame.is_corrupt:
                        continue
                    last = (frame.pts - t0) * base
                    if last + 0.019 < target:
                        continue
                    if abs(last - target) <= 0.019:
                        if (frame.width, frame.height) != (2560, 1440):
                            raise ValueError("Kaynak çözünürlüğü farklı")
                        yield target, last, frame
                        break
                    missing.append(target)
                    last = -100
                    break
                else:
                    missing.append(target)
                    last = -100
            pending = missing
    if pending:
        raise ValueError(f"Eşleşmeyen sunum damgası sayısı {len(pending)}")


def prepare(root):
    data, result = root / "veri", root / "sonuclar"
    paths = read(root / "envanter/paths.json")
    events = read(root / "inceleme/review.json")
    evidence = read(result / "event_support.json")
    folder = data / "odak"
    folder.mkdir(exist_ok=True)
    meta, requests, index = {}, defaultdict(lambda: defaultdict(list)), {}
    files = {}
    for e in events["events"] + events["comparisons"]:
        ident, rec = e["id"], e["record"]
        x, y, b = geometry(e["box"])
        if rec not in index:
            index[rec] = read(data / "kare" / rec / "index.json")["times"]
        info = dict(
            record=rec, box=b, left=x, top=y, signal=e["signal"], split=e["split"], frames=[]
        )
        meta[ident] = info
        for item in evidence[ident]["evidence"]:
            frame = item["frame"]
            j = int(frame.split("/")[1])
            stamp = index[rec][j]
            tag = f"{ident}_{j:06}"
            info["frames"].append(dict(tag=tag, frame=frame, t=stamp, full=item["coverage"]))
            for label in ("local", "small"):
                key = f"odak/{tag}_{label}"
                files[key] = str(folder / (key.split("/")[1] + ".png"))
            requests[rec][stamp].append((tag, frame, x, y))
    audit = {}
    for rec, lookup in requests.items():
        errors = []
        for t, actual, frame in source_frames(paths[rec]["path"], lookup):
            original = frame.to_ndarray(format="bgr24")
            for tag, key, x, y in lookup[t]:
                roi = original[y : y + HEIGHT, x : x + WIDTH]
                thumb = load(data / "kare" / (key + ".jpg"))[
                    y // 4 : (y + HEIGHT) // 4, x // 4 : (x + WIDTH) // 4
                ]
                down = cv2.resize(roi, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
                err = float(cv2.absdiff(down, thumb).mean())
                if err > 15:
                    raise ValueError(f"PTS görüntüsü ayrıştı {rec}")
                errors.append((abs(actual - t), err))
                put(folder / f"{tag}_local.png", roi)
                put(folder / f"{tag}_small.png", thumb)
        audit[rec] = dict(
            samples=len(errors),
            max_time_delta=round(max(e[0] for e in errors), 5),
            max_mae=round(max(e[1] for e in errors), 3),
        )
        print(rec, audit[rec], flush=True)
    save(result / "odak_hiza.json", audit)
    save(data / "odak.json", files)
    save(data / "odak_meta.json", meta)


def zoom(root):
    paths = read(root / "envanter/paths.json")
    view = root / "inceleme"
    dest = view / "yakin"
    dest.mkdir(exist_ok=True)
    counts = {}
    for e in read(view / "review.json")["events"]:
        ident = e["id"]
        if ident not in DETAIL:
            continue
        x, y, b = geometry(e["box"])
        video = dest / (ident + ".mp4")
        tmp = dest / (ident + ".tmp.mp4")
        # Ayrı bir arama, yalnız bu iki pencerede orijinalden 5 Hz. Ses veya üstveri yok.
        with av.open(paths[e["record"]]["path"]) as src, av.open(str(tmp), "w") as dst:
            stream = src.streams.video[0]
            stream.thread_count = 4
            t0 = next(src.decode(stream)).pts
            src.seek(t0 + round(e["start"] / float(stream.time_base)), stream=stream, backward=True)
            out = dst.add_stream("libx264", rate=5)
            out.width, out.height, out.pix_fmt = WIDTH, HEIGHT, "yuv420p"
            out.options = {"crf": "18", "preset": "veryfast"}
            n = 0
            for f in src.decode(stream):
                if f.pts is None or f.is_corrupt:
                    continue
                t = float((f.pts - t0) * f.time_base)
                due = e["start"] + n / 5
                if due >= e["end"] - 1e-6:
                    break
                if t < due - 0.019:
                    continue
                if abs(t - due) > 0.12:
                    raise ValueError("Kesinti üzerinden atlanamaz")
                im = f.to_ndarray(format="bgr24")[y : y + HEIGHT, x : x + WIDTH].copy()
                rect(im, b, (96, 221, 255))
                text(
                    im,
                    f"{ident}  {t:.2f} s   {'ONCE' if t < e['onset'] else 'IZLEME' if t < e['emitted'] else 'ADAY'}",
                )
                for packet in out.encode(av.VideoFrame.from_ndarray(im, format="bgr24")):
                    dst.mux(packet)
                n += 1
            for packet in out.encode():
                dst.mux(packet)
        with av.open(str(tmp)) as check:
            s = check.streams.video[0]
            if (
                (s.width, s.height, s.name, len(check.streams)) != (WIDTH, HEIGHT, "h264", 1)
                or sum(1 for _ in check.decode(s)) != n
                or abs(n / 5 - e["duration"]) > 0.21
            ):
                raise ValueError("Yakın plan doğrulaması başarısız")
        tmp.replace(video)
        counts[ident] = n
    save(root / "sonuclar/yakin.json", counts)
    print("Yakın plan", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=["prepare", "zoom"])
    a = p.parse_args()
    cv2.setNumThreads(1)
    (prepare if a.step == "prepare" else zoom)(a.root)
