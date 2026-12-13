"""Süreli önerileri orijinal kayıttan, yalnız geçmiş ölçümleri işaretleyerek kes."""

import argparse
import bisect
import os
from pathlib import Path

import av
import cv2
from envanter import read, save
from komsu_hazirla import pixels
from komsu_tara import normalized


def encode(path, dest, event, bundle):
    windows, keys, times, rows, boxes, poses = bundle
    a, b, c, d = normalized(windows["sol"], windows["genel"])

    def point(x, y):
        return round((x - a) / (c - a) * 768), round((y - b) / (d - b) * 816)

    tmp = dest.with_suffix(".part.mp4")
    hz = 5
    n = 0
    observed = False
    with av.open(path) as src, av.open(str(tmp), "w") as dst:
        stream = src.streams.video[0]
        stream.thread_count = 3
        base = next(src.decode(stream)).pts
        x, y, u, v = pixels(windows["sol"], windows["genel"], (stream.height, stream.width))
        out = dst.add_stream("libx264", rate=hz)
        out.width, out.height, out.pix_fmt = 768, 864, "yuv420p"
        out.options = {"crf": "19", "preset": "veryfast"}
        src.seek(base + int(event["start"] / float(stream.time_base)), stream=stream, backward=True)
        for frame in src.decode(stream):
            if frame.is_corrupt or frame.pts is None:
                continue
            t = float((frame.pts - base) * frame.time_base)
            due = event["start"] + n / hz
            if due >= event["end"] - 1e-7:
                break
            if t < due - 0.018:
                continue
            if t - due > 0.12:
                raise ValueError("Pencere zamanında görüntü kesintisi")
            im = cv2.resize(
                frame.to_ndarray(format="bgr24")[y:v, x:u], (768, 816), interpolation=cv2.INTER_AREA
            )
            j = bisect.bisect_right(times, t + 1e-7) - 1
            if j >= 0 and 0 <= t - times[j] < 0.40:
                key = keys[j]
                obs = rows[key]["sides"]["L"]
                if obs["flag"] is True:
                    pred = poses[key]["sol"]
                    for i, z in enumerate(boxes[key]["views"]["sol"]["standard"]["boxes"]):
                        color = (220, 240, 90) if i else (100, 210, 250)
                        cv2.rectangle(im, point(*z[:2]), point(*z[2:]), color, 2)
                    for ix in obs["foot_index"]:
                        cv2.circle(im, point(*pred["top"]["position"][ix]), 9, (80, 105, 255), 3)
                    cv2.circle(im, point(*pred["bottom"]["position"][2]), 8, (220, 245, 121), 3)
                    observed |= key == event["frame"]
            stage = (
                "ONCESI"
                if t < event["onset"]
                else "GOZLEM"
                if t < event["emitted"]
                else "INCELEME ADAYI"
            )
            im = cv2.copyMakeBorder(im, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 36, 27))
            cv2.putText(
                im,
                f"{event['id']}   {t:.2f} s      {stage}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (214, 233, 241),
                1,
                cv2.LINE_AA,
            )
            for pkt in out.encode(av.VideoFrame.from_ndarray(im, format="bgr24")):
                dst.mux(pkt)
            n += 1
        for pkt in out.encode():
            dst.mux(pkt)
    with av.open(str(tmp)) as chk:
        st = chk.streams.video[0]
        if (len(chk.streams), st.name, st.width, st.height) != (
            1,
            "h264",
            768,
            864,
        ) or not observed:
            raise ValueError("Sessiz klip veya işaret eksik")
        if (
            sum(not f.is_corrupt for f in chk.decode(st)) != n
            or abs(n / hz - (event["end"] - event["start"])) > 0.22
        ):
            raise ValueError("Klip süresi veya çözme hatası")
    tmp.replace(dest)
    return n


def run(root):
    o = root / "ozel"
    out = root / "inceleme"
    out.mkdir(exist_ok=True)
    paths = read(Path(".yerel/envanter/paths.json"))
    cfg = read(o / "deney.json")
    record = cfg["record"]
    if read(Path(".yerel/envanter/ayrim_v1.json"))[record] != "gelistirme":
        raise ValueError("Yalnız geliştirme klibi")
    windows = read(o / "kirpim.json")
    rows = read(o / "yogun_kanit.json")
    times = [d["t"] for d in rows.values()]
    bundle = (
        windows,
        list(rows),
        times,
        rows,
        read(o / "yogun_bulgu.json"),
        read(o / "yogun_poz.json"),
    )
    results = []
    for e in read(o / "zaman_pencereleri.json")["selected"]:
        if e["record"] != record or e["verified"] or not e["id"][1:].isdigit() or e["id"][0] != "K":
            raise ValueError("Beklenmeyen aday")
        name = e["id"] + ".mp4"
        frames = encode(paths[record]["path"], out / name, e, bundle)
        results.append(
            dict(
                path=name,
                style="clip",
                side="L",
                state="review",
                record=record,
                id=e["id"],
                frames=frames,
                start=e["start"],
                end=e["end"],
                emitted=e["emitted"],
            )
        )
        print(e["id"], frames, flush=True)
    save(out / "klip.json", results)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    cv2.setNumThreads(1)
    run(p.parse_args().root)
