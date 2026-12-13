"""Arşivde süreklilik ve kaynak denetimi. Yeni çıkarımlar eski işaretleri değiştirmez."""

import argparse
import hashlib
import os
from pathlib import Path
import cv2
import numpy as np
import av
from dondur import BASE, A, R, verify, sha, check, read
from durus import Durus
from yama import patch
from komsu_tara import normalized
from ortak01 import write


def thumbnail(im):
    grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    return cv2.resize(grey, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)


def process(frozen, out):
    cv2.setNumThreads(1)
    info = verify(frozen)
    m = read(frozen / R / "kor/ozel/esleme.json")["entries"]
    w = read(frozen / A / "kirpim.json")
    inputs = {s: read(frozen / A / (s + "_bulgu.json")) for s in ["arsiv", "benzer"]}
    paths = read(BASE / "envanter/paths.json")
    channels = read(BASE / "envanter/channels.json")
    files = read(BASE / "envanter/files.json")
    split = read(frozen / BASE / "envanter/ayrim_v1.json")
    check(
        sha(BASE / "envanter/ayrim_v1.json") == sha(frozen / BASE / "envanter/ayrim_v1.json"),
        "Ayrım değişti",
    )
    ref = read(frozen / A / "deney.json")
    model = BASE / "sonuclar/model/durus.onnx"
    check(sha(model) == info["models"]["durus"], "Duruş sürümü")
    posture = Durus(model)
    out.mkdir(exist_ok=False, parents=True)
    source = {}
    thumbnails = []
    for uid, e in sorted(m.items()):
        k = e["key"]
        check(
            split[k] == "tarama"
            and files[k]["kind"] == "snapshot"
            and channels[k]["channel"] == ref["channel"],
            "Kaynak kapsamı",
        )
        path = Path(paths[k]["path"])
        check(sha(path) == files[k]["sha256"], "Kaynak değişmiş")
        with av.open(str(path)) as c:
            frames = iter(c.decode(video=0))
            f = next(frames)
            check(
                not f.is_corrupt
                and next(frames, None) is None
                and (f.width, f.height) == (2560, 1440),
                "Tek kare koşulu",
            )
            im = f.to_ndarray(format="bgr24")
        thumbnails.append(thumbnail(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)))
        wide = e["view"] + "_genis"
        x, y, a, b = np.rint(
            np.array(normalized(w[wide], w["genel"])) * [2560, 1440, 2560, 1440]
        ).astype(int)
        jpeg = cv2.imencode(".jpg", im[y:b, x:a], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        check(
            hashlib.sha256(jpeg.tobytes()).hexdigest() == info["images"][uid + "b.jpg"],
            "Tam kare ile inceleme eşleşmiyor",
        )
        views = inputs[e["section"]][k]["views"]
        pred = {}
        for n, v in (("wide", wide), ("tight", e["view"])):
            boxes = views[v]["standard" if e["side"] == "L" else "weak"]["boxes"]
            pred[n] = [round(float(posture.predict(patch(im, box))[1]), 6) for box in boxes]
        source[uid] = dict(
            decoded_frames=1,
            seconds=files[k]["seconds"],
            clock_verified=channels[k]["clock_verified"],
            has_timestamp=channels[k]["has_timestamp"],
            verified_wide_crop=True,
            posthoc_p_lying=pred,
        )
    # Küçük resim farkı bir bağlantıyı kanıtlamaz. Yalnızca olası birebir eşleşme taranır.
    thumbs = np.stack(thumbnails)
    closest = np.full(len(thumbs), np.inf)
    count = 0
    dev = [k for k, s in split.items() if s == "gelistirme"]
    for rec in dev:
        root = BASE / "veri/kare" / rec
        times = read(root / "index.json")["times"]
        for i in range(len(times)):
            image = cv2.imread(str(root / f"{i:06}.jpg"), 0)
            check(image is not None, "Eksik zaman örneği")
            closest = np.minimum(closest, np.abs(thumbs - thumbnail(image)).mean(axis=(1, 2)))
            count += 1
    for uid, d in zip(source, closest):
        source[uid]["min_luma_mae"] = round(float(d), 5)
    write(
        out / "baglam.json",
        dict(
            n=len(m),
            sampled_video_frames=count,
            development_sessions=len(dev),
            clock_verified=sum(x["clock_verified"] for x in source.values()),
            min_mae=float(closest.min()),
            identical_thumbnails=int((closest == 0).sum()),
            cases=source,
        ),
    )
    print(
        "Tek kare",
        len(source),
        "Geliştirme",
        len(dev),
        count,
        "En yakın küçük resim MAE",
        closest.min(),
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("frozen", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    process(a.frozen, a.out)
