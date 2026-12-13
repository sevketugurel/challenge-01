"""Tek karelik kamera arşivinde bozuk kare ve tekrar taraması. mtime olay zamanı değildir."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from envanter import read, save


def phash(gray):
    a = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(a.astype("float32"))[:8, :8].reshape(-1)
    return np.packbits(coeff > np.median(coeff[1:])).tobytes().hex()


def properties(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return dict(
        hash=phash(gray),
        median=int(np.median(gray)),
        contrast=round(float(gray.std()), 2),
        color=round(float(np.mean(bgr.max(axis=2).astype("float32") - bgr.min(axis=2))), 2),
        sharp=round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 2),
    )


def archive(folder, fold, dest, limit, workers):
    meta = read(folder / "files.json")
    mapping = read(folder / "paths.json")
    split = read(fold)
    ids = sorted(
        (k for k, v in split.items() if v == "tarama" and meta[k]["kind"] == "snapshot"),
        key=lambda k: meta[k]["rev"][1],
    )
    if not ids:
        raise ValueError("İncelenebilir tek kare yok")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "snap.json"
    data = read(out, {})
    # İlk tur her zaman diliminden örnek alır. İkinci tur kalanlara yayılır.
    picks = ids[::50]
    selected = set(picks)
    work = [
        k
        for k in (picks + [x for x in ids if x not in selected])[:limit]
        if data.get(k, {}).get("sha256") != meta[k]["sha256"]
    ]

    def scan(k):
        val = dict(sha256=meta[k]["sha256"])
        try:
            with av.open(mapping[k]["path"]) as c:
                c.streams.video[0].thread_count = 1
                f = next(c.decode(video=0))
                if f.is_corrupt:
                    raise ValueError()
                bgr = f.reformat(640, 360, format="bgr24", interpolation="BILINEAR").to_ndarray()
                val.update(properties(cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)))
                # Küçük yapısal imza. Sınıflandırma için yalnız seçilen örnekler saklanır.
                tiny = cv2.resize(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA
                )
                val["tiny"] = tiny.tobytes().hex()
                if k in selected and not cv2.imwrite(str(dest / (k + ".jpg")), bgr):
                    raise OSError("Yazma hatası")
        except (OSError, ValueError, StopIteration, EOFError) as e:
            val["error"] = type(e).__name__
        return k, val

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (k, val) in enumerate(pool.map(scan, work), 1):
            data[k] = val
            if i % 1000 == 0:
                save(out, data)
                print("Çözülen", i, flush=True)
    save(out, data)
    print("Toplam", len(data), "örnek", len(picks), "hata", sum("error" in v for v in data.values()))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("inventory", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    archive(a.inventory, a.split, a.dest, a.limit, a.workers)
