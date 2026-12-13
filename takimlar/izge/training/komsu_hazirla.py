"""Özel kamera kalibrasyonuyla gerçek örneğin ve geliştirme verisinin kadrajlarını hazırla."""

import argparse
import os
import shutil
from pathlib import Path

import av
import cv2
import numpy as np
from envanter import read, save
from komsu_tara import normalized
from ornekle import frames

WIDE = ("sol_genis", "sag_genis", "sag")


def write_img(path, im):
    if not im.size or not cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError("Kesit yazılamadı")


def pixels(box, full, shape):
    h, w = shape[:2]
    rect = np.array(normalized(box, full))
    if not all((0 <= rect) & (rect <= 1)) or rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("Kadraj sınırı")
    return (rect * [w, h, w, h]).round().astype(int)


def prepare(local, root, step):
    if local.resolve() not in root.resolve().parents or local.resolve() != Path(".yerel").resolve():
        raise ValueError("Çıktı yerel deney kökünde olmalı")
    o, s = root / "ozel", root / "sonuclar"
    folder = o / "kesit"
    folder.mkdir(exist_ok=True)
    windows = read(o / "kirpim.json")
    cfg = read(o / "deney.json")
    rec = cfg["record"]
    files = {}
    catalog = {}
    if step == "query":
        img = cv2.imread(str(o / cfg["image"]))
        if img is None:
            raise ValueError("Örnek gerekli")
        for view, (x, y, u, v) in windows.items():
            if not (0 <= x < u <= img.shape[1] and 0 <= y < v <= img.shape[0]):
                raise ValueError("Kadraj görüntü dışında")
            path = o / (view + ".png")
            if not path.is_file():
                write_img(path, img[y:v, x:u])
            files[view] = str(path)
        save(o / "girdi.json", files)
        return

    def narrow(key):
        img = cv2.imread(str(folder / (key + "_sol_genis.jpg")))
        x, y, u, v = pixels(windows["sol"], windows["sol_genis"], img.shape)
        name = key + "_sol"
        path = folder / (name + ".jpg")
        if not path.is_file():
            write_img(path, img[y:v, x:u])
        files[name] = str(path)

    if step == "ek":
        for sub in ("arsiv", "video"):
            for key in read(o / ("kesitmeta_" + sub + ".json")):
                narrow(key)
        save(o / "ek.json", files)
        return

    def add(img, key, t, group):
        if img.shape[:2] != (1440, 2560):
            raise ValueError("Kalibrasyon çözünürlüğü farklı")
        for name in ("sol_genis",) if step == "yogun" else WIDE:
            x, y, u, v = pixels(windows[name], windows["genel"], img.shape)
            ident = key + "_" + name
            path = folder / (ident + ".jpg")
            if not path.is_file():
                write_img(path, img[y:v, x:u])
            files[ident] = str(path)
        if step in ("yogun", "benzer"):
            narrow(key)
        catalog[key] = dict(t=t, group=group)

    paths = read(local / "envanter/paths.json")
    split = read(local / "envanter/ayrim_v1.json")
    if step == "benzer":
        # Görüntüyü tanımlayan bölgeler üzerinde arama. Ayrı bir seçki, genel başarım ölçümü yok.
        scored = read(o / "doku_olcum.json")
        original = read(o / "kesitmeta_arsiv.json")
        seen = {int(scored[k]["hash"], 16) for k in original if k in scored}
        order = {
            side: iter(sorted(scored, key=lambda k: -scored[k]["summary"][side]["mean"]))
            for side in ("L", "R")
        }
        for _ in range(20):
            for side in ("L", "R"):
                for key in order[side]:
                    h = int(scored[key]["hash"], 16)
                    if key in original or any((h ^ other).bit_count() <= 4 for other in seen):
                        continue
                    if split[key] != "tarama":
                        raise ValueError("Ayrılmış kayda erişilemez")
                    seen.add(h)
                    with av.open(paths[key]["path"]) as src:
                        src.streams.video[0].thread_count = 1
                        f = next(src.decode(video=0))
                        if f.is_corrupt:
                            raise ValueError("Kare bozuk")
                        add(f.to_ndarray(format="bgr24"), key, None, "benzer_" + side)
                    break
    elif step == "arsiv":
        meta = read(local / "envanter/files.json")
        channels = read(local / "envanter/channels.json")
        snap = read(local / "veri/arsiv/snap.json")
        for mono, size in ((False, cfg["color"]), (True, cfg["mono"])):
            pool = sorted(
                (
                    k
                    for k, v in snap.items()
                    if channels[k]["channel"] == cfg["channel"]
                    and (v["color"] < 1) == mono
                    and split[k] == "tarama"
                ),
                key=lambda k: meta[k]["rev"][1],
            )
            if len(pool) < size:
                raise ValueError("Arşiv yetersiz")
            for j in np.linspace(0, len(pool) - 1, size, dtype=int):
                k = pool[j]
                with av.open(paths[k]["path"]) as src:
                    src.streams.video[0].thread_count = 1
                    f = next(src.decode(video=0))
                    if f.is_corrupt:
                        raise ValueError("Bozuk kare")
                    add(f.to_ndarray(format="bgr24"), k, None, "mono" if mono else "renk")
    else:
        if split[rec] != "gelistirme":
            raise ValueError("Geliştirme kaydı gerekli")
        if step == "yogun":
            if shutil.disk_usage(root).free < 3 * 1024**3:
                raise OSError("Yetersiz yer")
            for m in ("df", "rt"):
                cache = o / ("yogun_" + m + ".json")
                if not cache.exists():
                    old = {}
                    for k in ("video", "ek"):
                        old.update(
                            {
                                i: r
                                for i, r in read(o / (k + "_" + m + ".json")).items()
                                if i.startswith("V") and "_sol" in i
                            }
                        )
                    save(cache, old)
        times = np.asarray(read(local / "veri/kare" / rec / "index.json")["times"])
        audit = {}
        for t, img in frames(
            paths[rec]["path"], hz=0.5 if step == "yogun" else 0.1, width=2560, audit=audit
        ):
            j = int(np.argmin(np.abs(times - t)))
            if abs(times[j] - t) > 0.0001:
                raise ValueError("PTS farklı")
            add(img, f"V{j:06}", t, "video")
        save(s / (step + "_decode.json"), audit)
    save(o / (step + ".json"), files)
    save(o / ("kesitmeta_" + step + ".json"), catalog)
    print(step, len(catalog), len(files), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=["query", "arsiv", "video", "ek", "yogun", "benzer"])
    a = p.parse_args()
    cv2.setNumThreads(1)
    prepare(Path(".yerel"), a.root, a.step)
