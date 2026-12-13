"""Anonim arşiv kanallarında tabakalı inceleme. Saat veya gündüz etiketi üretmez."""

import argparse
import os
from pathlib import Path

import av
import cv2
import numpy as np
from envanter import read, save


def prepare(inventory, base):
    snapshots = read(base / "arsiv/snap.json")
    channels = read(inventory / "channels.json")
    metadata = read(inventory / "files.json")
    splits = read(inventory / "ayrim_v1.json")
    raw = read(inventory / "paths.json")
    if set(snapshots) != {k for k, s in splits.items() if s == "tarama"}:
        raise ValueError("Arşiv taraması eksik")
    groups = {}
    picks = {}
    for group in sorted(set(c["channel"] for c in channels.values())):
        ids = [k for k, r in snapshots.items() if channels[k]["channel"] == group and "error" not in r]
        ids.sort(key=lambda k: metadata[k]["rev"][1])
        pixel = np.stack([np.frombuffer(bytes.fromhex(snapshots[k]["tiny"]), np.uint8) for k in ids])
        change = np.abs(pixel[1:].astype("float32") - pixel[:-1]).mean(1)
        # Yalnız örnek çeşitlendirme, yazılma sırasından davranış süresi çıkarılmaz.
        mono = [k for k in ids if snapshots[k]["color"] < 1]
        color = [k for k in ids if snapshots[k]["color"] >= 1]
        strata = [mono, color] if min(len(mono), len(color)) >= 8 else [ids]
        selected = []
        for pool in strata:
            # Hem farklı zaman dilimleri hem farklı ışık ve geçiş düzeyleri.
            for part in np.array_split(pool, 16 // len(strata)):
                j = len(selected) % 4
                if j in (0, 1):
                    choice = sorted(part, key=lambda k: snapshots[k]["median"])[0 if j == 0 else -1]
                else:
                    choice = sorted(part, key=lambda k: change[max(0, ids.index(k) - 1)])[
                        0 if j == 2 else -1
                    ]
                selected.append(str(choice))
        groups[group] = dict(
            n=len(ids),
            mono=len(mono),
            color=len(color),
            exact_phash_repeats=len(ids) - len(set(snapshots[k]["hash"] for k in ids)),
            neighbor_mad_le_2=int((change <= 2).sum()),
            selected=selected,
        )
        for k in selected:
            path = base / "arsiv" / (k + ".jpg")
            if not path.exists():
                with av.open(raw[k]["path"]) as c:
                    f = next(c.decode(video=0))
                    image = f.reformat(640, 360, format="bgr24", interpolation="BILINEAR").to_ndarray()
                if not cv2.imwrite(str(path), image):
                    raise OSError("Kare yazılamadı")
            picks[k] = str(path)
    save(base / "kanallar.json", groups)
    save(base / "ornekler.json", picks)
    print(len(groups), "kanal", len(picks), "örnek")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("inventory", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    prepare(a.inventory, a.base)
