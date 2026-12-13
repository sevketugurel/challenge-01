"""Ayrık kanallarda yerel ikinci tur havuzu. Ayrılmış kaynakların görüntüleri açılmaz."""

import argparse
import os
import random
from collections import defaultdict, Counter
from pathlib import Path
import av
import cv2
import numpy as np
from dondur import BASE, R, check, read, sha
from ortak01 import write
from ogretmen import run
from kor_sec import fingerprint

SEED = 648215


def choose(frozen):
    meta = read(BASE / "envanter/files.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    check(split == read(frozen / BASE / "envanter/ayrim_v1.json"), "Ayrım değişti")
    snap = read(BASE / "veri/arsiv/snap.json")
    channels = read(BASE / "envanter/channels.json")
    labels = {k: v["channel"] for k, v in channels.items() if k in snap and split[k] == "tarama"}
    first = [e["key"] for e in read(frozen / R / "kor/ozel/esleme.json")["entries"].values()]
    old = {labels[k] for k in first}
    new = sorted(set(labels.values()) - old)
    check(len(new) == 11 and len(old) == 1, "Kanal ayrımı değişti")
    # Dört doğal örnek ve yirmi tanısal seçenek için altı kanal. Beş ayrı kanal kutu işi.
    review = {new[i] for i in [0, 1, 5, 6, 9, 10]}
    used = {p.stem for p in (BASE / "veri/arsiv").glob("*.jpg")}

    def time(k):
        return meta[k]["rev"][1] / 1e9

    def ph(k):
        return int(snap[k]["hash"], 16)

    rng = random.Random(SEED)
    options = defaultdict(list)
    for k in sorted(labels):
        if (
            labels[k] in new
            and k not in used
            and meta[k]["kind"] == "snapshot"
            and not any(
                abs(time(k) - time(x)) < 3600 or (ph(k) ^ ph(x)).bit_count() <= 4 for x in first
            )
        ):
            options[labels[k]].append(k)
    chosen, all_keys = {}, list(first)
    used_sha = {meta[k]["sha256"] for k in first}
    for c in new:
        pool = sorted(options[c], key=time)
        segments = np.array_split(pool, 4)
        for idx, p in enumerate(segments):
            subs = list(map(str, p))
            rng.shuffle(subs)
            for j in range(6):
                role = ("natural" if j == 0 else "diagnostic") if c in review else "boxes"

                def good(k):
                    return meta[k]["sha256"] not in used_sha and all(
                        abs(time(q) - time(k)) >= (3600 if labels[q] == c else 120)
                        and (ph(k) ^ ph(q)).bit_count() > 4
                        for q in all_keys
                    )

                cand = next((k for k in subs if good(k)), None)
                if cand is None:
                    break
                chosen[cand] = dict(arm=role, channel=c, order=idx)
                used_sha.add(meta[cand]["sha256"])
                all_keys.append(cand)
    check(Counter(v["arm"] for v in chosen.values())["natural"] == 24, "Eksik doğal katman")
    return chosen


def create(frozen, out):
    cv2.setNumThreads(1)
    items = choose(frozen)
    mapping = read(BASE / "envanter/paths.json")
    files = read(BASE / "envanter/files.json")
    images = out / "girdi"
    images.mkdir(parents=True, exist_ok=True)
    if (out / "havuz.json").exists():
        check(read(out / "havuz.json") == items, "Havuz değişti")
    else:
        write(out / "havuz.json", items)
    meta = {}
    for k, v in items.items():
        image = images / (k + ".jpg")
        p = Path(mapping[k]["path"])
        check(sha(p) == files[k]["sha256"], "Dosya değişmiş")
        if not image.exists():
            with av.open(str(p)) as src:
                src.streams.video[0].thread_count = 1
                frames = iter(src.decode(video=0))
                frame = next(frames)
                check(not frame.is_corrupt and next(frames, None) is None, "Beklenmedik video")
                img = frame.to_ndarray(format="bgr24")
            check(img.shape[:2] == (1440, 2560), "Boyut")
            check(
                cv2.imwrite(
                    str(image),
                    cv2.resize(img, (1600, 900), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                ),
                "Yazma",
            )
        meta[k] = dict(thumb=fingerprint(image), sha256=sha(image))
    write(out / "imza.json", meta)
    print("Havuz", Counter(x["arm"] for x in items.values()), flush=True)


def infer(out, device):
    inputs = {k: str(out / "girdi" / (k + ".jpg")) for k in read(out / "havuz.json")}
    for tag in ("df", "rt"):
        run(inputs, out / (tag + ".json"), tag, device, 2)
    print("Yerel öğretmenler tamam", len(inputs), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("frozen", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    a = p.parse_args()
    create(a.frozen, a.out)
    infer(a.out, a.device)
