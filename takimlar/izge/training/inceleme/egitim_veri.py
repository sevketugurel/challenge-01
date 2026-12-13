"""Yalnız DOI ile doğrulanan açık grup görüntülerinden ayrı bir çevrimdışı eğitim girdisi."""

from pathlib import Path
import argparse
import os
import shutil
from collections import Counter, defaultdict
import cv2
import numpy as np
from acik_kare import rows, HASH
from dondur import BASE, TEAM, R, sha, check, read
from ortak01 import write
from arsiv import phash

INIT = "4ac6cd2f4c9c7ead915c2be445b714458f33cb608520c4c3c9bc6eaa3609ec3c"


def validate():
    groups = defaultdict(set)
    seen = set()
    for split in ("train", "val", "test"):
        for r in rows(BASE, split):
            check(
                r["origin"] == "published_unverified" and r["sha256"] not in seen,
                "Kaynak veya tekrar",
            )
            seen.add(r["sha256"])
            groups[split].add(r["group"])
            check(
                r["boxes"] and len({tuple(b[1:]) for b in r["boxes"]}) == len(r["boxes"]),
                "Boş veya yinelenen kutu",
            )
            for c, x, y, u, v in r["boxes"]:
                check(c in (0, 1) and 0 <= x < u <= 1 and 0 <= y < v <= 1, "Koordinat")
    check(
        not (groups["train"] & groups["val"] or (groups["train"] | groups["val"]) & groups["test"]),
        "Kaynak grubu sızıntısı",
    )
    return groups


def prepare(dest, ema=False):
    cv2.setNumThreads(1)
    groups = validate()
    ref = read(BASE / "envanter/paths.json")
    ckpt = R / "kg-v2/start.pt"
    check(sha(ckpt) == INIT, "Başlangıç ağırlığı")
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ckpt, dest / "start.pt")
    shutil.copyfile(BASE / "veri/test/ATIF.txt", dest / "ATIF.txt")
    with (dest / "ATIF.txt").open("a") as f:
        f.write(
            "Bu sürümde eğitim ve doğrulama tam kareleri griye dönüştürüldü. Etiketler birleştirilerek sığır algılama için kullanıldı.\n"
        )
    config = dict(
        seed=171212,
        epochs=6,
        lr=0.00028,
        batch=12,
        threshold=0.35,
        initial=INIT,
        source="10.5281/zenodo.20426189",
        license="CC BY 4.0",
        source_sha=HASH,
        holdout_groups=sorted(groups["test"]),
        physical_camera_ids=False,
        unit="published group proxy",
        selection="fixed last epoch",
        arms={"control": [384, False], "resolution": [512, False], "partial": [512, True]},
    )
    if ema:
        config.update(
            lr=0.00018, decay=0.97, arms={"ema": [384, False], "ema_partial": [384, True]}
        )
    fingerprints = {}
    for split in ("train", "val"):
        xs, ys, info, offsets = [], [], [], [0]
        for v in rows(BASE, split):
            meta = ref[v["id"]]
            p = Path(meta["path"])
            check(
                meta["source"] == "Z1" and not p.is_symlink() and sha(p) == v["sha256"],
                "İzinli görüntü",
            )
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            check(im.shape[:2] == (v["height"], v["width"]), "Bozuk dosya")
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            xs.append(gray.ravel())
            ys.extend(v["boxes"])
            offsets.append(len(ys))
            info.append([v["width"], v["height"], v["group"], v["index"]])
            fingerprints[v["id"]] = (split, int(phash(gray), 16))
        fname = dest / (split + ".npz")
        np.savez_compressed(
            fname,
            gray=np.concatenate(xs),
            labels=np.asarray(ys),
            metadata=np.asarray(info, dtype=np.int64),
            offsets=np.asarray(offsets),
        )
        config[split] = dict(
            groups=sorted(groups[split]),
            n=len(info),
            boxes=len(ys),
            posture=Counter(str(y[0]) for y in ys),
            sha256=sha(fname),
        )
    mn = min(
        (x ^ y).bit_count()
        for a, x in fingerprints.values()
        for b, y in fingerprints.values()
        if a == "train" and b == "val"
    )
    config["min_cross_phash64"] = mn
    config["cross_near_pairs_phash_le4"] = sum(
        (x ^ y).bit_count() <= 4
        for a, x in fingerprints.values()
        for b, y in fingerprints.values()
        if a == "train" and b == "val"
    )
    write(dest / "train_config.json", config)
    print("Açık eğitim", config["train"]["n"], config["val"]["n"], "pHash", mn)


def code(dest):
    source = Path(__file__).parent
    for f in (
        "egit01.py",
        "agirlik.py",
        "olcum01.py",
        "donusum.py",
        "ortak01.py",
        "veri_kontrol.py",
    ):
        shutil.copyfile(source / f, dest / f)
    for f in ("kucuk_tespit.py", "tespit.py", "requirements-kaggle.txt", "tidl.py", "o1/derle.py"):
        shutil.copyfile(TEAM / "training" / f, dest / Path(f).name)
    for f in ("merkez.py", "yama.py"):
        shutil.copyfile(TEAM / "src" / f, dest / f)
    shutil.copyfile(TEAM / "LICENSE", dest / "LICENSE")
    with (dest / "SHA256SUMS").open("w") as out:
        for p in sorted(dest.glob("*")):
            if p.name != "SHA256SUMS" and p.is_file():
                out.write(f"{sha(p)}  {p.name}\n")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--code-only", action="store_true")
    p.add_argument("--data-only", action="store_true")
    p.add_argument("--ema", action="store_true")
    a = p.parse_args()
    if not a.code_only:
        prepare(a.dest, a.ema)
    if not a.data_only:
        code(a.dest)
