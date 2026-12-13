"""Kapalı prova girişleri. Yalnız izinli JPEG ve İzge ağırlıkları. TI modeli karttan okunur."""

from pathlib import Path
from shutil import copyfile
import argparse
import os
from dondur import BASE, R, TEAM, check, read, sha
from ortak01 import write
from acik_kare import rows, HASH, make_images
from motor01 import CHECKS, RESEARCH
from uzlasma import configs
from politika import policy


def inputs(out, decision):
    pick = read(decision)
    check(
        pick["policy"] == "wide_recall"
        and all(x["config"] == configs()[pick["policy"]] for x in pick["results"]),
        "Seçim değişti",
    )
    out.mkdir(parents=True, exist_ok=False)
    out.chmod(0o700)
    prereg = dict(
        reference="frozen board outputs",
        preexisting_test_exploratory=True,
        selection="weighted validation constraints, recall then f1",
        decision_sha=sha(decision),
        primary_research="wide_recall",
        sensitivity="strict",
        replace_board=False,
        software={
            k: sha(Path(__file__).with_name(k))
            for k in ("politika.py", "uzlasma.py", "motor01.py", "olcum01.py")
        },
        configs={
            "base": policy(),
            "wide_recall": configs()["wide_recall"],
            "strict": configs()["strict"],
        },
    )
    write(out / "karar.json", prereg)
    for split in ("val", "test"):
        make_images(BASE, split, out)
    write(
        out / "open.json",
        dict(
            source="10.5281/zenodo.20426189",
            license="CC BY 4.0",
            manifest=HASH,
            val=rows(BASE, "val"),
            test=rows(BASE, "test"),
        ),
    )
    for src in [R / "md/merkez.onnx", BASE / "sonuclar/model/durus.onnx"]:
        check(sha(src) == CHECKS[src.name], "Ağırlık özeti")
        copyfile(src, out / src.name)
    video = R / "sunum/2560x1440_g5_601.mp4"
    check(
        sha(video)
        == "5aafe344e8f6f417886e9e47c1fa8a73158a7c16e59b2ebf329b0474890f026f",
        "Açık video",
    )
    copyfile(video, out / "g5.mp4")
    copyfile(TEAM / "LICENSE", out / "LICENSE")
    copyfile(BASE / "veri/test/ATIF.txt", out / "ATIF.txt")


def program(out):
    for src, files in [
        (
            Path(__file__).parent,
            "motor01.py tam_kare.py olcum01.py ortak01.py politika.py uzlasma.py surekli.py oturum.py",
        ),
        (
            TEAM / "training/o1",
            "algila.py yerel_ti.py iliskiler.py coz.py merkez_olc.py",
        ),
        (TEAM / "src", "yama.py durus.py merkez.py komsuluk.py akis.py ti_uyum.py"),
        (TEAM / "training", "tespit.py"),
    ]:
        for name in files.split():
            copyfile(src / name, out / name)
    with (out / "SHA256SUMS").open("w") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts:
                f.write(sha(p) + "  " + str(p.relative_to(out)) + "\n")
    print(sha(out / "SHA256SUMS"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--decision", type=Path)
    p.add_argument("--only-inputs", action="store_true")
    p.add_argument("--research", type=Path)
    a = p.parse_args()
    if a.decision:
        inputs(a.dest, a.decision)
    if a.research:
        check(a.decision and not a.only_inputs, "Yeni prova klasörü gerekli")
        for filename, signature in RESEARCH.items():
            model = a.research / filename.split("5.")[0] / "merkez.onnx"
            check(sha(model) == signature, "Ara dönem modeli")
            copyfile(model, a.dest / filename)
        write(
            a.dest / "ara-modeller.json",
            dict(
                models=RESEARCH,
                split="val",
                epoch=5,
                source="10.5281/zenodo.20426189",
                exploratory=True,
                primary_changed=False,
            ),
        )
    if not a.only_inputs:
        program(a.dest)
