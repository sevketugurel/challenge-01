"""JPEG çözme, griye çevirme ve ölçekleme farklarını ayrı ayrı yerelleştir."""

import argparse
from pathlib import Path
import json
import hashlib
import sys
import re
import cv2
import numpy as np


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def profile(team, pictures, layout, output):
    sys.path.insert(0, str(team / "src"))
    from yama import patch

    cv2.setNumThreads(1)
    report = {"bgr": [], "gray": [], "patch": [], "cv2": cv2.__version__}
    for row in json.loads(layout.read_text()):
        if not re.fullmatch(r"Z1-[0-9]+", row["id"]):
            raise ValueError("Açık kimliği")
        f = pictures / (row["id"] + ".jpg")
        if hashlib.sha256(f.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Kaynak")
        im = cv2.imread(str(f))
        report["bgr"].append(digest(im))
        for box in row["crops"]:
            h, w = im.shape[:2]
            x, y, u, v = box
            gray = cv2.cvtColor(
                im[round(y * h) : round(v * h), round(x * w) : round(u * w)], cv2.COLOR_BGR2GRAY
            )
            report["gray"].append(digest(gray))
            report["patch"].append(digest(patch(im, box)))
    with output.open("x") as f:
        json.dump(report, f)


def delta(local, reference, remote, output, team=None):
    src = local / "veri/test/test.npz"
    if (
        hashlib.sha256(src.read_bytes()).hexdigest()
        != "029d0322e36d4614a34d14e92015266e4e5187c59b7823e3ae104ca5b9f808f1"
    ):
        raise ValueError("Kaynak değişti")
    a, b = (json.loads(p.read_text()) for p in (reference, remote))
    diffs = {}
    for name in ("bgr", "gray", "patch"):
        if len(a[name]) != len(b[name]):
            raise ValueError("Farklı sayıda görüntü")
        diffs[name] = [i for i, (x, y) in enumerate(zip(a[name], b[name])) if x != y]
    with np.load(src, allow_pickle=False) as data:
        if [digest(i) for i in data["x"]] != a["patch"]:
            raise ValueError("Sıra hatası")
        present = set()
        if team:
            for path in (team / "test-seti/goruntuler").glob("*/z1-*.png"):
                present.add(digest(cv2.imread(str(path), 0)))
        needed = [i for i in diffs["patch"] if a["patch"][i] not in present]
        patches = data["x"][needed]
    with output.open("xb") as f:
        np.savez_compressed(
            f, idx=np.array(needed, np.int32), pixels=patches, hashes=np.array(a["patch"])
        )
    print(
        json.dumps(
            dict(
                host=a["cv2"],
                board=b["cv2"],
                changed={k: len(v) for k, v in diffs.items()},
                input_count=len(a["patch"]),
                additional_crops=len(needed),
                frame_count=len(a["bgr"]),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="stage", required=True)
    for name, fields in [
        ("profile", "team pictures layout output"),
        ("delta", "local reference remote output"),
    ]:
        child = s.add_parser(name)
        for key in fields.split():
            child.add_argument(key, type=Path)
        if name == "delta":
            child.add_argument("--team", type=Path)
    args = vars(p.parse_args())
    {"profile": profile, "delta": delta}[args.pop("stage")](**args)
