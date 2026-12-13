"""İkincil açık tam kare deneyi. Resmî duruş çıktısını değiştirmez."""

import argparse
import json
import os
import platform
import re
from pathlib import Path
from collections import defaultdict
from time import perf_counter
import cv2
from motor01 import arguments, load, digest, RESEARCH
from olcum01 import score, compare
from ortak01 import write
from algila import desc


def evaluate(a):
    if not a.host_ti and (not a.until or __import__("time").time() + 30 >= a.until):
        raise ValueError("Kartta geçerli oturum süresi gerekli")
    if a.center.name in RESEARCH and (a.split != "val" or a.policy != "wide_recall"):
        raise ValueError("Ara dönem incelemesi yalnız açık doğrulama grubunda yapılır")
    if a.dest.exists():
        raise FileExistsError("Ayrı çıkış yolu gerekli")
    data = json.loads((a.root / "open.json").read_text())
    if data["source"] != "10.5281/zenodo.20426189" or data["license"] != "CC BY 4.0":
        raise ValueError("Veri kaynağı")
    batch = data[a.split]
    if len(batch) != {"val": 61, "test": 97}[a.split] or len(
        set(v["id"] for v in batch)
    ) != len(batch):
        raise ValueError("Bölüm")
    a.dest.mkdir(parents=True)
    pipe = load(a)
    pred, classes = {}, {}
    latency = defaultdict(list)
    for item in batch:
        if a.until and __import__("time").time() + 3 >= a.until:
            raise TimeoutError("Süre yetersiz")
        k = item["id"]
        if (
            not re.fullmatch(r"Z1-[0-9]+", k)
            or item["origin"] != "published_unverified"
            or item["split"] != a.split
        ):
            raise ValueError("Açık kare kimliği")
        path = a.root / a.split / (k + ".jpg")
        if path.is_symlink() or digest(path) != item["sha256"]:
            raise ValueError("Açık kare bütünlüğü")
        t = perf_counter()
        im = cv2.imread(str(path))
        if im is None or im.shape[:2] != (item["height"], item["width"]):
            raise ValueError("Görüntü boyutu")
        boxes, pose, d = pipe.run(im, a.policy)
        latency["including_jpeg_ms"].append(1000 * (perf_counter() - t))
        pred[k] = boxes
        classes[k] = pose
        for key, x in d.items():
            latency[key].append(x)
    write(a.dest / "pred.json", dict(pred=pred, classes=classes))
    result = dict(
        architecture=platform.machine(),
        backend="cpu_local" if a.host_ti else "O1",
        split=a.split,
        policy=a.policy,
        task="experimental_cattle_detection_posture",
        manifest_sha=digest(a.root / "open.json"),
        pred_sha=digest(a.dest / "pred.json"),
        engine=pipe.profile(),
        timing={k: desc(v) for k, v in latency.items()},
        total=score(batch, pred, classes),
        by_group=compare(batch, pred, classes),
        exploratory=True,
        official=False,
    )
    write(a.dest / "report.json", result)
    z = result["total"]
    print(
        a.split,
        a.policy,
        z["tp"],
        z["fp"],
        z["matrix"],
        z["e2e"],
        result["timing"]["wall_ms"]["median"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--until", type=float)
    evaluate(p.parse_args())
