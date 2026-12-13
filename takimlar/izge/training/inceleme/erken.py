"""Sabit altıncı dönem kararından sonra yapılan duyarlılık deneyi. Yalnız açık doğrulama."""

from pathlib import Path
import argparse
import json
import os
import re

import cv2
import numpy as np
import torch
from acik_kare import HASH
from agirlik import candidates
from egit01 import train, require, digest
from kucuk_tespit import detector
from merkez import resize
from motor01 import Pipeline
from olcum01 import score, compare
from ortak01 import table, write
from politika import predict, policy
from uzlasma import configs, vote
from yama import patch
from yerel_ti import suppress

TRIALS = (("control", 4), ("control", 5), ("ema", 5))
RULES = {"base": policy(), **{k: configs()[k] for k in ("strict", "wide_recall")}}


def checkpoints(a):
    models = {}
    proofs = {}
    for arm, epoch in TRIALS:
        folder = a.ema if arm == "ema" else a.main
        run = a.out / "calisma"
        hist = train(folder, run, arm, a.device, epoch)
        require(len(hist) == epoch)
        f = run / arm / "last.pt"
        obj = torch.load(f, map_location="cpu", weights_only=True)
        net = detector()
        net.load_state_dict(obj["model"])
        key = f"{arm}-{epoch}"
        models[key] = net.eval()
        proofs[key] = dict(
            checkpoint=digest(f), epoch=epoch, arm=arm, metric=hist[-1]["val"]
        )
    return models, proofs


def experiment(a):
    meta = json.loads((a.package / "open.json").read_text())
    require(
        meta["source"] == "10.5281/zenodo.20426189"
        and meta["manifest"] == HASH
        and meta["license"] == "CC BY 4.0"
    )
    rows = meta["val"]
    require(
        len(rows) == 61
        and len({r["id"] for r in rows}) == 61
        and {r["group"] for r in rows} == {5, 9}
    )
    a.out.mkdir(parents=True, exist_ok=False)
    write(
        a.out / "tasarim.json",
        dict(
            trials=TRIALS,
            rules=RULES,
            split="val",
            device=a.device,
            reason="posthoc sensitivity, validation only",
            replace=False,
        ),
    )
    models, proofs = checkpoints(a)
    pipe = Pipeline(a.package / "merkez.onnx", a.package / "durus.onnx", a.host_ti)
    record = {
        (m, c): ({}, {}) for m in ("original", *models) for c in ("center", *RULES)
    }
    for row in rows:
        key = row["id"]
        require(row["split"] == "val" and re.fullmatch(r"Z1-\d{5}", key))
        f = a.package / "val" / (key + ".jpg")
        require(not f.is_symlink() and digest(f) == row["sha256"])
        im = cv2.imread(str(f))
        require(im.shape[:2] == (row["height"], row["width"]))
        wide = im.shape[1] / im.shape[0] > 2.5
        y = suppress(pipe.y.detect(im))
        src = [
            resize(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY))[None, None]
            for v in (im, cv2.flip(im, 1))
        ]
        pose = {}
        for name in ("original", *models):
            if name == "original":
                g = [pipe.c.sess.run(["grid"], {"gray": v})[0][0] for v in src]
            else:
                with torch.inference_mode():
                    g = [models[name](torch.from_numpy(v)).numpy()[0] for v in src]
            require(np.isfinite(g).all())
            views = dict(
                full=dict(grid=g[0], tr=(0, 0, 1, 1), y=y),
                flip=dict(grid=g[1], tr=(1, 0, -1, 1), y=[]),
            )
            cases = {"center": candidates(g[0])}
            for rule, cfg in RULES.items():
                cases[rule] = (predict if rule == "base" else vote)(views, cfg, wide)
            for rule, boxes in cases.items():
                pred, cls = record[name, rule]
                pred[key] = boxes
                cls[key] = []
                for box in boxes:
                    token = tuple(box[:4])
                    if token not in pose:
                        pose[token] = int(
                            np.argmax(pipe.pose.predict(patch(im, box[:4])))
                        )
                    cls[key].append(pose[token])
    out = []
    grouped = {}
    for (model, rule), (pred, cls) in record.items():
        s = score(rows, pred, cls, model=model, rule=rule)
        by = compare(rows, pred)
        grouped[model + "_" + rule] = by
        out.append({**s, "wide_tp": by["5"]["tp"], "other_tp": by["9"]["tp"]})
        if model == "original" and rule != "center":
            require(
                (s["tp"], s["fp"], s["correct"])
                == {
                    "base": (316, 129, 267),
                    "strict": (335, 106, 295),
                    "wide_recall": (340, 135, 298),
                }[rule]
            )
        print(
            model,
            rule,
            s["tp"],
            s["fp"],
            s["lying_hit"],
            s["overlap_hit"],
            s["correct"],
            s["f1"],
        )
    table(a.out / "duyarlilik.csv", out)
    write(a.out / "gruplar.json", dict(checkpoints=proofs, groups=grouped))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("main", "ema", "package", "host_ti", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    experiment(p.parse_args())
