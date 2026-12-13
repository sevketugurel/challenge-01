"""Dönem 5 araştırma ağı. Resmî motor ve saha kayıtlarından ayrı, val ile sınırlı."""

from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch
from acik_kare import HASH
from donusum import export
from egit01 import digest, require
from merkez import resize
from motor01 import Pipeline
from olcum01 import score, compare, paired, hits
from ortak01 import write
from uzlasma import configs, vote
from yama import patch
from yerel_ti import suppress


def load(p):
    return json.loads(p.read_text())


def correctness(rows, ref, exp):
    def ok(item, method):
        k = item["id"]
        return {
            j
            for i, j, _ in hits(method["pred"][k], item["boxes"])
            if method["classes"][k][i] == item["boxes"][j][0]
        }

    rng = np.random.default_rng(171212)
    boot = np.zeros((2500, 2))
    changes = []
    for group in sorted({r["group"] for r in rows}):
        diffs = []
        for r in rows:
            if r["group"] != group:
                continue
            a, b = ok(r, ref), ok(r, exp)
            changes.append(dict(group=group, gained=len(b - a), lost=len(a - b)))
            diffs.append([len(b) - len(a), len(r["boxes"])])
        boot += np.array(diffs)[
            rng.integers(len(diffs), size=(len(boot), len(diffs)))
        ].sum(1)
    return dict(
        gained=sum(i["gained"] for i in changes),
        lost=sum(i["lost"] for i in changes),
        frames_improved=sum(i["gained"] > i["lost"] for i in changes),
        frames_regressed=sum(i["gained"] < i["lost"] for i in changes),
        delta_e2e=np.percentile(boot[:, 0] / boot[:, 1], [2.5, 50, 97.5])
        .round(5)
        .tolist(),
    )


def verify(a):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    meta = load(a.package / "open.json")
    require(
        meta["manifest"] == HASH
        and meta["source"] == "10.5281/zenodo.20426189"
        and meta["license"] == "CC BY 4.0"
    )
    rows = meta["val"]
    require(
        len(rows) == 61
        and {r["group"] for r in rows} == {5, 9}
        and all(r["split"] == "val" for r in rows)
    )
    a.dest.mkdir(parents=True, exist_ok=False)
    pipe = Pipeline(a.package / "merkez.onnx", a.package / "durus.onnx", a.host_ti)
    profiles = {}
    outputs = {}
    stamp = load(a.early / "gruplar.json")["checkpoints"]
    for key, folder in (("control", a.main), ("ema", a.ema)):
        require(
            stamp[key + "-5"]["checkpoint"]
            == digest(a.early / "calisma" / key / "last.pt")
        )
        export(folder, a.early / "calisma", a.dest, key, folder, exploratory_epoch=5)
        path = a.dest / key
        out = subprocess.check_output(
            [sys.executable, "-B", str(path / "derle.py"), "merkez"],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        check = json.loads(out)
        require(check["verified_cpu"] == 32 and not check["compiled"])
        write(a.dest / (key + "-derle.json"), check)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        profiles[key] = ort.InferenceSession(
            str(path / "merkez.onnx"),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        outputs[key] = {"pred": {}, "classes": {}}
    for row in rows:
        k = row["id"]
        p = a.package / "val" / (k + ".jpg")
        require(
            p.parent == a.package / "val"
            and not p.is_symlink()
            and digest(p) == row["sha256"]
        )
        im = cv2.imread(str(p))
        y = suppress(pipe.y.detect(im))
        wide = im.shape[1] / im.shape[0] > 2.5
        views = [("full", im, (0, 0, 1, 1))]
        if wide:
            views.append(("flip", cv2.flip(im, 1), (1, 0, -1, 1)))
        for name, session in profiles.items():
            data = {}
            for tag, img, tr in views:
                grid = session.run(
                    ["grid"],
                    {"gray": resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[None, None]},
                )[0][0]
                require(np.isfinite(grid).all())
                data[tag] = dict(grid=grid, tr=tr, y=y if tag == "full" else [])
            boxes = vote(data, configs()["wide_recall"], wide)
            outputs[name]["pred"][k] = boxes
            outputs[name]["classes"][k] = [
                int(np.argmax(pipe.pose.predict(patch(im, b[:4])))) for b in boxes
            ]
    with (a.early / "duyarlilik.csv").open() as f:
        expected = {
            row["model"]: row
            for row in csv.DictReader(f)
            if row["rule"] == "wide_recall"
        }
    for key, data in outputs.items():
        write(a.dest / (key + "-val.json"), data)
        overall = score(rows, **data)
        require(
            all(
                int(expected[key + "-5"][m]) == overall[m]
                for m in ("tp", "fp", "correct", "lying_hit", "overlap_hit")
            )
        )
        comparisons = {}
        for rule in ("base", "candidate", "strict"):
            frozen = load(a.reference / ("mac-val-" + rule + "-kutular.json"))
            comparisons[rule] = dict(
                paired=paired(rows, frozen["pred"], data["pred"]),
                **correctness(rows, frozen, data),
            )
        write(
            a.dest / (key + "-kiyas.json"),
            dict(
                overall=overall,
                groups=compare(rows, **data),
                comparisons=comparisons,
                exploratory=True,
                official=False,
                shared_validation=True,
                split="val",
                policy="wide_recall",
                epoch=5,
            ),
        )
        print(
            key,
            overall["tp"],
            overall["fp"],
            overall["correct"],
            comparisons["candidate"],
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for n in ("main", "ema", "package", "host_ti", "early", "reference", "dest"):
        p.add_argument(n, type=Path)
    verify(p.parse_args())
