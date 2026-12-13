"""Gerçek yerel ve arşivlenmiş kart sonuçlarını ayrı doğrula. Yeni kart ölçümü yapmaz."""

import argparse
from collections import Counter
from pathlib import Path
from dondur import R, BASE, read, sha, check
from acik_kare import rows
from ortak01 import write, table
from olcum01 import score, paired, hits, compare
from uzlasma import vote, configs
from ham import grid, open_frame
from motor01 import CHECKS
from merkez_olc import Merkez
from durus import Durus
from yama import patch
from yerel_ti import suppress
import cv2
import numpy as np


def matchset(data, pred):
    return {(r["id"], j) for r in data for i, j, _ in hits(pred[r["id"]], r["boxes"])}


def changes(data, ref, cand):
    a, b = matchset(data, ref), matchset(data, cand)
    return dict(
        kept=len(a & b),
        recovered=len(b - a),
        lost=len(a - b),
        net=len(b) - len(a),
        intervals_frame_bootstrap=paired(data, ref, cand),
    )


def evaluate(root, dest):
    cv2.setNumThreads(1)
    frozen = root / "sabit"
    decision = read(root / "prova/karar.json")
    check(
        all(sha(root / "karar" / p) == d for p, d in decision["software"].items()), "Politika özeti"
    )
    check(
        all(configs()[n] == decision["configs"][n] for n in ("wide_recall", "strict")),
        "Parametre değişikliği",
    )
    check(sha(root / "rapor/tespit/oylama-karari.json") == decision["decision_sha"], "Seçim özeti")
    write(dest / "karar.json", decision)
    model = R / "md/merkez.onnx"
    posture = BASE / "sonuclar/model/durus.onnx"
    check(sha(model) == CHECKS["merkez.onnx"] and sha(posture) == CHECKS["durus.onnx"], "Model")
    engine = Merkez(model)
    pose = Durus(posture)
    metrics = []
    changeset = {}
    for split in ["val", "test"]:
        data = rows(frozen / BASE, split)
        c = read(frozen / R / "kart" / ("h-" + split + ".json"))
        h = c["pred"]
        board_y = read(frozen / R / "kart" / ("s-" + split + ".json"))["pred"]
        board_cls = (
            read(frozen / R / "kart/h-test-durus.json")["classes"] if split == "test" else None
        )
        orig = score(data, h, board_cls)
        check(orig["tp"] == {"val": 314, "test": 595}[split], "Referans")
        write(
            dest / ("kart-" + split + ".json"),
            dict(
                total=orig,
                group=compare(data, h, board_cls),
                timing=c["measured"],
                peak_mib=c["peak_mib"],
                previous=True,
            ),
        )

        def append(tag, method, z):
            metrics.append(
                dict(
                    split=split,
                    execution=tag,
                    method=method,
                    **{
                        k: z[k]
                        for k in (
                            "tp",
                            "fp",
                            "miss",
                            "boxes",
                            "precision",
                            "recall",
                            "f1",
                            "fp_frame",
                            "ap50_truncated",
                            "lying_hit",
                            "lying",
                            "overlap_hit",
                            "overlap",
                            "edge_hit",
                            "edge",
                            "small_hit",
                            "small",
                        )
                    },
                    **{
                        k: z.get(k)
                        for k in (
                            "matched_accuracy",
                            "correct",
                            "wrong_posture",
                            "e2e",
                            "e2e_lying",
                            "e2e_standing",
                            "matrix",
                        )
                    },
                )
            )

        append("previous_O1", "base", orig)
        hostpred = {}
        for tag, config in [("base", "base"), ("candidate", "wide_recall"), ("strict", "strict")]:
            d = root / "oturum" / (tag + "-" + split + "-000")
            report = read(d / "report.json")
            check(
                sha(d / "pred.json") == report["pred_sha"] and report["backend"] == "cpu_local",
                "Yerel kayıt",
            )
            res = read(d / "pred.json")
            base = score(data, res["pred"], res["classes"])
            check(base == report["total"], "Yeniden puanlama")
            hostpred[config] = res["pred"]
            append("live_host", config, base)
            write(dest / ("mac-" + split + "-" + tag + ".json"), report)
            write(dest / ("mac-" + split + "-" + tag + "-kutular.json"), res)
        variants = ["wide_recall", "strict"]
        mapped = {k: {} for k in variants}
        pc = {k: {} for k in variants}
        diffs = Counter()
        for r in data:
            key = r["id"]
            im = open_frame(r)
            wide = r["width"] / r["height"] > 2.5
            y = [v for v in board_y[key] if v[4] >= 0.4]
            check(y == h[key][: len(y)], "TI referansı")
            front = np.load(root / "ham" / split / (key + ".npz"))["full"]
            flip = grid(engine, cv2.flip(im, 1))
            cpu = suppress(
                [
                    b
                    for b in read(root / "ham" / split / (key + ".json"))["full"]["y"]
                    if b[4] >= 0.4
                ]
            )
            v = dict(
                full=dict(grid=front, tr=(0, 0, 1, 1), y=y),
                flip=dict(grid=flip, tr=(1, 0, -1, 1), y=[]),
            )
            for name in variants:
                boxes = vote(v, configs()[name], wide)
                mapped[name][key] = boxes
                pc[name][key] = [int(pose.predict(patch(im, b[:4])).argmax()) for b in boxes]
                v2 = dict(v, full=dict(v["full"], y=cpu))
                expected = vote(v2, configs()[name], wide)
                observed = hostpred[name][key]
                if len(observed) != len(expected) or not np.allclose(observed, expected, atol=1e-4):
                    diffs[name] += 1
        changeset[split] = dict(host_geometry_mismatches=diffs, host={}, board_plus_local={})
        for name in variants:
            changeset[split]["host"][name] = changes(data, hostpred["base"], hostpred[name])
            changeset[split]["board_plus_local"][name] = changes(data, h, mapped[name])
            z = score(data, mapped[name], pc[name])
            append("O1_proposals_local_replay", name, z)
            write(
                dest / ("tekrar-" + split + "-" + name + ".json"),
                dict(
                    total=z,
                    by_group=compare(data, mapped[name], pc[name]),
                    new_hardware=False,
                    posture="host",
                ),
            )
    table(dest / "tam-kare.csv", metrics)
    write(dest / "degisim.json", changeset)
    print("6 yerel koşu, 2 eski kart referansı, 4 kart teklifiyle CPU tekrarı")
    for x in metrics:
        print(x["split"], x["execution"][:5], x["method"], x["tp"], x["fp"], x["f1"], x["correct"])
    for s in ("val", "test"):
        print("Kutu tekrarı farkı", s, dict(changeset[s]["host_geometry_mismatches"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    evaluate(a.root, a.dest)
