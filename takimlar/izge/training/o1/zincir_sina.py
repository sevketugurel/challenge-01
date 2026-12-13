"""Gerçek dedektör çıkışlarından üretilen duruşları tekil kutu eşleştirmesiyle değerlendir."""

from pathlib import Path
import json
import argparse
import numpy as np
from acik_kare import rows
from paket import sha, SHA
from tespit import pairs


def cascade(root, det_path, pose_path):
    pred = json.loads(det_path.read_text())
    pose = json.loads(pose_path.read_text())
    ground = rows(root, "test")
    if (
        sha(det_path) != pose["detector_file_sha256"]
        or pose["posture_sha256"] != SHA
        or pred["meta"]["sha256"] != pose["detector_sha256"]
        or set(pred["pred"]) != set(pose["classes"])
        or set(pred["pred"]) != {r["id"] for r in ground}
    ):
        raise ValueError("Bileşen eşleşmesi bozuk")
    cm = np.zeros((2, 3), int)
    matched = fp = 0
    for r in ground:
        boxes = [[score, *box] for *box, score in pred["pred"][r["id"]]]
        classes = pose["classes"][r["id"]]
        if len(boxes) != len(classes) or any(k not in [0, 1] for k in classes):
            raise ValueError("Duruş ve kutu sayısı veya sınıfı uyuşmuyor")
        assignments = {j: classes[i] for i, j, _ in pairs(boxes, r["boxes"])}
        for j, (label, *_) in enumerate(r["boxes"]):
            cm[label, assignments.get(j, 2)] += 1
        matched += len(assignments)
        fp += len(boxes) - len(assignments)
    recall = np.diag(cm) / cm.sum(1)
    return dict(
        n_frames=len(ground),
        n_objects=int(cm.sum()),
        matched=matched,
        unmatched_predictions=fp,
        correct=int(np.trace(cm)),
        detection_recall=matched / int(cm.sum()),
        correct_of_all=float(np.trace(cm) / cm.sum()),
        matched_accuracy=float(np.trace(cm) / max(1, matched)),
        recall_inc_missed=recall.tolist(),
        rows=["standing", "lying"],
        columns=["standing", "lying", "undetected"],
        confusion=cm.tolist(),
        verified_farm_events=0,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("root", "det", "pose", "out"):
        ap.add_argument(n, type=Path)
    a = ap.parse_args()
    d = cascade(a.root, a.det, a.pose)
    with a.out.open("x") as f:
        json.dump(d, f, indent=2)
    print(d["matched"], d["correct"], d["confusion"])
