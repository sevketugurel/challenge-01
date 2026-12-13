"""Aynı ONNX ağı için yerel CPU saha deneyi. TIDL nicemleme eşitliği varsayılmaz."""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import onnxruntime as ort
from algila import prepare, decode, digest
from merkez import iou

EMBEDDED = "d7c93e93bc5f3849cf0c5ac6dd6181355072110919a194e5ac063c8d419d69ee"


def suppress(boxes):
    """Tek sınıfta, ONNX NMS düğümündeki 0,65 IoU sınırını uygula."""
    keep = []
    for box in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(box[:4], other[:4]) <= 0.65 for other in keep):
            keep.append(box)
    return keep


class Yolo:
    def __init__(self, model, threads=3):
        self.digest = digest(model)
        if self.digest != EMBEDDED:
            raise ValueError("Karttaki YOLOX-S modeliyle eşleşmeyen kaynak")
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        (v,) = self.session.get_inputs()
        self.name = v.name
        if v.type != "tensor(uint8)" or v.shape != [1, 3, 640, 640]:
            raise ValueError("Gömülü girdi sözleşmesi")
        self.session.disable_fallback()

    def detect(self, img):
        x, a, b = prepare(img, 640)
        raw = self.session.run(["dets", "labels"], {self.name: x})
        # ORT'nin standart NMS çıktısı değişken uzunlukta, TIDL ise 200 satır döndürür.
        return decode(raw, a, b, 19, 0.40, dynamic=True)


def control(model, local, validation, board, output, nms=False):
    from acik_kare import rows
    from kutu_sina import score
    from tespit import pairs

    cv2.setNumThreads(1)
    yolo = Yolo(model)
    items = rows(local, "val")
    raw = json.loads(board.read_text())
    if raw["meta"]["sha256"] != yolo.digest or raw["meta"]["score"] > 0.40:
        raise ValueError("Kart ve CPU girdileri karşılaştırılamaz")
    boxes = {}
    extra = []
    n = m = common = 0
    for item in items:
        key = item["id"]
        f = validation / (key + ".jpg")
        if digest(f) != item["sha256"]:
            raise ValueError("Açık doğrulama görüntüsü farklı")
        found = yolo.detect(cv2.imread(str(f)))
        local_boxes = boxes[key] = suppress(found) if nms else found
        device_boxes = [b for b in raw["pred"][key] if b[4] >= 0.4]
        links = pairs([[b[4], *b[:4]] for b in local_boxes], [[0, *b[:4]] for b in device_boxes])
        n += len(local_boxes)
        m += len(device_boxes)
        common += len(links)
        extra.extend(x[2] for x in links)
    result = dict(
        model=yolo.digest,
        scope="val_only",
        host_extra_nms=0.65 if nms else None,
        cpu=score(items, boxes, 0.40),
        board=score(items, raw["pred"], 0.40),
        cpu_proposals=n,
        board_proposals=m,
        matched_iou50=common,
        median_iou=float(np.median(extra)) if extra else None,
        host_provider=yolo.session.get_providers(),
        device_provider="TIDL",
    )
    with output.open("x") as f:
        json.dump(result, f, indent=2)
    print(n, m, common, result["median_iou"], "F1", result["cpu"]["f1"], result["board"]["f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("model", "local", "validation", "board", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--nms", action="store_true")
    control(**vars(parser.parse_args()))
