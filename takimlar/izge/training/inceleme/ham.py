"""Sabit YOLOX-S ve Merkez akışlarında yerel tanı. ONNX dosyası değişmez."""

import argparse
import os
import time
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from algila import prepare, decode
from yerel_ti import EMBEDDED
from merkez import resize
from merkez_olc import Merkez
from acik_kare import rows
from dondur import BASE, R, sha, read, check
from ortak01 import write


def open_frame(item):
    p = (
        R
        / ("sinav" if item["split"] == "test" else "sunum")
        / item["split"]
        / (item["id"] + ".jpg")
    )
    check(
        item["origin"] == "published_unverified" and p.is_file() and sha(p) == item["sha256"],
        "Açık kare özeti",
    )
    im = cv2.imread(str(p))
    check(im.shape[:2] == (item["height"], item["width"]), "Beklenmeyen geometri")
    return im


def instrument():
    path = R / "zoo/8220-embedded.onnx"
    check(sha(path) == EMBEDDED, "TI SHA")
    m = onnx.load(path)
    for key, t, dims in [
        ("983", 1, [None, 4]),
        ("979", 1, [None, 80]),
        ("981", 1, [None]),
        ("985", 7, [None]),
        ("986", 1, [None]),
        ("1021", 7, [None]),
    ]:
        m.graph.output.append(onnx.helper.make_tensor_value_info(key, t, dims))
    onnx.checker.check_model(m)
    so = ort.SessionOptions()
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 3
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name


def run_yolo(sess, img):
    s, name = sess
    x, a, b = prepare(img, 640)
    det, lab, rect, classes, obj, ids, prob, kept = s.run(None, {name: x})
    obj = obj.reshape(-1)
    check(
        np.allclose(classes.max(axis=1) * obj, prob, atol=1e-5)
        and np.array_equal(classes.argmax(axis=1), ids),
        "Sınıf kapısı",
    )
    survived = np.zeros(len(ids), dtype=bool)
    qualified = np.flatnonzero(prob >= 0.01)
    survived[qualified[kept]] = True
    check(
        len(det) == len(kept) and np.allclose(rect[qualified[kept]], det[:, :4], atol=0.001),
        "NMS indisleri",
    )
    boxes = np.clip(rect / [a, b, a, b], 0, 1)
    # Her kutu için sınıf skoru, en iyi sınıf, nesne skoru ve gerçek NMS sonucu.
    arr = np.c_[boxes, classes[:, 19] * obj, ids, prob, survived, obj].astype("float32")
    return decode([det, lab], a, b, 19, 0.01, dynamic=True), arr


def grid(model, im):
    x = resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))[None, None]
    return model.sess.run(["grid"], {"gray": x})[0][0]


def views(im):
    h, w = im.shape[:2]
    yield "full", im, (0, 0, 1, 1)
    yield "flip", cv2.flip(im, 1), (1, 0, -1, 1)
    yuv = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    yuv[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 4)).apply(yuv[:, :, 0])
    yield "clahe", cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR), (0, 0, 1, 1)
    # Yatayda örtüşen iki pencere.
    span = round(0.62 * w)
    for i, x in enumerate([0, w - span]):
        yield "tile" + str(i), im[:, x : x + span], (x / w, 0, span / w, 1)
    x, y = round(0.1 * w), round(0.1 * h)
    yield "roi", im[y : h - y, x : w - x], (x / w, y / h, 1 - 2 * x / w, 1 - 2 * y / h)


def main(dest, split, cap):
    cv2.setNumThreads(1)
    dest.mkdir(parents=True, exist_ok=True)
    yolo = instrument()
    ck = R / "md/merkez.onnx"
    check(sha(ck) == read(R / "kart/h-test.json")["meta"]["second"]["sha256"], "Merkez SHA")
    model = Merkez(ck)
    items = rows(BASE, split)
    raw = dest / split
    raw.mkdir(exist_ok=True)
    for i, row in enumerate(items[:cap], 1):
        ident = row["id"]
        fp = raw / (ident + ".json")
        if fp.exists() and (raw / (ident + ".npz")).is_file():
            continue
        im = open_frame(row)
        records = {}
        grids = {}
        for tag, buf, tr in views(im):
            if split == "test" and tag != "full":
                break
            t = time.perf_counter()
            det, arr = run_yolo(yolo, buf)
            dt = time.perf_counter()
            grids[tag] = grid(model, buf)
            stop = time.perf_counter()
            if tag == "full":
                grids["raw"] = arr
            records[tag] = dict(y=det, tr=tr, ms_y=1000 * (dt - t), ms_c=1000 * (stop - dt))
        np.savez_compressed(raw / (ident + ".npz"), **grids)
        write(fp, records)
        if i % 20 == 0 or i == len(items[:cap]):
            print(split, i, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("split", choices=("val", "test"))
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    main(a.dest, a.split, a.limit)
